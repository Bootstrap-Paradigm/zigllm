// test_lease_wrap.zig — Property tests P1..P12 for Wave 6.C1 LeaseWrap.
//
// Each test below maps to a numbered property in the design header of
// `serve/lease_wrap.zig`. Runnable standalone from the `src/` root so
// the `..` resolves in lease_wrap.zig's runtime import:
//
//     zig test experiments/zigllm/src/test_lease_wrap.zig
//
// No HTTP, no scheduler, no llama.cpp. Pure Zig + fake planes. The
// suite doubles as live documentation of every zero-cost invariant
// claimed by the combinator.

const std = @import("std");
const testing = std.testing;
const rl = @import("runtime/request_lease.zig");
const lw = @import("serve/lease_wrap.zig");

// =====================================================================
// Fakes — in-file so the suite has zero external dependencies.
// Mirrors test_request_lease.zig's fakes but adapted to observe what
// LeaseWrap contributes on top of a bare RequestLease call.
// =====================================================================

const EventCounter = struct {
    names: [16][]const u8 = .{&.{}} ** 16,
    counts: [16]u32 = .{0} ** 16,
    n: u32 = 0,
    last_name: []const u8 = &.{},

    pub fn note(self: *EventCounter, name: []const u8) void {
        self.last_name = name;
        var i: u32 = 0;
        while (i < self.n) : (i += 1) {
            if (std.mem.eql(u8, self.names[i], name)) {
                self.counts[i] += 1;
                return;
            }
        }
        if (self.n < self.names.len) {
            self.names[self.n] = name;
            self.counts[self.n] = 1;
            self.n += 1;
        }
    }

    pub fn countOf(self: *const EventCounter, name: []const u8) u32 {
        var i: u32 = 0;
        while (i < self.n) : (i += 1) {
            if (std.mem.eql(u8, self.names[i], name)) return self.counts[i];
        }
        return 0;
    }

    pub fn total(self: *const EventCounter) u32 {
        var s: u32 = 0;
        var i: u32 = 0;
        while (i < self.n) : (i += 1) s += self.counts[i];
        return s;
    }
};

const FakeEvidenceEmitter = struct {
    counter: *EventCounter,

    pub inline fn emit(self: FakeEvidenceEmitter, event_kind: anytype, payload: anytype) void {
        _ = payload;
        self.counter.note(@tagName(event_kind));
    }
};

const CostSink = struct {
    calls: u32 = 0,
};

const FakeCostStore = struct {
    sink: *CostSink,

    pub inline fn recordFinal(self: FakeCostStore, budgets: anytype) void {
        _ = budgets;
        self.sink.calls += 1;
    }
};

const FakeSession = struct {
    destroyed: *std.atomic.Value(u32),

    pub inline fn destroy(self: FakeSession) void {
        _ = self.destroyed.fetchAdd(1, .monotonic);
    }
    pub inline fn destroyIfValid(self: FakeSession) void {
        _ = self.destroyed.fetchAdd(1, .monotonic);
    }
};

// =====================================================================
// FakeChatSpec — the same shape as ChatSpec with fake-friendly types.
// =====================================================================

const FakeChatSpec: rl.LeaseSpec = .{
    .State = rl.ChatState,
    .BudgetTuple = rl.ChatBudget,
    .SessionHandleType = FakeSession,
    .EvidenceEmitter = FakeEvidenceEmitter,
    .CostStoreRef = FakeCostStore,
    .allowed_transitions = rl.ChatAllowed,
    .initial_state = "raw",
};

const FakeLease = rl.RequestLease(FakeChatSpec);

// =====================================================================
// Inner-arrow test harness.
// =====================================================================

// Minimal Result shape matching http/arrow.zig's `Result(T, E)` layout
// (tag = ok | err). We redeclare it here to keep test_lease_wrap's
// module graph free of http/arrow.zig.
fn Result(comptime T: type, comptime E: type) type {
    return union(enum) {
        ok: T,
        err: E,
    };
}

const TestErr = enum { boom, budget };

/// Ctx used by the inner test arrows. Carries the lease back-pointer
/// (so inner arrows can `useBudget` / `observe`) plus a side-channel
/// counter for bookkeeping.
const TestCtx = struct {
    calls: u32 = 0,
    // Required by LeaseWrap's structural Ctx check.
    lease_slot: *FakeLease,
    lease_metrics: *rl.LeaseMetrics,
    // Convenience — same pointer for tests to inspect via ctx.
    side_token_used: u64 = 0,
    budget_observed: bool = false,
};

// Simple pass-through inner arrow: +1 and .ok.
fn innerOk(ctx: *TestCtx, a: u32) Result(u32, TestErr) {
    ctx.calls += 1;
    return .{ .ok = a + 1 };
}

// Failing inner arrow — always .err.
fn innerFail(ctx: *TestCtx, a: u32) Result(u32, TestErr) {
    ctx.calls += 1;
    _ = a;
    return .{ .err = .boom };
}

// Inner arrow that calls `useBudget` on the wrapped lease (axis D
// back-reference). Exercises P8 (transitions wired).
fn innerUseTokens(ctx: *TestCtx, a: u32) Result(u32, TestErr) {
    ctx.calls += 1;
    ctx.lease_slot.*.useBudget(.tokens, a, ctx.lease_metrics) catch {
        return .{ .err = .budget };
    };
    ctx.side_token_used = ctx.lease_slot.*.budget(.tokens).used;
    ctx.budget_observed = true;
    return .{ .ok = a + 1 };
}

// =====================================================================
// Bench — groups the plumbing so each test stays short.
// =====================================================================

const Bench = struct {
    lease_metrics: rl.LeaseMetrics = .{},
    wrap_metrics: lw.LeaseWrapMetrics = .{},
    counter: EventCounter = .{},
    cost_sink: CostSink = .{},
    destroyed: std.atomic.Value(u32) = .init(0),
    lease_slot: FakeLease = undefined,

    fn emitter(self: *Bench) FakeEvidenceEmitter {
        return .{ .counter = &self.counter };
    }
    fn cost(self: *Bench) FakeCostStore {
        return .{ .sink = &self.cost_sink };
    }
    fn session(self: *Bench) FakeSession {
        return .{ .destroyed = &self.destroyed };
    }
    fn ctx(self: *Bench) TestCtx {
        return .{
            .lease_slot = &self.lease_slot,
            .lease_metrics = &self.lease_metrics,
        };
    }
    fn makeIns(self: *Bench, comptime Wrap: type, opts: struct {
        cap_tokens: u64 = 1024,
        cap_wall_ms: u64 = 30_000,
        cap_pages: u64 = 16,
        deadline_ns: ?i64 = null,
        id: [16]u8 = [_]u8{0xAB} ** 16,
    }) Wrap.Inputs {
        return .{
            .lease_slot = &self.lease_slot,
            .lease_metrics = &self.lease_metrics,
            .wrap_metrics = &self.wrap_metrics,
            .id = opts.id,
            .budgets = .{
                .tokens = .{ .cap = opts.cap_tokens },
                .wall_ms = .{ .cap = opts.cap_wall_ms },
                .pages = .{ .cap = opts.cap_pages },
            },
            .session = self.session(),
            .evidence = self.emitter(),
            .cost_store = self.cost(),
            .acquired_at_ns = 0,
            .deadline_ns = opts.deadline_ns,
        };
    }
};

// =====================================================================
// P1 — acquire → inner ok → discharge emits .completed.
// =====================================================================

test "P1 acquire → inner ok → discharge emits acquired + completed" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 41);

    try testing.expect(r == .ok);
    try testing.expectEqual(@as(u32, 42), r.ok);
    try testing.expect(b.counter.countOf("acquired") >= 1);
    try testing.expect(b.counter.countOf("completed") >= 1);
    try testing.expectEqual(@as(u32, 1), b.cost_sink.calls);
    // Session was destroyed on discharge.
    try testing.expectEqual(@as(u32, 1), b.destroyed.load(.monotonic));
}

// =====================================================================
// P2 — inner returns .err → wrap aborts; session destroyed exactly once.
// =====================================================================

test "P2 inner .err → wrap emits aborted + session destroyed exactly once" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerFail, FakeChatSpec, .{});
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 5);

    try testing.expect(r == .err);
    try testing.expectEqual(TestErr.boom, r.err);
    try testing.expect(b.counter.countOf("aborted") >= 1);
    try testing.expect(b.counter.countOf("completed") >= 1); // abort→discharge also emits completed
    try testing.expectEqual(@as(u32, 1), b.destroyed.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), b.wrap_metrics.requests_aborted.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), b.lease_metrics.aborted.load(.monotonic));
}

// =====================================================================
// P3 — budget exhausted inside inner → .err propagates, wrap aborts.
// =====================================================================

test "P3 budget exceeded inside inner → err propagates + wrap aborts once" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerUseTokens, FakeChatSpec, .{});
    // cap is tiny — the inner .useBudget(.tokens, in) will trip.
    var ins = b.makeIns(Wrap, .{ .cap_tokens = 2 });
    const r = Wrap.run(&ctx, &ins, 100); // asks for 100 tokens, cap=2

    try testing.expect(r == .err);
    try testing.expectEqual(TestErr.budget, r.err);
    try testing.expectEqual(@as(u64, 1), b.wrap_metrics.requests_aborted.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), b.lease_metrics.budget_exceeded.load(.monotonic));
    // Abort fires exactly once — no double-destroy of the session.
    try testing.expectEqual(@as(u32, 1), b.destroyed.load(.monotonic));
}

// =====================================================================
// P4 — parity on ok path: LeaseWrap(inner, enabled) output bit-identical
// to bare inner.
//
// We compare the tagged union payload via a structural match. Both
// paths should produce .ok with the same integer.
// =====================================================================

test "P4 parity — LeaseWrap(inner).run ≡ inner(ctx,in) on ok path (bit-identical output)" {
    var b1 = Bench{};
    var c1 = b1.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});
    var ins = b1.makeIns(Wrap, .{});
    const r_wrap = Wrap.run(&c1, &ins, 10);

    var b2 = Bench{};
    var c2 = b2.ctx();
    const r_bare = innerOk(&c2, 10);

    try testing.expect(r_wrap == .ok);
    try testing.expect(r_bare == .ok);
    try testing.expectEqual(r_bare.ok, r_wrap.ok);

    // Hash-byte comparison as an extra belt: the ok payload is a u32,
    // so std.mem.asBytes makes a slice comparison meaningful.
    const wrap_bytes = std.mem.asBytes(&r_wrap.ok);
    const bare_bytes = std.mem.asBytes(&r_bare.ok);
    try testing.expectEqualSlices(u8, bare_bytes, wrap_bytes);
}

// =====================================================================
// P5 — disabled flag: identical to bare inner_arrow; no evidence emitted.
// =====================================================================

test "P5 cfg.enabled=false — behaves identically to bare inner_arrow" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{ .enabled = false });
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 41);

    try testing.expect(r == .ok);
    try testing.expectEqual(@as(u32, 42), r.ok);

    // NO events, NO metrics, NO session destroy. The wrap is DCE'd.
    try testing.expectEqual(@as(u32, 0), b.counter.total());
    try testing.expectEqual(@as(u64, 0), b.lease_metrics.acquired.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), b.wrap_metrics.requests_entered.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), b.destroyed.load(.monotonic));
}

// =====================================================================
// P6 — concurrent: two wrap.run calls concurrently; metrics accurate.
// =====================================================================

fn concurrentWorker(b_ptr: *Bench, iters: u32, ok_counter: *std.atomic.Value(u32)) void {
    // Each thread gets its own ctx so we avoid aliasing ctx.calls.
    // Lease slot is per-thread too (stack is local to this fn).
    var local_bench_lease_slot: FakeLease = undefined;
    // Reuse the shared metrics — that's the atomic contention we want.
    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});

    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        var ctx = TestCtx{
            .lease_slot = &local_bench_lease_slot,
            .lease_metrics = &b_ptr.lease_metrics,
        };
        var ins: Wrap.Inputs = .{
            .lease_slot = &local_bench_lease_slot,
            .lease_metrics = &b_ptr.lease_metrics,
            .wrap_metrics = &b_ptr.wrap_metrics,
            .id = [_]u8{0x55} ** 16,
            .budgets = .{
                .tokens = .{ .cap = 100 },
                .wall_ms = .{ .cap = 1000 },
                .pages = .{ .cap = 4 },
            },
            // Each thread shares the parent Bench's evidence counter
            // and session destroy atomic — that's the whole point:
            // we're verifying shared atomic counters stay accurate.
            .session = b_ptr.session(),
            .evidence = b_ptr.emitter(),
            .cost_store = b_ptr.cost(),
            .acquired_at_ns = 0,
            .deadline_ns = null,
        };
        const r = Wrap.run(&ctx, &ins, 3);
        if (r == .ok) _ = ok_counter.fetchAdd(1, .monotonic);
    }
}

test "P6 concurrent — 4 threads × 100 iters; atomic counters accurate" {
    var b = Bench{};
    var ok_counter: std.atomic.Value(u32) = .init(0);

    const iters: u32 = 100;
    const threads: u32 = 4;

    var handles: [4]std.Thread = undefined;
    for (&handles) |*h| {
        h.* = try std.Thread.spawn(.{}, concurrentWorker, .{ &b, iters, &ok_counter });
    }
    for (handles) |h| h.join();

    // All 400 wrap calls succeeded.
    try testing.expectEqual(@as(u32, iters * threads), ok_counter.load(.monotonic));
    // Wrap metrics reflect exactly 400 requests.
    try testing.expectEqual(@as(u64, iters * threads), b.wrap_metrics.requests_entered.load(.monotonic));
    try testing.expectEqual(@as(u64, iters * threads), b.wrap_metrics.requests_completed.load(.monotonic));
    // Lease metrics mirror.
    try testing.expectEqual(@as(u64, iters * threads), b.lease_metrics.acquired.load(.monotonic));
    try testing.expectEqual(@as(u64, iters * threads), b.lease_metrics.discharged.load(.monotonic));
}

// =====================================================================
// P7 — LIFO cleanup; leak-check passes on every path.
//
// LeaseWrap itself does not allocate. We exercise JSON cold-path
// serialisation through the whole journey and verify
// testing.allocator stays green.
// =====================================================================

test "P7 LIFO cleanup — testing.allocator leak-check passes on ok path" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 11);
    try testing.expect(r == .ok);

    // After run, the lease_slot carries the discharged lease — cold
    // JSON path allocates but we must free. This makes leak-check
    // meaningful.
    const json = try b.lease_slot.toJsonAlloc(testing.allocator);
    defer testing.allocator.free(json);
    try testing.expect(json.len > 0);
}

test "P7b LIFO cleanup — err path leak-check stays green" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerFail, FakeChatSpec, .{});
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 7);
    try testing.expect(r == .err);

    const json = try b.lease_slot.toJsonAlloc(testing.allocator);
    defer testing.allocator.free(json);
    try testing.expect(json.len > 0);
}

// =====================================================================
// P8 — transitions wired: inner arrow calls ctx.lease_slot.useBudget(...)
// and the discharged lease reflects the accumulated usage.
// =====================================================================

test "P8 inner can useBudget via ctx.lease_slot; discharge sees cumulative usage" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerUseTokens, FakeChatSpec, .{});
    var ins = b.makeIns(Wrap, .{ .cap_tokens = 1000 });
    const r = Wrap.run(&ctx, &ins, 42);

    try testing.expect(r == .ok);
    try testing.expect(ctx.budget_observed);
    try testing.expectEqual(@as(u64, 42), ctx.side_token_used);
    // After discharge, used is still recorded on the now-discharged lease.
    try testing.expectEqual(@as(u64, 42), b.lease_slot.budget(.tokens).used);
}

// =====================================================================
// P9 — extension: a new LeaseSpec with a new budget kind passes
// through with ZERO edits to lease_wrap.zig.
//
// We define an AltSpec with an extra 'flops' budget kind, run
// LeaseWrap with it, and verify everything just works.
// =====================================================================

const AltBudget = struct {
    tokens: rl.Budget,
    wall_ms: rl.Budget,
    pages: rl.Budget,
    flops: rl.Budget, // NEW kind — no lease_wrap code change needed.
};

const AltSpec: rl.LeaseSpec = .{
    .State = rl.ChatState,
    .BudgetTuple = AltBudget,
    .SessionHandleType = FakeSession,
    .EvidenceEmitter = FakeEvidenceEmitter,
    .CostStoreRef = FakeCostStore,
    .allowed_transitions = rl.ChatAllowed,
    .initial_state = "raw",
};

const AltLease = rl.RequestLease(AltSpec);

const AltTestCtx = struct {
    lease_slot: *AltLease,
    lease_metrics: *rl.LeaseMetrics,
    flops_used: u64 = 0,
};

fn altInnerOk(ctx: *AltTestCtx, a: u32) Result(u32, TestErr) {
    // Demonstrate that the NEW `.flops` budget kind flows through
    // without any wrap-level change.
    ctx.lease_slot.*.useBudget(.flops, 123, ctx.lease_metrics) catch {
        return .{ .err = .budget };
    };
    ctx.flops_used = ctx.lease_slot.*.budget(.flops).used;
    return .{ .ok = a + 1 };
}

test "P9 extension — new LeaseSpec with .flops budget passes through wrap" {
    const Wrap = lw.LeaseWrap(&altInnerOk, AltSpec, .{});

    var lease_metrics: rl.LeaseMetrics = .{};
    var wrap_metrics: lw.LeaseWrapMetrics = .{};
    var counter: EventCounter = .{};
    var cost_sink: CostSink = .{};
    var destroyed: std.atomic.Value(u32) = .init(0);
    var lease_slot: AltLease = undefined;

    var ctx = AltTestCtx{
        .lease_slot = &lease_slot,
        .lease_metrics = &lease_metrics,
    };

    var ins: Wrap.Inputs = .{
        .lease_slot = &lease_slot,
        .lease_metrics = &lease_metrics,
        .wrap_metrics = &wrap_metrics,
        .id = [_]u8{0x77} ** 16,
        .budgets = .{
            .tokens = .{ .cap = 100 },
            .wall_ms = .{ .cap = 1000 },
            .pages = .{ .cap = 4 },
            .flops = .{ .cap = 1000 },
        },
        .session = .{ .destroyed = &destroyed },
        .evidence = .{ .counter = &counter },
        .cost_store = .{ .sink = &cost_sink },
        .acquired_at_ns = 0,
        .deadline_ns = null,
    };

    const r = Wrap.run(&ctx, &ins, 1);
    try testing.expect(r == .ok);
    try testing.expectEqual(@as(u64, 123), ctx.flops_used);
    try testing.expectEqual(@as(u64, 1), wrap_metrics.requests_completed.load(.monotonic));
    try testing.expectEqual(@as(u32, 1), destroyed.load(.monotonic));
}

// =====================================================================
// P10 — metrics: requests_entered increments; atomic, monotonic.
// =====================================================================

test "P10 metrics — requests_entered / completed / aborted atomic counters" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});

    {
        var ins = b.makeIns(Wrap, .{});
        const r = Wrap.run(&ctx, &ins, 1);
        try testing.expect(r == .ok);
    }
    {
        // Fresh inner call — reuse the same bench to stack counter values.
        var ins = b.makeIns(Wrap, .{});
        const r = Wrap.run(&ctx, &ins, 2);
        try testing.expect(r == .ok);
    }
    try testing.expectEqual(@as(u64, 2), b.wrap_metrics.requests_entered.load(.monotonic));
    try testing.expectEqual(@as(u64, 2), b.wrap_metrics.requests_completed.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), b.wrap_metrics.requests_aborted.load(.monotonic));

    // Snapshot helper exposes the counters as a plain struct.
    const snap = b.wrap_metrics.snapshot();
    try testing.expectEqual(@as(u64, 2), snap.entered);
    try testing.expectEqual(@as(u64, 2), snap.completed);
    try testing.expectEqual(@as(u64, 0), snap.aborted);
}

// =====================================================================
// P11 — disabled parity (strengthens P5): metrics stay at zero.
// =====================================================================

test "P11 cfg.enabled=false — metrics counters stay at zero" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{ .enabled = false });
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 99);
    try testing.expect(r == .ok);

    try testing.expectEqual(@as(u64, 0), b.wrap_metrics.requests_entered.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), b.wrap_metrics.requests_completed.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), b.wrap_metrics.requests_aborted.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), b.lease_metrics.acquired.load(.monotonic));
}

// =====================================================================
// P12 — emit_acquired_on_entry = false suppresses the acquired event
// but completed still fires (via discharge).
// =====================================================================

test "P12 cfg.emit_acquired_on_entry=false — no .acquired event; .completed still fires" {
    var b = Bench{};
    var ctx = b.ctx();

    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{
        .enabled = true,
        .emit_acquired_on_entry = false,
    });
    var ins = b.makeIns(Wrap, .{});
    const r = Wrap.run(&ctx, &ins, 1);
    try testing.expect(r == .ok);

    try testing.expectEqual(@as(u32, 0), b.counter.countOf("acquired"));
    try testing.expect(b.counter.countOf("completed") >= 1);
}

// =====================================================================
// Comptime: hot-path budget sanity — the wrap type is a thin ZST over
// the inner arrow and metrics pointers. Changing this number = audit.
// =====================================================================

test "comptime: LeaseWrap return struct is zero-sized (pure namespace)" {
    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});
    // `Wrap` is a type holding `pub const`s and an `inline fn`; the
    // value type itself is a ZST.
    try testing.expectEqual(@as(usize, 0), @sizeOf(Wrap));
}

test "comptime: LeaseWrap Inputs carries exactly the acquire payload + 3 plumbing ptrs" {
    const Wrap = lw.LeaseWrap(&innerOk, FakeChatSpec, .{});
    const Ins = Wrap.Inputs;
    // Structural check — if someone adds a field, this test draws the
    // auditor's attention.
    const info = @typeInfo(Ins).@"struct";
    // 3 plumbing ptrs + 7 acquire args = 10 fields.
    try testing.expectEqual(@as(usize, 10), info.fields.len);
}
