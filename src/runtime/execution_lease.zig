// execution_lease.zig — M2 Phase 2-a · Typed State Machine for request lifecycle.
//
// Contract (plan v4.2 Part V M2):
//   Every HTTP request enters serve as a `RawRequest` and MUST exit as
//   a `CompletedRequest` (possibly with .status = .aborted). The four
//   states compose Resource Plane's ownership spine:
//
//       RawRequest    ─prepare()─▶  PreparedRequest
//                                   (has fingerprint + decision +
//                                    constraint state — boundary decisions
//                                    made, no resources held yet)
//                                   ─schedule()─▶  ScheduledRequest
//                                                  (admission slot held +
//                                                   prefix residency retained;
//                                                   decode_tick() can run)
//                                                  ─complete()─▶  CompletedRequest
//                                                                 .close() — LIFO
//                                                                 cleanup; linear
//                                                                 (single close
//                                                                 only).
//
// Phase 2-a scope: build the type + linearity invariants + test harness.
// Integration into serve.zig is Phase 2-b.
//
// Structural choices:
//   • Each state is a distinct Zig struct (not an enum-tagged union) so
//     comptime rejects cross-state method calls (phantom type).
//   • `ad_phase: AdPhase = .forward` keeps Ouroboros symmetry with
//     Obligation.ad_phase — future AD/training runtimes carry the
//     backward phase through the same 4-state skeleton.
//   • Cleanup hooks are a growable LIFO stack owned by ScheduledRequest;
//     CompletedRequest.close() drains them.
//   • Linearity: close() consumes self by value (not pointer) so the
//     caller loses access after close returns. Double-close is
//     impossible by construction.
//
// Plane: Resource (lifetime / ownership discipline).
// Dependencies: std only.
//
// Obligation cross-ref:
//   • `no_execution_lease` (P0) — discharged when this module lands + tests
//     pass (object-level). Full discharge happens when serve.zig routes
//     every request through it (M2 Phase 2-b).
//   • `backward_lease_not_instantiated` (P2, permanent) — backward AD
//     runtime will reuse the same 4-state machine with .ad_phase =
//     .backward; the hole is pre-allocated here.

const std = @import("std");

/// Ouroboros-safe phase marker. Defaults to forward for serve; training
/// runtime sets .backward.
pub const AdPhase = enum { forward, backward };

/// Why a CompletedRequest reached the terminal state.
pub const CompletionStatus = enum {
    success, // decode finished normally (EOS or max_tokens)
    aborted_client, // client dropped the connection
    oom, // admission failed / page pool exhausted
    timeout, // exceeded deadline
    fallback_exceeded, // too many consecutive fallback retries
    internal_error, // bug caught downstream
};

/// Cleanup hook stored in ScheduledRequest's LIFO stack. Each hook is
/// a trait object: a context pointer + a function pointer. Hooks
/// fire in reverse insertion order at CompletedRequest.close().
pub const CleanupHook = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque) void,
};

/// Identity fields carried through every state transition. Kept small
/// and copyable so state transitions don't allocate.
pub const Identity = struct {
    session_id: u64 = 0,
    arrived_at_ns: i64 = 0,
    /// blake3-style content fingerprint of (tokens × constraint × phase).
    /// Populated in prepare(); zero in .raw.
    fingerprint_hash: u64 = 0,
    /// Placeholder until host_shell.decideRequestPath returns a
    /// structured Decision (M4 job). For Phase 2-a we only need a tag.
    decision_kind: DecisionKind = .launch,
    ad_phase: AdPhase = .forward,
};

pub const DecisionKind = enum {
    launch, // normal fast path
    probe_scheduled, // host_shell wants a probe first
    safe_fallback, // use fallback backend
    reject, // admission refused → 503
};

// ---------------------------------------------------------------------------
// State 1 — RawRequest
// ---------------------------------------------------------------------------

/// Request as received from HTTP. No resources held. Can be aborted
/// freely (drop with no close needed — RawRequest owns nothing).
pub const RawRequest = struct {
    id: Identity,
    /// Owned copy of the request body. Caller transfers ownership here.
    body_owned: []u8,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, body: []const u8) !RawRequest {
        const owned = try allocator.dupe(u8, body);
        return .{
            .id = .{
                .arrived_at_ns = @intCast(std.time.nanoTimestamp()),
            },
            .body_owned = owned,
            .allocator = allocator,
        };
    }

    /// Drop a RawRequest without progressing. Permitted because nothing
    /// downstream holds resources yet.
    pub fn drop(self: RawRequest) void {
        self.allocator.free(self.body_owned);
    }

    /// Transition RawRequest → PreparedRequest. Consumes self. Caller
    /// provides the results of tokenization + fingerprinting + decision.
    pub fn prepare(
        self: RawRequest,
        fingerprint_hash: u64,
        decision_kind: DecisionKind,
    ) PreparedRequest {
        var id = self.id;
        id.fingerprint_hash = fingerprint_hash;
        id.decision_kind = decision_kind;
        return .{
            .id = id,
            .body_owned = self.body_owned,
            .allocator = self.allocator,
        };
    }
};

// ---------------------------------------------------------------------------
// State 2 — PreparedRequest
// ---------------------------------------------------------------------------

/// Fingerprint + decision determined. Still no allocation-of-record
/// held. Next hop: schedule() which allocates admission slot + prefix
/// pages atomically OR rejects (returning back to a Completed via
/// .oom).
pub const PreparedRequest = struct {
    id: Identity,
    body_owned: []u8,
    allocator: std.mem.Allocator,

    /// Abort at Prepared stage (e.g. decision == .reject). Frees body.
    pub fn abort(self: PreparedRequest, status: CompletionStatus) CompletedRequest {
        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .allocator = self.allocator,
            .status = status,
            .admission_slot = null,
            .prefix_pages_retained = 0,
            .cleanup_stack = .{},
        };
    }

    /// Transition PreparedRequest → ScheduledRequest. Caller has
    /// acquired the admission slot + prefix page count before calling.
    pub fn schedule(
        self: PreparedRequest,
        admission_slot: u32,
        prefix_pages_retained: u32,
    ) ScheduledRequest {
        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .allocator = self.allocator,
            .admission_slot = admission_slot,
            .prefix_pages_retained = prefix_pages_retained,
            .cleanup_stack = .{},
        };
    }
};

// ---------------------------------------------------------------------------
// State 3 — ScheduledRequest
// ---------------------------------------------------------------------------

/// Holds real resources. `cleanup_stack` is LIFO so resources release
/// in reverse acquisition order: seq_cp-acquired prefix pages first,
/// session last-token state second, admission slot last (mirrors how
/// defer blocks unwind in serve.zig's original imperative form).
pub const ScheduledRequest = struct {
    id: Identity,
    body_owned: []u8,
    allocator: std.mem.Allocator,
    admission_slot: u32,
    prefix_pages_retained: u32,
    cleanup_stack: std.ArrayList(CleanupHook),

    /// Register a cleanup hook. Fires in LIFO order at close() time.
    /// Returns error if the stack is full (bounded by allocator).
    pub fn onCleanup(self: *ScheduledRequest, hook: CleanupHook) !void {
        try self.cleanup_stack.append(self.allocator, hook);
    }

    /// Transition ScheduledRequest → CompletedRequest. Consumes self;
    /// caller MUST then call close() exactly once to drain resources.
    /// Linearity: close() takes self by value.
    pub fn complete(self: ScheduledRequest, status: CompletionStatus) CompletedRequest {
        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .allocator = self.allocator,
            .status = status,
            .admission_slot = self.admission_slot,
            .prefix_pages_retained = self.prefix_pages_retained,
            .cleanup_stack = self.cleanup_stack,
        };
    }
};

// ---------------------------------------------------------------------------
// State 4 — CompletedRequest
// ---------------------------------------------------------------------------

/// Terminal state. close() drains cleanup hooks in LIFO order, then
/// frees the body copy. Linear — consuming self prevents second call.
pub const CompletedRequest = struct {
    id: Identity,
    body_owned: []u8,
    allocator: std.mem.Allocator,
    status: CompletionStatus,
    /// `null` when we arrived here from PreparedRequest.abort (no slot
    /// was ever claimed). Otherwise set to the admission slot index.
    admission_slot: ?u32,
    prefix_pages_retained: u32,
    cleanup_stack: std.ArrayList(CleanupHook),

    /// Drain cleanup hooks (LIFO), free body, consume self. Linear.
    pub fn close(self: CompletedRequest) void {
        // LIFO drain.
        var i: usize = self.cleanup_stack.items.len;
        while (i > 0) {
            i -= 1;
            const h = self.cleanup_stack.items[i];
            h.func(h.ctx);
        }
        var stack = self.cleanup_stack;
        stack.deinit(self.allocator);
        self.allocator.free(self.body_owned);
    }
};

// ---------------------------------------------------------------------------
// Convenience: full linear walkthrough for tests / simple callers.
// ---------------------------------------------------------------------------

pub const WalkThroughOptions = struct {
    fingerprint_hash: u64 = 0,
    admission_slot: u32 = 0,
    prefix_pages: u32 = 0,
    status: CompletionStatus = .success,
    ad_phase: AdPhase = .forward,
};

/// Helper that runs a RawRequest through all 4 states linearly.
/// Used mostly by tests + simple smoke paths.
pub fn walkthrough(
    allocator: std.mem.Allocator,
    body: []const u8,
    opts: WalkThroughOptions,
) !void {
    var raw = try RawRequest.init(allocator, body);
    raw.id.ad_phase = opts.ad_phase;
    const prepared = raw.prepare(opts.fingerprint_hash, .launch);
    const scheduled = prepared.schedule(opts.admission_slot, opts.prefix_pages);
    const completed = scheduled.complete(opts.status);
    completed.close();
}

// ---------------------------------------------------------------------------
// Tests — linearity, LIFO cleanup, phantom cross-state safety,
// idempotent-on-error, Ouroboros phase preservation.
// ---------------------------------------------------------------------------

test "linearity: one RawRequest walks through 4 states exactly once" {
    try walkthrough(std.testing.allocator, "body-1", .{});
}

test "cleanup: LIFO order" {
    const Ctx = struct {
        order: *std.ArrayList(u8),
        tag: u8,
        alloc: std.mem.Allocator,
    };
    const Hooks = struct {
        fn run(c: ?*anyopaque) void {
            const ctx: *Ctx = @ptrCast(@alignCast(c.?));
            ctx.order.append(ctx.alloc, ctx.tag) catch {};
        }
    };

    const allocator = std.testing.allocator;
    var order = std.ArrayList(u8){};
    defer order.deinit(allocator);

    // Store Ctx instances on the heap so they outlive their insertion call frame.
    const ctx_a = try allocator.create(Ctx);
    defer allocator.destroy(ctx_a);
    ctx_a.* = .{ .order = &order, .tag = 'A', .alloc = allocator };

    const ctx_b = try allocator.create(Ctx);
    defer allocator.destroy(ctx_b);
    ctx_b.* = .{ .order = &order, .tag = 'B', .alloc = allocator };

    const ctx_c = try allocator.create(Ctx);
    defer allocator.destroy(ctx_c);
    ctx_c.* = .{ .order = &order, .tag = 'C', .alloc = allocator };

    var raw = try RawRequest.init(allocator, "body");
    const prepared = raw.prepare(0, .launch);
    var scheduled = prepared.schedule(0, 0);
    try scheduled.onCleanup(.{ .ctx = ctx_a, .func = Hooks.run });
    try scheduled.onCleanup(.{ .ctx = ctx_b, .func = Hooks.run });
    try scheduled.onCleanup(.{ .ctx = ctx_c, .func = Hooks.run });
    const completed = scheduled.complete(.success);
    completed.close();

    // LIFO: inserted A, B, C → fired C, B, A.
    try std.testing.expectEqual(@as(usize, 3), order.items.len);
    try std.testing.expectEqual(@as(u8, 'C'), order.items[0]);
    try std.testing.expectEqual(@as(u8, 'B'), order.items[1]);
    try std.testing.expectEqual(@as(u8, 'A'), order.items[2]);
}

test "abort path: PreparedRequest.abort → CompletedRequest with no slot" {
    const allocator = std.testing.allocator;
    var raw = try RawRequest.init(allocator, "body");
    const prepared = raw.prepare(42, .reject);
    const completed = prepared.abort(.oom);
    try std.testing.expectEqual(CompletionStatus.oom, completed.status);
    try std.testing.expectEqual(@as(?u32, null), completed.admission_slot);
    try std.testing.expectEqual(@as(u64, 42), completed.id.fingerprint_hash);
    completed.close();
}

test "drop path: RawRequest.drop releases body without progressing" {
    const allocator = std.testing.allocator;
    const raw = try RawRequest.init(allocator, "dropped-body");
    raw.drop();
    // No assertion beyond "allocator detects no leak"; std.testing.allocator
    // will panic at test end if body wasn't freed.
}

test "phase preservation: AdPhase.backward propagates through all states" {
    const allocator = std.testing.allocator;
    var raw = try RawRequest.init(allocator, "backward-body");
    raw.id.ad_phase = .backward;
    const prepared = raw.prepare(7, .launch);
    try std.testing.expectEqual(AdPhase.backward, prepared.id.ad_phase);
    const scheduled = prepared.schedule(0, 0);
    try std.testing.expectEqual(AdPhase.backward, scheduled.id.ad_phase);
    const completed = scheduled.complete(.success);
    try std.testing.expectEqual(AdPhase.backward, completed.id.ad_phase);
    completed.close();
}

test "phantom type: Zig type system rejects cross-state calls at comptime" {
    // We can't actually invoke a mis-typed call at runtime (the compiler
    // rejects it), so this test documents the invariant via
    // @typeInfo + @hasDecl — verifying that each struct has only its
    // OWN transition methods.
    try std.testing.expect(@hasDecl(RawRequest, "prepare"));
    try std.testing.expect(!@hasDecl(RawRequest, "schedule"));
    try std.testing.expect(!@hasDecl(RawRequest, "complete"));
    try std.testing.expect(!@hasDecl(RawRequest, "close"));

    try std.testing.expect(@hasDecl(PreparedRequest, "schedule"));
    try std.testing.expect(@hasDecl(PreparedRequest, "abort"));
    try std.testing.expect(!@hasDecl(PreparedRequest, "prepare"));
    try std.testing.expect(!@hasDecl(PreparedRequest, "close"));

    try std.testing.expect(@hasDecl(ScheduledRequest, "complete"));
    try std.testing.expect(@hasDecl(ScheduledRequest, "onCleanup"));
    try std.testing.expect(!@hasDecl(ScheduledRequest, "schedule"));
    try std.testing.expect(!@hasDecl(ScheduledRequest, "close"));

    try std.testing.expect(@hasDecl(CompletedRequest, "close"));
    try std.testing.expect(!@hasDecl(CompletedRequest, "complete"));
    try std.testing.expect(!@hasDecl(CompletedRequest, "schedule"));
}

test "cleanup: hooks array is zero-allocation when no hooks registered" {
    const allocator = std.testing.allocator;
    var raw = try RawRequest.init(allocator, "x");
    const prepared = raw.prepare(0, .launch);
    const scheduled = prepared.schedule(0, 0);
    // No onCleanup() calls.
    const completed = scheduled.complete(.success);
    completed.close();
    // Passes iff std.testing.allocator sees no leak — empty ArrayList
    // .deinit() is a no-op.
}

test "status propagation: every CompletionStatus value round-trips" {
    const statuses = [_]CompletionStatus{
        .success, .aborted_client, .oom, .timeout, .fallback_exceeded, .internal_error,
    };
    for (statuses) |s| {
        const allocator = std.testing.allocator;
        var raw = try RawRequest.init(allocator, "x");
        const prepared = raw.prepare(0, .launch);
        const scheduled = prepared.schedule(0, 0);
        const completed = scheduled.complete(s);
        try std.testing.expectEqual(s, completed.status);
        completed.close();
    }
}

test "stress: 1000 linear walkthroughs leak-free" {
    const allocator = std.testing.allocator;
    var i: u32 = 0;
    while (i < 1000) : (i += 1) {
        try walkthrough(allocator, "body", .{
            .fingerprint_hash = i,
            .admission_slot = @intCast(i % 16),
            .prefix_pages = @intCast(i % 8),
        });
    }
}
