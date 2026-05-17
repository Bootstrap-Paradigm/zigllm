// admission.zig — AdmissionGateArrow (T2 of the HTTP arrow pipeline).
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis C and
// experiments/zigllm/BACKLOG_MANIFESTO_INTEGRATION.md row T2.
//
// What this module is:
//   A single `arrow.Arrow(Ctx, Request, AdmittedRequest, AdmissionErr)`
//   that consults a PagedAdmission-shaped resource algebra, decides
//   admit/reject, and either returns the request paired with a Slot
//   assignment or short-circuits with a typed rejection reason.
//
//   This is the second arrow in the 6-stage HTTP pipeline
//
//       RequestParse → Admission → ChatApply → PrefixMatch → Grammar → Emit
//
//   (T1..T6 in the backlog). It runs after T1 has parsed the body but
//   before any allocator-touching work (template expansion, prefix
//   scan). Keeping admission *pure-decision* at this position means a
//   503 costs O(1) — we never hydrate a large prompt into KV just to
//   throw it away.
//
// Type gap reverse-engineered from serve.zig pain:
//   Today `setupConnection` inlines the admission check a few hundred
//   lines into the procedural soup. It reads
//     - `cfg.admission_policy == .page_budget` → consult scheduler.admission
//     - max_in_flight counter                  → concurrent cap
//     - per-client-ip bucket                   → rate cap
//   and if ANY fails, it jumps to a shared "return 503 with reason"
//   epilogue whose message is assembled from three independent enums.
//   That's the coproduct-by-convention smell — the compiler has no
//   idea these three concerns converge on one error surface, so
//   reorderings and new rejection reasons cost an audit every time.
//
//   The arrow flips this: one sum type (`AdmissionErr`), one decision
//   site, and the rest of the pipeline can't even *see* a rejected
//   request because the err short-circuits `andThen`.
//
// Structural constraint on Ctx (axis C convention):
//   - `Ctx.admission` must be a pointer to a value whose type exposes
//     `.admit(slot: u32, n_prompt: u32, n_expected_gen: u32) -> D`
//     where `D` has `.admitted: bool` and `.reason: <enum-like>`.
//     `PagedAdmission` matches this shape. A `FakeAdmission` for
//     tests also matches — see tests below.
//   - `Ctx.next_slot` must be `u32` (monotonic slot assigner; the
//     arrow increments it on accept so the next arrow invocation gets
//     a fresh slot). This is stand-in behaviour; the real scheduler
//     assigns slots differently, but for admission we only need a
//     single u32 pulled from anywhere.
//   - `Ctx.concurrency_cap` (optional) — max in-flight slot count. If
//     `in_flight >= concurrency_cap`, the arrow rejects with
//     `.concurrent_cap` BEFORE calling admission (saves the
//     bookkeeping churn). When the field is absent, the check is
//     compile-time disabled.
//   - `Ctx.rate_budget` (optional) — a small integer "tokens in the
//     rate bucket". If present, the arrow decrements it on accept
//     and rejects with `.rate_limited` when it reaches 0. Again,
//     comptime-off when the field is absent.
//
//   Enforced at comptime by `@hasField`. Ctx types missing `admission`
//   fail to compile with a readable message.
//
// Why a FakeAdmission in tests instead of a real PagedAdmission:
//   Standing up a real PagedAdmission pulls in PagePool + PageTable +
//   PagedKvAdapter (1100+ LOC), which is fine for the integration test
//   living under scheduler/paged_kv_admission.zig (6 tests there
//   already). At the arrow layer the contract is purely "got a
//   decision object back"; a 30-LOC FakeAdmission exercises every
//   branch of the arrow without re-exercising the pool invariants.
//   This matches the unit-vs-integration split the instrument.zig
//   tests use (they mock trace, not the real /metrics endpoint).
//
// Axis cross-references:
//   - axis C (arrow pipeline)   — this IS an arrow; composes under
//     `andThen` with T1 / T3..T6.
//   - axis D (linear handle)    — the `Slot` returned here becomes
//     input to T4 (`acquireSessionWithPrefix`), which produces the
//     handle. This arrow does NOT yet mint a handle; that's T4's job.
//   - axis E (prompt boundary)  — `pages_requested` here and
//     `EffectivePrefix` at T4 both derive from the same `n_prompt`.
//     They don't overlap yet; future wiring could check
//     `n_prompt ≤ cfg.max_prompt_tokens` at this arrow and emit a
//     `.prompt_too_long` variant.
//   - axis F (trace)            — callers wrap with
//     `instrument(... .admission_accept, .admission_reject, this)`
//     at integration time (T7/T8). No trace dependency here.

const std = @import("std");
const arrow = @import("arrow");

/// Placeholder Request struct. The canonical `Request` is being defined
/// in the T1 RequestParseArrow worktree (claude-arrow-request-parse).
/// At integration the two will reconcile on structural shape — only the
/// fields this arrow reads matter.
///
/// Fields used by admission:
///   - `n_prompt_tokens`     — tokens after template expansion. Admission
///     uses this + `n_expected_gen` to size the page reservation.
///   - `n_expected_gen`      — caller-requested max_tokens. 0 is legal
///     and means "as many as fit".
///   - `client_id`           — optional identifier for future per-tenant
///     accounting. Unused by the core gate; carried through for T3+.
pub const Request = struct {
    n_prompt_tokens: u32,
    n_expected_gen: u32 = 0,
    client_id: u32 = 0,
};

/// Output on admit: the Request paired with the resource slot the
/// scheduler / next arrow must use. Keeping Request flowing through
/// means T3..T6 don't re-parse anything and the arrow remains a
/// pure *augmentation* of T1's output.
pub const AdmittedRequest = struct {
    slot: u32,
    request: Request,
    /// Diagnostic: the page-budget reservation the gate approved.
    /// Integration can mirror this into /metrics/admission_last or a
    /// trace event. Not strictly required for correctness.
    pages_reserved: u32 = 0,
};

/// Closed enum of rejection reasons. Closed by design (same
/// discipline as `trace.EventKind`): adding a reason is a compile-
/// time change at every match site, not a silent string.
///
/// The first three mirror the `AdmissionReason` variants exposed by
/// `paged_kv_admission.PagedAdmission`; the last two are arrow-level
/// concerns (rate/concurrency) that the gate enforces before the
/// pool is consulted.
pub const AdmissionErr = enum {
    /// Page pool exhausted — prompt + expected gen don't fit.
    page_budget,
    /// Requested slot is already in flight (rare; slot collisions are
    /// the scheduler's to allocate, but the gate passes through the
    /// pool's decision).
    slot_taken,
    /// Scheduler-level upper bound on concurrent sessions hit.
    concurrent_cap,
    /// Token-bucket rate limiter fired.
    rate_limited,
    /// Pool reported a decision type the gate didn't know how to map —
    /// defensive default. Should be unreachable in well-configured
    /// deployments; surfaces as a 500, not a 503.
    internal,

    pub fn httpStatus(self: AdmissionErr) u16 {
        return switch (self) {
            .internal => 500,
            else => 503,
        };
    }

    pub fn text(self: AdmissionErr) []const u8 {
        return switch (self) {
            .page_budget => "page pool at capacity",
            .slot_taken => "request slot already in use",
            .concurrent_cap => "concurrent request cap reached",
            .rate_limited => "rate limit exceeded",
            .internal => "internal admission error",
        };
    }
};

/// Build an AdmissionGateArrow for a given Ctx type. The Ctx is
/// comptime; the structural fields it must carry are listed at the top
/// of this file.
///
/// Returns a plain `*const fn(*Ctx, Request) Result(AdmittedRequest,
/// AdmissionErr)` — a normal `arrow.Arrow` — so callers can drop it
/// directly into `arrow.andThen(..., T1, this, T3, ...)`.
pub fn admissionGateArrow(comptime Ctx: type) arrow.Arrow(Ctx, Request, AdmittedRequest, AdmissionErr) {
    // Structural shape check — fail fast with a readable error if Ctx
    // is missing the admission pointer. The runtime cost is zero.
    comptime {
        if (!@hasField(Ctx, "admission")) {
            @compileError(
                "admissionGateArrow: Ctx must have field `admission: *<PagedAdmissionLike>`" ++
                    " exposing `.admit(slot, n_prompt, n_expected_gen)`",
            );
        }
        if (!@hasField(Ctx, "next_slot")) {
            @compileError(
                "admissionGateArrow: Ctx must have field `next_slot: u32` for slot assignment",
            );
        }
    }

    return struct {
        fn gate(ctx: *Ctx, req: Request) arrow.Result(AdmittedRequest, AdmissionErr) {
            // Pre-gate rate/concurrency checks. Kept BEFORE the pool
            // call so the pool's internal counters never see a
            // request we were going to reject anyway. The comptime
            // gating means Ctxs that don't carry these fields pay no
            // runtime cost.
            if (comptime @hasField(Ctx, "concurrency_cap") and @hasField(Ctx, "in_flight")) {
                if (ctx.in_flight >= ctx.concurrency_cap) {
                    return .{ .err = .concurrent_cap };
                }
            }
            if (comptime @hasField(Ctx, "rate_budget")) {
                if (ctx.rate_budget == 0) {
                    return .{ .err = .rate_limited };
                }
            }

            const slot = ctx.next_slot;
            const decision = ctx.admission.admit(
                slot,
                req.n_prompt_tokens,
                req.n_expected_gen,
            );

            if (!decision.admitted) {
                // Map the admission reason into our closed rejection
                // enum. The reason field is duck-typed; we match on
                // the enum tag name so `PagedAdmission.AdmissionReason`
                // and test fakes can both be accepted without a
                // shared interface declaration.
                return .{ .err = mapReason(@TypeOf(decision), decision) };
            }

            // Accept path — commit the bookkeeping AFTER the pool
            // said yes so we don't leak slots on rejected requests.
            ctx.next_slot += 1;
            if (comptime @hasField(Ctx, "in_flight")) {
                ctx.in_flight += 1;
            }
            if (comptime @hasField(Ctx, "rate_budget")) {
                ctx.rate_budget -= 1;
            }

            const pages: u32 = if (comptime @hasField(@TypeOf(decision), "pages_requested"))
                decision.pages_requested
            else
                0;

            return .{ .ok = .{
                .slot = slot,
                .request = req,
                .pages_reserved = pages,
            } };
        }
    }.gate;
}

/// Translate a decision's reason field into our closed `AdmissionErr`.
/// Structural match on tag name — keeps the arrow decoupled from the
/// concrete reason enum, so both `paged_kv_admission.AdmissionReason`
/// (serve-time) and test fakes plug in without a shared interface.
fn mapReason(comptime D: type, decision: D) AdmissionErr {
    if (!@hasField(D, "reason")) return .internal;
    const reason = decision.reason;
    // `reason` is an enum. Compare via @tagName so the mapping
    // survives enum field re-ordering and decouples from the
    // upstream enum's numeric layout.
    const name = @tagName(reason);
    if (std.mem.eql(u8, name, "over_capacity")) return .page_budget;
    if (std.mem.eql(u8, name, "slot_taken")) return .slot_taken;
    if (std.mem.eql(u8, name, "slot_out_of_range")) return .internal;
    if (std.mem.eql(u8, name, "rate_limited")) return .rate_limited;
    if (std.mem.eql(u8, name, "concurrent_cap")) return .concurrent_cap;
    if (std.mem.eql(u8, name, "internal_error")) return .internal;
    return .internal;
}

// ---------------------------------------------------------------
// Tests — FakeAdmission drives every branch of the arrow.
//
// We deliberately do NOT instantiate a real PagedAdmission here.
// `paged_kv_admission.zig` owns the pool-invariant tests (6 of them,
// already green). At this layer the contract is
// "given an admission object with .admit, translate its decision".
// The fake lets us exercise every branch of that translation without
// re-instantiating the pool machinery and its 1100 LOC of deps.
// ---------------------------------------------------------------

const testing = std.testing;

/// Reason enum that matches PagedAdmission.AdmissionReason's tag
/// names. The arrow's `mapReason` dispatches by @tagName so we don't
/// need to import the real one.
const FakeReason = enum {
    admitted,
    over_capacity,
    slot_taken,
    slot_out_of_range,
    rate_limited,
    concurrent_cap,
    internal_error,
};

const FakeDecision = struct {
    admitted: bool,
    reason: FakeReason,
    pages_requested: u32 = 0,
};

/// A PagedAdmission-shaped stub the arrow can consult. Scripted via
/// `script` so a test can queue the sequence of decisions it wants.
/// When the script runs out the stub returns `.over_capacity`.
const FakeAdmission = struct {
    script: []const FakeDecision,
    idx: usize = 0,
    admit_calls: u32 = 0,

    fn admit(self: *FakeAdmission, slot: u32, n_prompt: u32, n_expected_gen: u32) FakeDecision {
        _ = slot;
        _ = n_prompt;
        _ = n_expected_gen;
        self.admit_calls += 1;
        if (self.idx >= self.script.len) {
            return .{ .admitted = false, .reason = .over_capacity };
        }
        const d = self.script[self.idx];
        self.idx += 1;
        return d;
    }
};

/// Minimal Ctx for the happy-path accept test. Only the two required
/// fields — `admission` and `next_slot`. Exercises the "Ctx without
/// concurrency_cap / rate_budget compiles fine" branch of the comptime
/// gating.
const MinCtx = struct {
    admission: *FakeAdmission,
    next_slot: u32,
};

test "accept: admission gate returns AdmittedRequest with slot + pages" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = true, .reason = .admitted, .pages_requested = 3 },
        },
    };
    var ctx = MinCtx{ .admission = &fake, .next_slot = 7 };

    const gate = comptime admissionGateArrow(MinCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 32, .n_expected_gen = 16 });

    try testing.expect(r.isOk());
    const accepted = r.unwrap();
    try testing.expectEqual(@as(u32, 7), accepted.slot);
    try testing.expectEqual(@as(u32, 3), accepted.pages_reserved);
    try testing.expectEqual(@as(u32, 32), accepted.request.n_prompt_tokens);
    try testing.expectEqual(@as(u32, 16), accepted.request.n_expected_gen);

    // Accept path must have advanced the slot counter and called the
    // pool exactly once.
    try testing.expectEqual(@as(u32, 8), ctx.next_slot);
    try testing.expectEqual(@as(u32, 1), fake.admit_calls);
}

test "reject-page-budget: over_capacity → AdmissionErr.page_budget" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = false, .reason = .over_capacity, .pages_requested = 9 },
        },
    };
    var ctx = MinCtx{ .admission = &fake, .next_slot = 2 };

    const gate = comptime admissionGateArrow(MinCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 128, .n_expected_gen = 64 });

    try testing.expect(!r.isOk());
    try testing.expectEqual(AdmissionErr.page_budget, r.err);
    try testing.expectEqual(@as(u16, 503), r.err.httpStatus());

    // Reject must NOT advance the slot counter (don't leak slots on
    // rejected requests).
    try testing.expectEqual(@as(u32, 2), ctx.next_slot);
    try testing.expectEqual(@as(u32, 1), fake.admit_calls);
}

/// Ctx that also carries a concurrency cap, so we exercise the
/// pre-pool check branch of the arrow.
const ConcurrencyCtx = struct {
    admission: *FakeAdmission,
    next_slot: u32,
    in_flight: u32,
    concurrency_cap: u32,
};

test "reject-concurrent: in_flight>=cap → .concurrent_cap without consulting pool" {
    var fake = FakeAdmission{
        // Script would accept if we ever asked — ensures the arrow
        // short-circuits BEFORE hitting the pool.
        .script = &.{
            .{ .admitted = true, .reason = .admitted, .pages_requested = 1 },
        },
    };
    var ctx = ConcurrencyCtx{
        .admission = &fake,
        .next_slot = 0,
        .in_flight = 4,
        .concurrency_cap = 4,
    };

    const gate = comptime admissionGateArrow(ConcurrencyCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 16 });

    try testing.expect(!r.isOk());
    try testing.expectEqual(AdmissionErr.concurrent_cap, r.err);
    // Crucial: pool was NEVER consulted on the reject path.
    try testing.expectEqual(@as(u32, 0), fake.admit_calls);
    // State unchanged.
    try testing.expectEqual(@as(u32, 4), ctx.in_flight);
    try testing.expectEqual(@as(u32, 0), ctx.next_slot);
}

test "accept under concurrency cap increments in_flight" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = true, .reason = .admitted, .pages_requested = 2 },
        },
    };
    var ctx = ConcurrencyCtx{
        .admission = &fake,
        .next_slot = 10,
        .in_flight = 2,
        .concurrency_cap = 4,
    };

    const gate = comptime admissionGateArrow(ConcurrencyCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 16, .n_expected_gen = 8 });

    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 3), ctx.in_flight);
    try testing.expectEqual(@as(u32, 11), ctx.next_slot);
    try testing.expectEqual(@as(u32, 1), fake.admit_calls);
}

/// Ctx with a rate-bucket. The arrow decrements the bucket on accept
/// and rejects with .rate_limited when the bucket hits 0.
const RateCtx = struct {
    admission: *FakeAdmission,
    next_slot: u32,
    rate_budget: u32,
};

test "reject-rate: empty rate_budget → .rate_limited without consulting pool" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = true, .reason = .admitted, .pages_requested = 1 },
        },
    };
    var ctx = RateCtx{
        .admission = &fake,
        .next_slot = 0,
        .rate_budget = 0,
    };

    const gate = comptime admissionGateArrow(RateCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 8 });

    try testing.expect(!r.isOk());
    try testing.expectEqual(AdmissionErr.rate_limited, r.err);
    // Pool was not consulted.
    try testing.expectEqual(@as(u32, 0), fake.admit_calls);
}

test "accept under rate budget decrements the bucket" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = true, .reason = .admitted, .pages_requested = 1 },
            .{ .admitted = true, .reason = .admitted, .pages_requested = 1 },
        },
    };
    var ctx = RateCtx{
        .admission = &fake,
        .next_slot = 0,
        .rate_budget = 2,
    };

    const gate = comptime admissionGateArrow(RateCtx);
    const r1 = gate(&ctx, .{ .n_prompt_tokens = 8 });
    try testing.expect(r1.isOk());
    try testing.expectEqual(@as(u32, 1), ctx.rate_budget);

    const r2 = gate(&ctx, .{ .n_prompt_tokens = 8 });
    try testing.expect(r2.isOk());
    try testing.expectEqual(@as(u32, 0), ctx.rate_budget);

    // Third call must fail rate-check BEFORE hitting the pool.
    const r3 = gate(&ctx, .{ .n_prompt_tokens = 8 });
    try testing.expect(!r3.isOk());
    try testing.expectEqual(AdmissionErr.rate_limited, r3.err);
    try testing.expectEqual(@as(u32, 2), fake.admit_calls);
}

test "pool reason slot_taken maps to AdmissionErr.slot_taken" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = false, .reason = .slot_taken },
        },
    };
    var ctx = MinCtx{ .admission = &fake, .next_slot = 5 };

    const gate = comptime admissionGateArrow(MinCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 16 });

    try testing.expect(!r.isOk());
    try testing.expectEqual(AdmissionErr.slot_taken, r.err);
}

test "pool reason slot_out_of_range maps to internal (500, not 503)" {
    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = false, .reason = .slot_out_of_range },
        },
    };
    var ctx = MinCtx{ .admission = &fake, .next_slot = 5 };

    const gate = comptime admissionGateArrow(MinCtx);
    const r = gate(&ctx, .{ .n_prompt_tokens = 16 });

    try testing.expect(!r.isOk());
    try testing.expectEqual(AdmissionErr.internal, r.err);
    try testing.expectEqual(@as(u16, 500), r.err.httpStatus());
}

test "composes under andThen: T_pre → admission → T_post sees AdmittedRequest" {
    // Tiny two-arrow pipeline proves the arrow obeys axis C's
    // composition contract. T_pre simulates T1 (RequestParse) by
    // returning a Request from some integer input; T_post asserts
    // the happy-path shape reaches it.
    const OuterErr = AdmissionErr;

    const T_pre = struct {
        fn pre(ctx: *MinCtx, a: u32) arrow.Result(Request, OuterErr) {
            _ = ctx;
            return .{ .ok = .{ .n_prompt_tokens = a, .n_expected_gen = a / 2 } };
        }
    }.pre;

    const T_post = struct {
        fn post(ctx: *MinCtx, a: AdmittedRequest) arrow.Result(u32, OuterErr) {
            _ = ctx;
            // Return a derived summary so the test can observe the
            // admitted request flowed all the way through.
            return .{ .ok = a.slot * 1000 + a.request.n_prompt_tokens };
        }
    }.post;

    const gate = comptime admissionGateArrow(MinCtx);
    const pipe1 = comptime arrow.andThen(MinCtx, u32, Request, AdmittedRequest, OuterErr, T_pre, gate);
    const pipe2 = comptime arrow.andThen(MinCtx, u32, AdmittedRequest, u32, OuterErr, pipe1, T_post);

    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = true, .reason = .admitted, .pages_requested = 2 },
        },
    };
    var ctx = MinCtx{ .admission = &fake, .next_slot = 42 };

    const r = pipe2(&ctx, 64);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 42 * 1000 + 64), r.unwrap());
    try testing.expectEqual(@as(u32, 43), ctx.next_slot);
}

test "err short-circuits: T_post never runs when admission rejects" {
    const Sentinel = struct {
        var calls: u32 = 0;
    };

    const T_pre = struct {
        fn pre(ctx: *MinCtx, a: u32) arrow.Result(Request, AdmissionErr) {
            _ = ctx;
            return .{ .ok = .{ .n_prompt_tokens = a } };
        }
    }.pre;

    const T_post = struct {
        fn post(ctx: *MinCtx, a: AdmittedRequest) arrow.Result(u32, AdmissionErr) {
            _ = ctx;
            _ = a;
            Sentinel.calls += 1;
            return .{ .ok = 0 };
        }
    }.post;

    Sentinel.calls = 0;

    const gate = comptime admissionGateArrow(MinCtx);
    const pipe1 = comptime arrow.andThen(MinCtx, u32, Request, AdmittedRequest, AdmissionErr, T_pre, gate);
    const pipe2 = comptime arrow.andThen(MinCtx, u32, AdmittedRequest, u32, AdmissionErr, pipe1, T_post);

    var fake = FakeAdmission{
        .script = &.{
            .{ .admitted = false, .reason = .over_capacity },
        },
    };
    var ctx = MinCtx{ .admission = &fake, .next_slot = 0 };

    const r = pipe2(&ctx, 999);
    try testing.expect(!r.isOk());
    try testing.expectEqual(AdmissionErr.page_budget, r.err);
    try testing.expectEqual(@as(u32, 0), Sentinel.calls); // T_post never ran
    try testing.expectEqual(@as(u32, 0), ctx.next_slot); // slot not advanced
}

test "AdmissionErr.text renders human-readable reasons" {
    try testing.expectEqualStrings("page pool at capacity", AdmissionErr.page_budget.text());
    try testing.expectEqualStrings("rate limit exceeded", AdmissionErr.rate_limited.text());
    try testing.expectEqualStrings("concurrent request cap reached", AdmissionErr.concurrent_cap.text());
    try testing.expectEqualStrings("internal admission error", AdmissionErr.internal.text());
    try testing.expectEqualStrings("request slot already in use", AdmissionErr.slot_taken.text());
}
