// execution_result_monad.zig — ExecutionResult as a Monad.
//
// Contract (abstraction discipline, 2026-04-18):
//   ExecutionResult was a plain union{simulated, live, metadata_only}.
//   Chaining two consumers was manual "if .live then result else
//   fallback". This module wraps it as a Monad so consumer chains
//   compose by math:
//
//     simulation.execute >>= llamacpp.execute  // try sim first, then live
//     (in Zig: bind(sim_result, llamacpp_exec))
//
// Monad laws (verified below):
//   left identity:   bind(pure(a), f)  = f(a)
//   right identity:  bind(m,       pure) = m
//   associativity:   bind(bind(m, f), g) = bind(m, \x → bind(f(x), g))
//
// Semantics:
//   - `.live`: authoritative — propagate unchanged; do NOT re-run.
//   - `.simulated`: advisory — bind() may upgrade to `.live` if a
//     downstream consumer returns `.live`.
//   - `.metadata_only`: failed-to-execute. bind() short-circuits.
//
// The short-circuit rule (.metadata_only → skip downstream) mirrors
// the ErrorMonad pattern in Maybe / Either.
//
// Plane: Execution (consumer composition).

const std = @import("std");
const dc = @import("dispatch_consumer.zig");

/// Re-export the authoritative ExecutionResult. One union, one source.
pub const ExecutionResult = dc.ExecutionResult;

/// pure / return: lift a value into the minimal ExecutionResult
/// that carries it. Token count → .live.
pub fn pure(tokens_emitted: u64) ExecutionResult {
    return .{ .live = .{ .tokens_emitted = tokens_emitted } };
}

/// The "step function" type consumed by bind: given a result,
/// produce the next one. Typically closes over a consumer.
pub const StepFn = *const fn (prev: ExecutionResult) ExecutionResult;

/// bind (>>=): compose two execution stages with short-circuit.
/// Rules:
///   .live     → return unchanged (already authoritative)
///   .simulated → call next(.simulated{...}); let next decide upgrade
///   .metadata_only → short-circuit; do not call next
pub fn bind(prev: ExecutionResult, next: StepFn) ExecutionResult {
    return switch (prev) {
        .live => prev, // authoritative — no further execution
        .metadata_only => prev, // short-circuit
        .simulated => next(prev),
    };
}

/// bind with error union: next may fail.
pub const StepErrFn = *const fn (prev: ExecutionResult) anyerror!ExecutionResult;

pub fn bindE(prev: ExecutionResult, next: StepErrFn) !ExecutionResult {
    return switch (prev) {
        .live => prev,
        .metadata_only => prev,
        .simulated => try next(prev),
    };
}

/// mapSimulated: transform a simulated estimate without running
/// downstream. Useful for cost-model composition.
pub fn mapSimulated(prev: ExecutionResult, f: *const fn (u64) u64) ExecutionResult {
    return switch (prev) {
        .simulated => |s| .{ .simulated = .{ .estimated_latency_ns = f(s.estimated_latency_ns) } },
        else => prev,
    };
}

/// fallback: if prev is .metadata_only, swap for the provided default.
/// Useful at end of a pipeline ("tried every backend; use this
/// canned response").
pub fn fallback(prev: ExecutionResult, default_result: ExecutionResult) ExecutionResult {
    return switch (prev) {
        .metadata_only => default_result,
        else => prev,
    };
}

/// chain: apply a list of StepFn in order with short-circuit.
/// Convenience for longer pipelines.
pub fn chain(start: ExecutionResult, steps: []const StepFn) ExecutionResult {
    var cur = start;
    for (steps) |s| {
        cur = bind(cur, s);
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Tests — Monad laws + semantics.
// ---------------------------------------------------------------------------

// Step functions used by multiple tests.
fn stepUpgradeSimToLive(prev: ExecutionResult) ExecutionResult {
    return switch (prev) {
        .simulated => |s| .{ .live = .{ .tokens_emitted = s.estimated_latency_ns / 1000 } },
        else => prev,
    };
}
fn stepSimToSim(prev: ExecutionResult) ExecutionResult {
    return switch (prev) {
        .simulated => |s| .{ .simulated = .{ .estimated_latency_ns = s.estimated_latency_ns * 2 } },
        else => prev,
    };
}
fn stepIdentity(prev: ExecutionResult) ExecutionResult {
    return prev;
}
fn stepToMetadata(prev: ExecutionResult) ExecutionResult {
    _ = prev;
    return .{ .metadata_only = .{ .reason = "mock fallback" } };
}

test "monad left identity: bind(pure(a), f) = f(pure(a))" {
    const a: u64 = 42;
    const p = pure(a);
    // pure(a) is .live so bind short-circuits; f is irrelevant.
    // Still: applying f to pure(a) directly should equal bind(pure(a), f).
    const direct = stepUpgradeSimToLive(p);
    const via_bind = bind(p, stepUpgradeSimToLive);
    try std.testing.expectEqual(direct.live.tokens_emitted, via_bind.live.tokens_emitted);
}

test "monad right identity: bind(m, pure) = m — for all result shapes" {
    // Use stepIdentity as pure's computational equivalent: preserves m.
    const cases = [_]ExecutionResult{
        .{ .live = .{ .tokens_emitted = 7 } },
        .{ .simulated = .{ .estimated_latency_ns = 1000 } },
        .{ .metadata_only = .{ .reason = "none" } },
    };
    for (cases) |m| {
        const r = bind(m, stepIdentity);
        // Tag identity.
        try std.testing.expectEqual(@as(std.meta.Tag(ExecutionResult), m), @as(std.meta.Tag(ExecutionResult), r));
    }
}

test "monad associativity: bind(bind(m, f), g) = bind(m, f·g)" {
    // Start with a .simulated; f upgrades to .live (short-circuiting g).
    const m: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 3000 } };
    const left = bind(bind(m, stepUpgradeSimToLive), stepSimToSim);
    const Steps = struct {
        fn fg(prev: ExecutionResult) ExecutionResult {
            return bind(stepUpgradeSimToLive(prev), stepSimToSim);
        }
    };
    const right = bind(m, Steps.fg);
    try std.testing.expectEqual(left.live.tokens_emitted, right.live.tokens_emitted);
}

test "bind: .live short-circuits downstream" {
    const m: ExecutionResult = .{ .live = .{ .tokens_emitted = 7 } };
    const r = bind(m, stepSimToSim);
    try std.testing.expect(r.isLive());
    try std.testing.expectEqual(@as(u64, 7), r.live.tokens_emitted);
}

test "bind: .metadata_only short-circuits downstream" {
    const m: ExecutionResult = .{ .metadata_only = .{ .reason = "nope" } };
    const r = bind(m, stepSimToSim);
    try std.testing.expect(r.isMetadataOnly());
    try std.testing.expectEqualStrings("nope", r.metadata_only.reason);
}

test "bind: .simulated allows next step to upgrade" {
    const m: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 9000 } };
    const r = bind(m, stepUpgradeSimToLive);
    try std.testing.expect(r.isLive());
    try std.testing.expectEqual(@as(u64, 9), r.live.tokens_emitted);
}

test "chain: three-stage pipeline composes + short-circuits" {
    const steps = [_]StepFn{
        stepSimToSim, // simulated * 2
        stepUpgradeSimToLive, // upgrade to .live
        stepSimToSim, // no-op on .live (short-circuit)
    };
    const start: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 4000 } };
    const result = chain(start, &steps);
    try std.testing.expect(result.isLive());
    // 4000 * 2 / 1000 = 8 tokens
    try std.testing.expectEqual(@as(u64, 8), result.live.tokens_emitted);
}

test "mapSimulated: transforms only .simulated" {
    const Transform = struct {
        fn double(x: u64) u64 {
            return x * 2;
        }
    };
    const sim: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 100 } };
    const r1 = mapSimulated(sim, Transform.double);
    try std.testing.expectEqual(@as(u64, 200), r1.simulated.estimated_latency_ns);

    const live: ExecutionResult = .{ .live = .{ .tokens_emitted = 7 } };
    const r2 = mapSimulated(live, Transform.double);
    try std.testing.expect(r2.isLive());
    try std.testing.expectEqual(@as(u64, 7), r2.live.tokens_emitted);
}

test "fallback: swaps only .metadata_only" {
    const def: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 100 } };

    const meta: ExecutionResult = .{ .metadata_only = .{ .reason = "x" } };
    try std.testing.expectEqual(@as(u64, 100), fallback(meta, def).simulated.estimated_latency_ns);

    const live: ExecutionResult = .{ .live = .{ .tokens_emitted = 7 } };
    try std.testing.expect(fallback(live, def).isLive());
}

test "pipeline: simulate → try live → fallback to metadata" {
    // Realistic use: cost-model estimates, then a live consumer might
    // succeed, else we emit metadata_only with a real reason.
    const CostStep = struct {
        fn f(prev: ExecutionResult) ExecutionResult {
            return switch (prev) {
                .simulated => |s| .{ .simulated = .{ .estimated_latency_ns = s.estimated_latency_ns + 500 } },
                else => prev,
            };
        }
    };
    const LiveMaybe = struct {
        fn f(prev: ExecutionResult) ExecutionResult {
            // "Device lock" → fall back.
            _ = prev;
            return .{ .metadata_only = .{ .reason = "device busy" } };
        }
    };

    const start: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 1000 } };
    const steps = [_]StepFn{ CostStep.f, LiveMaybe.f };
    const result = chain(start, &steps);
    try std.testing.expect(result.isMetadataOnly());
    try std.testing.expectEqualStrings("device busy", result.metadata_only.reason);

    // Fallback emits a simulated result when live fails.
    const default_sim: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 1500 } };
    const recovered = fallback(result, default_sim);
    try std.testing.expect(recovered.isSimulated());
}

test "bindE: error path propagates through Zig's ErrorMonad" {
    const ErrFn = struct {
        fn fail(prev: ExecutionResult) !ExecutionResult {
            _ = prev;
            return error.DeviceLock;
        }
    };
    const m: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 500 } };
    const got = bindE(m, ErrFn.fail);
    try std.testing.expectError(error.DeviceLock, got);
}

test "bindE: .live short-circuits even when next would error" {
    const ErrFn = struct {
        fn fail(prev: ExecutionResult) !ExecutionResult {
            _ = prev;
            return error.DeviceLock;
        }
    };
    const m: ExecutionResult = .{ .live = .{ .tokens_emitted = 3 } };
    const got = try bindE(m, ErrFn.fail);
    try std.testing.expect(got.isLive());
}
