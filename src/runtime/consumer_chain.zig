// consumer_chain.zig — Fallback consumer pipelines composed via the
// ExecutionResult Monad.
//
// Contract (abstraction discipline, 2026-04-18):
//   ExecutionResult is a Monad. `erm.fallback(prev, next)` swaps
//   `.metadata_only` for `next`, preserving `.live` / `.simulated`.
//   This module threads `fallback` across an ordered consumer list
//   so the usual "try MLX, if dormant try llama.cpp, else fall back
//   to cost-model" pattern becomes an explicit monadic fold instead
//   of an if/else staircase in serve.zig.
//
// Semantics (in order):
//   start       : .metadata_only { reason = "not yet attempted" }
//   for each consumer that covers required effects:
//     result := fallback(result, c.execute(plan))
//   if an iteration already produced .live or .simulated, subsequent
//   consumers are skipped — fallback() is a no-op in that state, and
//   we explicitly break to avoid useless backend calls.
//
// Why this matters:
//   - One source of truth for "how do we pick a dispatch result when
//     multiple consumers are registered?" — today every caller of
//     `pickFor` + `execute` re-implements the fallback.
//   - Tests verify fallback ordering by driving concrete consumer
//     arrays through the chain; Monad laws already pass in
//     `execution_result_monad.zig`.
//
// Plane: Execution (composition glue).

const std = @import("std");
const dc = @import("dispatch_consumer.zig");
const erm = @import("execution_result_monad.zig");

/// Ordered fallback dispatch. Iterates consumers in slice order, skips
/// any that cannot cover the plan's required effects, and stops at the
/// first one that returns .live or .simulated. On execute() error the
/// consumer's outcome is treated as `.metadata_only { reason = err }`
/// so the chain keeps trying.
///
/// Caller owns the returned ExecutionResult (no allocations, by value).
pub fn dispatchFallbackChain(
    plan: *const dc.DispatchPlanView,
    consumers: []const dc.DispatchConsumer,
) dc.ExecutionResult {
    var result: dc.ExecutionResult = .{
        .metadata_only = .{ .reason = "not yet attempted" },
    };
    for (consumers) |c| {
        // Skip consumers whose declared capabilities can't cover the plan's
        // phase + required effects. validateByCapabilities returns err on
        // mismatch — map err → skip.
        const cap = c.capabilities();
        dc.validateByCapabilities(cap, plan) catch continue;
        // If we already have an authoritative or advisory answer, stop.
        switch (result) {
            .live, .simulated => break,
            .metadata_only => {},
        }
        const attempt: dc.ExecutionResult = c.execute(plan) catch |e| .{
            .metadata_only = .{ .reason = @errorName(e) },
        };
        // erm.fallback keeps `result` if it wasn't .metadata_only;
        // otherwise swaps to `attempt`. With the break above, the
        // non-metadata branch is unreachable here, but using fallback
        // makes the Monad usage explicit at the point of composition.
        result = erm.fallback(result, attempt);
    }
    return result;
}

/// Convenience: pick the best single consumer that covers the plan
/// and return its result. Same as dispatchFallbackChain with one
/// element, useful when callers already selected a consumer via
/// `ConsumerRegistry.pickFor`.
pub fn dispatchOne(
    plan: *const dc.DispatchPlanView,
    consumer: dc.DispatchConsumer,
) dc.ExecutionResult {
    return dispatchFallbackChain(plan, &.{consumer});
}

// ---------------------------------------------------------------------------
// Tests — fallback ordering + short-circuit.
// ---------------------------------------------------------------------------

/// Minimal stub consumer that always returns a fixed ExecutionResult.
const StubConsumer = struct {
    caps: dc.ConsumerCapability,
    result: dc.ExecutionResult,
    call_count: *usize,

    fn capabilitiesImpl(ptr: *anyopaque) dc.ConsumerCapability {
        const self: *StubConsumer = @ptrCast(@alignCast(ptr));
        return self.caps;
    }
    fn validateImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!void {
        _ = ptr;
        _ = plan;
    }
    fn executeImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
        _ = plan;
        const self: *StubConsumer = @ptrCast(@alignCast(ptr));
        self.call_count.* += 1;
        return self.result;
    }

    fn consumer(self: *StubConsumer) dc.DispatchConsumer {
        return .{
            .ptr = self,
            .vtable = &.{
                .capabilities = capabilitiesImpl,
                .validate = validateImpl,
                .execute = executeImpl,
            },
        };
    }
};

fn makeStub(
    name: []const u8,
    result: dc.ExecutionResult,
    count_ptr: *usize,
) StubConsumer {
    return .{
        .caps = .{
            .name = name,
            .phases = dc.PhaseSet.all(),
            .effects = .{
                .pure = true,
                .reads_external_state = false,
                .writes_external_state = false,
                .async_launch = false,
                .host_callback = false,
                .collective_barrier = false,
                .may_rollback = false,
                .nondeterministic = false,
            },
            .truth_class = .ordinary_live,
            .short_description = "stub",
        },
        .result = result,
        .call_count = count_ptr,
    };
}

const plan_pure: dc.DispatchPlanView = .{
    .logical_program_id = "lp",
    .target_phase = .decode,
    .required_effects = .{
        .pure = true,
        .reads_external_state = false,
        .writes_external_state = false,
        .async_launch = false,
        .host_callback = false,
        .collective_barrier = false,
        .may_rollback = false,
        .nondeterministic = false,
    },
};

test "fallback chain: first .live wins, subsequent consumers skipped" {
    var n1: usize = 0;
    var n2: usize = 0;
    var n3: usize = 0;
    var c1 = makeStub("live", .{ .live = .{ .tokens_emitted = 42 } }, &n1);
    var c2 = makeStub("sim", .{ .simulated = .{ .estimated_latency_ns = 1000 } }, &n2);
    var c3 = makeStub("meta", .{ .metadata_only = .{ .reason = "n/a" } }, &n3);

    const consumers = [_]dc.DispatchConsumer{ c1.consumer(), c2.consumer(), c3.consumer() };
    const result = dispatchFallbackChain(&plan_pure, &consumers);

    try std.testing.expect(result.isLive());
    try std.testing.expectEqual(@as(u64, 42), result.live.tokens_emitted);
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual(@as(usize, 0), n2); // skipped
    try std.testing.expectEqual(@as(usize, 0), n3); // skipped
}

test "fallback chain: .metadata_only skips to next consumer" {
    var n1: usize = 0;
    var n2: usize = 0;
    var n3: usize = 0;
    var c1 = makeStub("dormant", .{ .metadata_only = .{ .reason = "dormant" } }, &n1);
    var c2 = makeStub("live", .{ .live = .{ .tokens_emitted = 7 } }, &n2);
    var c3 = makeStub("sim", .{ .simulated = .{ .estimated_latency_ns = 2000 } }, &n3);

    const consumers = [_]dc.DispatchConsumer{ c1.consumer(), c2.consumer(), c3.consumer() };
    const result = dispatchFallbackChain(&plan_pure, &consumers);

    try std.testing.expect(result.isLive());
    try std.testing.expectEqual(@as(u64, 7), result.live.tokens_emitted);
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual(@as(usize, 1), n2);
    try std.testing.expectEqual(@as(usize, 0), n3); // short-circuited after live
}

test "fallback chain: all .metadata_only returns last reason" {
    var n1: usize = 0;
    var n2: usize = 0;
    var c1 = makeStub("a", .{ .metadata_only = .{ .reason = "a-down" } }, &n1);
    var c2 = makeStub("b", .{ .metadata_only = .{ .reason = "b-down" } }, &n2);

    const consumers = [_]dc.DispatchConsumer{ c1.consumer(), c2.consumer() };
    const result = dispatchFallbackChain(&plan_pure, &consumers);

    try std.testing.expect(result.isMetadataOnly());
    // Last swap wins per fallback semantics.
    try std.testing.expectEqualStrings("b-down", result.metadata_only.reason);
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual(@as(usize, 1), n2);
}

test "fallback chain: skips consumers that do not cover required effects" {
    // Require collective_barrier; pure-only consumer should be skipped.
    var n1: usize = 0;
    var n2: usize = 0;
    var pure_stub = makeStub("pure", .{ .live = .{ .tokens_emitted = 1 } }, &n1);
    var full_stub = makeStub("full", .{ .live = .{ .tokens_emitted = 99 } }, &n2);
    // Upgrade full_stub's effects to cover barrier.
    full_stub.caps.effects.collective_barrier = true;

    const consumers = [_]dc.DispatchConsumer{ pure_stub.consumer(), full_stub.consumer() };

    const plan_barrier: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = .{
            .pure = true,
            .reads_external_state = false,
            .writes_external_state = false,
            .async_launch = false,
            .host_callback = false,
            .collective_barrier = true,
            .may_rollback = false,
            .nondeterministic = false,
        },
    };
    const result = dispatchFallbackChain(&plan_barrier, &consumers);

    try std.testing.expect(result.isLive());
    try std.testing.expectEqual(@as(u64, 99), result.live.tokens_emitted);
    try std.testing.expectEqual(@as(usize, 0), n1); // skipped: no barrier coverage
    try std.testing.expectEqual(@as(usize, 1), n2);
}

test "dispatchOne: single-consumer convenience wrapper matches chain" {
    var n: usize = 0;
    var c = makeStub("solo", .{ .live = .{ .tokens_emitted = 11 } }, &n);
    const out = dispatchOne(&plan_pure, c.consumer());
    try std.testing.expect(out.isLive());
    try std.testing.expectEqual(@as(u64, 11), out.live.tokens_emitted);
    try std.testing.expectEqual(@as(usize, 1), n);
}

test "fallback chain: .simulated also stops the chain (advisory result)" {
    // If the first consumer returns .simulated (cost-model answer),
    // we STOP — we don't keep trying backends after we have any
    // concrete estimate. Only .metadata_only drives further fallback.
    var n1: usize = 0;
    var n2: usize = 0;
    var sim = makeStub("sim", .{ .simulated = .{ .estimated_latency_ns = 500 } }, &n1);
    var live = makeStub("live", .{ .live = .{ .tokens_emitted = 77 } }, &n2);

    const consumers = [_]dc.DispatchConsumer{ sim.consumer(), live.consumer() };
    const result = dispatchFallbackChain(&plan_pure, &consumers);

    try std.testing.expect(result.isSimulated());
    try std.testing.expectEqual(@as(u64, 500), result.simulated.estimated_latency_ns);
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual(@as(usize, 0), n2); // stopped at simulated
}
