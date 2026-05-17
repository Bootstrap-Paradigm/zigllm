// runtime_bundle.zig — Single-module barrel for Policy-plane CLIs
// (zigllm doctor, zigllm support). Mirrors the calibrate_bundle /
// obligation_bundle pattern so tools in src/tools/ can import runtime
// siblings across module boundaries.

const std = @import("std");

pub const obligation = @import("runtime/obligation.zig");
pub const obligation_seeder = @import("runtime/obligation_seeder.zig");
pub const obligation_semilattice = @import("runtime/obligation_semilattice.zig");
pub const dispatch_consumer = @import("runtime/dispatch_consumer.zig");
pub const consumers = @import("runtime/consumers.zig");
pub const support_matrix = @import("runtime/support_matrix.zig");
pub const boot_diagnostics = @import("runtime/boot_diagnostics.zig");
pub const truth_lattice = @import("runtime/truth_lattice.zig");
pub const execution_result_monad = @import("runtime/execution_result_monad.zig");
pub const consumer_chain = @import("runtime/consumer_chain.zig");
pub const closure_ladder = @import("runtime/closure_ladder.zig");
pub const adjunction = @import("runtime/adjunction.zig");

// ---------------------------------------------------------------------------
// Helpers shared by doctor + support CLIs. Lives here so the stub
// lookup / exec fns are defined ONCE (previously doctor + support each
// had their own copy — koa坏味道 C fix, 2026-04-18).
// ---------------------------------------------------------------------------

fn noopSimLookup(p: *const dispatch_consumer.DispatchPlanView) u64 {
    _ = p;
    return 0;
}

fn noopLlamaExec(p: *const dispatch_consumer.DispatchPlanView) dispatch_consumer.ConsumerError!dispatch_consumer.ExecutionResult {
    _ = p;
    return .{ .live = .{ .tokens_emitted = 0 } };
}

/// DefaultConsumers bundles all four stock consumers as pointer-stable
/// values the caller can reference into a ConsumerRegistry. The bundle
/// owns the storage; consumers() returns pointers into it that live as
/// long as the DefaultConsumers struct lives.
pub const DefaultConsumers = struct {
    simulation: consumers.SimulationConsumer,
    llamacpp: consumers.LlamaCppConsumer,
    mlx: consumers.MlxConsumer,
    iree: consumers.IreeConsumer,

    pub fn init() DefaultConsumers {
        return .{
            .simulation = consumers.SimulationConsumer.init(noopSimLookup),
            .llamacpp = consumers.LlamaCppConsumer.initWithTruth(
                noopLlamaExec,
                .declared_with_obligations,
                "Validation-only llama.cpp bundle; real execute hook not wired",
            ),
            .mlx = consumers.MlxConsumer.init(null),
            .iree = consumers.IreeConsumer.init(),
        };
    }

    /// Fill a ConsumerRegistry with the four default consumers, in the
    /// order doctor / support expect: llamacpp (live), mlx (skeleton),
    /// simulation (fallback cost-model), iree (metadata-only).
    pub fn registerAll(
        self: *DefaultConsumers,
        registry: *dispatch_consumer.ConsumerRegistry,
    ) !void {
        try registry.register(self.llamacpp.consumer());
        try registry.register(self.mlx.consumer());
        try registry.register(self.simulation.consumer());
        try registry.register(self.iree.consumer());
    }
};

/// Build the obligation ledger the way `zigllm doctor` / `zigllm support`
/// expect: seedAll then applyKnownDischarges. Caller owns the returned
/// ObligationSet and is responsible for deinit().
pub fn loadDefaultObligations(allocator: std.mem.Allocator) !obligation.ObligationSet {
    var set = obligation.ObligationSet.init(allocator);
    errdefer set.deinit();
    try obligation_seeder.seedAll(&set);
    try obligation_seeder.applyKnownDischarges(&set);
    return set;
}

test "DefaultConsumers: registerAll yields 4 consumers, llamacpp first" {
    const allocator = std.testing.allocator;
    var defaults = DefaultConsumers.init();
    var registry = dispatch_consumer.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    try defaults.registerAll(&registry);
    try std.testing.expectEqual(@as(usize, 4), registry.count());

    const plan: dispatch_consumer.DispatchPlanView = .{
        .logical_program_id = "x",
        .target_phase = .decode,
        .required_effects = dispatch_consumer.EffectClassSet.pureOnly(),
    };
    const picked = registry.pickFor(&plan);
    try std.testing.expect(picked != null);
    try std.testing.expectEqualStrings("llamacpp", picked.?.capabilities().name);
    try std.testing.expectEqual(dispatch_consumer.TruthClass.declared_with_obligations, picked.?.capabilities().truth_class);
}

test "loadDefaultObligations: applies known discharges" {
    const allocator = std.testing.allocator;
    var set = try loadDefaultObligations(allocator);
    defer set.deinit();
    // At least the M1-M4 post-M0 discharges should show up as
    // non-outstanding for obligations we've cleared.
    try std.testing.expect(set.outstandingCount() < 60); // we've discharged ≥15
}
