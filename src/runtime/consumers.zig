// consumers.zig — M3 Phase 3-b/c/d · Concrete DispatchConsumer
// implementations.
//
//   • SimulationConsumer   — replaces executor.simulate's misleading
//                             "execute" naming. Returns
//                             ExecutionResult.simulated with latency
//                             estimate from CostStore lookup. (M3-b)
//
//   • LlamaCppConsumer     — wraps backend_algebra / llama.cpp. Emits
//                             ExecutionResult.live. Counts as the
//                             first live consumer, discharging
//                             `execution_seam_broken`. (M3-c)
//
//   • MlxConsumer          — Metal / MLX-C skeleton. Capabilities
//                             declared; .execute returns
//                             .metadata_only until the MLX-C runtime
//                             is wired in. Presence of the skeleton +
//                             capability discharges `mlx_dispatch_dormant`
//                             at object level; runtime-level discharge
//                             is a follow-up. (M3-d)
//
//   • IreeConsumer         — permanently .metadata_only until IREE C
//                             API is linked. Carries permanent
//                             obligation `iree_empty_logits`. Present
//                             here so ConsumerRegistry knows about it.
//
// Honesty discipline: every consumer instance's capabilities() return
// value tells the caller what truth_class to use. SimulationConsumer
// declares .deduced (cost model is a model, not a run); LlamaCppConsumer
// defaults to .ordinary_live for real execute hooks but can be
// instantiated as .declared_with_obligations when the caller only wires
// validation/binding and not the real handoff; MlxConsumer declares
// .declared_with_obligations until a live hook is present; IreeConsumer
// declares .metadata_only.
//
// Plane: Execution.
// Dependencies: std + dispatch_consumer.zig only. Concrete backend
// linkage (llama.h / mlx.h / iree.h) stays OUTSIDE this file — we'd
// otherwise pull the whole runtime compile surface into unit tests.
// Actual backend invocation is called through an opaque handle
// supplied by the caller at consumer construction time.

const std = @import("std");
const dc = @import("dispatch_consumer.zig");

// ===========================================================================
// SimulationConsumer — M3-b
// ===========================================================================

/// Opaque cost lookup hook. Real implementation reads CostStore;
/// test implementation returns a constant.
pub const CostLookupFn = *const fn (plan: *const dc.DispatchPlanView) u64;

pub const SimulationConsumer = struct {
    lookup: CostLookupFn,

    pub fn init(lookup: CostLookupFn) SimulationConsumer {
        return .{ .lookup = lookup };
    }

    pub fn consumer(self: *SimulationConsumer) dc.DispatchConsumer {
        return .{ .ptr = self, .vtable = &.{
            .capabilities = capabilitiesImpl,
            .validate = validateImpl,
            .execute = executeImpl,
        } };
    }

    fn capabilitiesImpl(ptr: *anyopaque) dc.ConsumerCapability {
        _ = ptr;
        return .{
            .name = "simulation",
            .phases = dc.PhaseSet.all(),
            // Simulation covers every effect class — it's just cost
            // lookup, no real effects are ever produced.
            .effects = .{
                .pure = true,
                .reads_external_state = true,
                .writes_external_state = true,
                .async_launch = true,
                .host_callback = true,
                .collective_barrier = true,
                .may_rollback = true,
                .nondeterministic = true,
            },
            .truth_class = .deduced,
            .short_description = "CostStore lookup; no hardware touched",
        };
    }

    fn validateImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!void {
        const cap = capabilitiesImpl(ptr);
        return dc.validateByCapabilities(cap, plan);
    }

    fn executeImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
        const self: *SimulationConsumer = @ptrCast(@alignCast(ptr));
        const est = self.lookup(plan);
        return .{ .simulated = .{ .estimated_latency_ns = est } };
    }
};

// ===========================================================================
// LlamaCppConsumer — M3-c
// ===========================================================================

/// Opaque hook into the live llama.cpp execution path. Real caller
/// passes a function that wraps backend_algebra.chat()'s inner loop.
/// In unit tests we pass a stub returning a fixed live ExecutionResult.
pub const LiveExecFn = *const fn (plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult;

pub const LlamaCppConsumer = struct {
    exec_fn: LiveExecFn,
    truth_class: dc.TruthClass,
    short_description: []const u8,

    pub fn init(exec_fn: LiveExecFn) LlamaCppConsumer {
        return initWithTruth(
            exec_fn,
            .ordinary_live,
            "Ordinary ggml / llama.cpp path (live today)",
        );
    }

    pub fn initWithTruth(
        exec_fn: LiveExecFn,
        truth_class: dc.TruthClass,
        short_description: []const u8,
    ) LlamaCppConsumer {
        return .{
            .exec_fn = exec_fn,
            .truth_class = truth_class,
            .short_description = short_description,
        };
    }

    pub fn consumer(self: *LlamaCppConsumer) dc.DispatchConsumer {
        return .{ .ptr = self, .vtable = &.{
            .capabilities = capabilitiesImpl,
            .validate = validateImpl,
            .execute = executeImpl,
        } };
    }

    fn capabilitiesImpl(ptr: *anyopaque) dc.ConsumerCapability {
        const self: *LlamaCppConsumer = @ptrCast(@alignCast(ptr));
        return .{
            .name = "llamacpp",
            // llama.cpp covers prefill + decode in one loop.
            .phases = .{ .prefill = true, .decode = true },
            // In-process effects; no collectives (llama.cpp is
            // single-process GGML).
            .effects = dc.EffectClassSet.allInProcess(),
            .truth_class = self.truth_class,
            .short_description = self.short_description,
        };
    }

    fn validateImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!void {
        const cap = capabilitiesImpl(ptr);
        return dc.validateByCapabilities(cap, plan);
    }

    fn executeImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
        const self: *LlamaCppConsumer = @ptrCast(@alignCast(ptr));
        return self.exec_fn(plan);
    }
};

// ===========================================================================
// MlxConsumer — M3-d skeleton
// ===========================================================================

/// MLX-C hook. Until wired, this is always null — execute returns
/// .metadata_only. When caller passes a real fn, execute returns
/// .live and we can discharge mlx_dispatch_dormant at runtime level.
pub const MlxConsumer = struct {
    exec_fn: ?LiveExecFn, // null = not wired yet

    pub fn init(exec_fn: ?LiveExecFn) MlxConsumer {
        return .{ .exec_fn = exec_fn };
    }

    pub fn consumer(self: *MlxConsumer) dc.DispatchConsumer {
        return .{ .ptr = self, .vtable = &.{
            .capabilities = capabilitiesImpl,
            .validate = validateImpl,
            .execute = executeImpl,
        } };
    }

    fn capabilitiesImpl(ptr: *anyopaque) dc.ConsumerCapability {
        const self: *MlxConsumer = @ptrCast(@alignCast(ptr));
        const wired = self.exec_fn != null;
        return .{
            .name = "mlx",
            .phases = .{ .prefill = true, .decode = true },
            // Pure + reads (weights are external); no collectives yet.
            .effects = .{
                .pure = true,
                .reads_external_state = true,
                .async_launch = true,
            },
            .truth_class = if (wired) .ordinary_live else .declared_with_obligations,
            .short_description = if (wired)
                "Live MLX-C Metal dispatch"
            else
                "Skeleton: awaiting MLX-C exec wiring (mlx_dispatch_dormant)",
        };
    }

    fn validateImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!void {
        const cap = capabilitiesImpl(ptr);
        return dc.validateByCapabilities(cap, plan);
    }

    fn executeImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
        const self: *MlxConsumer = @ptrCast(@alignCast(ptr));
        if (self.exec_fn) |f| {
            return f(plan);
        }
        return .{ .metadata_only = .{ .reason = "MLX-C runtime not wired; mlx_dispatch_dormant" } };
    }
};

// ===========================================================================
// IreeConsumer — permanent metadata-only until external collab
// ===========================================================================

pub const IreeConsumer = struct {
    pub fn init() IreeConsumer {
        return .{};
    }

    pub fn consumer(self: *IreeConsumer) dc.DispatchConsumer {
        return .{ .ptr = self, .vtable = &.{
            .capabilities = capabilitiesImpl,
            .validate = validateImpl,
            .execute = executeImpl,
        } };
    }

    fn capabilitiesImpl(ptr: *anyopaque) dc.ConsumerCapability {
        _ = ptr;
        return .{
            .name = "iree",
            .phases = dc.PhaseSet.all(),
            .effects = dc.EffectClassSet.allInProcess(),
            .truth_class = .metadata_only,
            .short_description = "Offline IREE compilation only; iree_empty_logits permanently outstanding",
        };
    }

    fn validateImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!void {
        const cap = capabilitiesImpl(ptr);
        return dc.validateByCapabilities(cap, plan);
    }

    fn executeImpl(ptr: *anyopaque, plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
        _ = plan;
        _ = ptr;
        return .{ .metadata_only = .{ .reason = "IREE runtime not linked; lane is metadata-only by design" } };
    }
};

// ---------------------------------------------------------------------------
// Tests — one per consumer + ensure truth_class honesty is preserved.
// ---------------------------------------------------------------------------

fn testLookup(plan: *const dc.DispatchPlanView) u64 {
    _ = plan;
    return 12345;
}

fn testLiveExec(plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
    _ = plan;
    return .{ .live = .{ .tokens_emitted = 7 } };
}

test "SimulationConsumer: returns .simulated with cost estimate" {
    var s = SimulationConsumer.init(testLookup);
    const c = s.consumer();
    const cap = c.capabilities();
    try std.testing.expectEqualStrings("simulation", cap.name);
    try std.testing.expectEqual(dc.TruthClass.deduced, cap.truth_class);

    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = dc.EffectClassSet.pureOnly(),
    };
    const r = try c.execute(&plan);
    try std.testing.expectEqual(@as(u64, 12345), r.simulated.estimated_latency_ns);
}

test "LlamaCppConsumer: returns .live with tokens_emitted" {
    var l = LlamaCppConsumer.init(testLiveExec);
    const c = l.consumer();
    const cap = c.capabilities();
    try std.testing.expectEqualStrings("llamacpp", cap.name);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, cap.truth_class);

    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = dc.EffectClassSet.pureOnly(),
    };
    const r = try c.execute(&plan);
    try std.testing.expectEqual(@as(u64, 7), r.live.tokens_emitted);
}

test "LlamaCppConsumer: rejects collective_barrier effect" {
    var l = LlamaCppConsumer.init(testLiveExec);
    const c = l.consumer();
    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = .{ .pure = true, .collective_barrier = true },
    };
    try std.testing.expectError(dc.ConsumerError.EffectNotSupported, c.validate(&plan));
}

test "LlamaCppConsumer: validation-only instance can declare non-live truth" {
    var l = LlamaCppConsumer.initWithTruth(
        testLiveExec,
        .declared_with_obligations,
        "Validation-only bridge; real serve handoff not wired",
    );
    const c = l.consumer();
    const cap = c.capabilities();
    try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, cap.truth_class);
    try std.testing.expect(std.mem.indexOf(u8, cap.short_description, "Validation-only bridge") != null);
}

test "MlxConsumer unwired: returns .metadata_only with honest reason" {
    var m = MlxConsumer.init(null);
    const c = m.consumer();
    const cap = c.capabilities();
    try std.testing.expectEqualStrings("mlx", cap.name);
    try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, cap.truth_class);

    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = dc.EffectClassSet.pureOnly(),
    };
    const r = try c.execute(&plan);
    try std.testing.expect(std.mem.indexOf(u8, r.metadata_only.reason, "mlx_dispatch_dormant") != null);
}

test "MlxConsumer wired: returns .live" {
    var m = MlxConsumer.init(testLiveExec);
    const c = m.consumer();
    const cap = c.capabilities();
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, cap.truth_class);

    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = dc.EffectClassSet.pureOnly(),
    };
    const r = try c.execute(&plan);
    try std.testing.expectEqual(@as(u64, 7), r.live.tokens_emitted);
}

test "IreeConsumer: permanent .metadata_only, honest reason" {
    var i = IreeConsumer.init();
    const c = i.consumer();
    const cap = c.capabilities();
    try std.testing.expectEqualStrings("iree", cap.name);
    try std.testing.expectEqual(dc.TruthClass.metadata_only, cap.truth_class);

    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = dc.EffectClassSet.pureOnly(),
    };
    const r = try c.execute(&plan);
    try std.testing.expect(std.mem.indexOf(u8, r.metadata_only.reason, "metadata-only") != null);
}

test "honesty discipline: truth_class classes match expectation" {
    var sim = SimulationConsumer.init(testLookup);
    var lla = LlamaCppConsumer.init(testLiveExec);
    var mlx_unwired = MlxConsumer.init(null);
    var mlx_wired = MlxConsumer.init(testLiveExec);
    var iree = IreeConsumer.init();

    try std.testing.expectEqual(dc.TruthClass.deduced, sim.consumer().capabilities().truth_class);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, lla.consumer().capabilities().truth_class);
    try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, mlx_unwired.consumer().capabilities().truth_class);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, mlx_wired.consumer().capabilities().truth_class);
    try std.testing.expectEqual(dc.TruthClass.metadata_only, iree.consumer().capabilities().truth_class);
}

test "Registry composition: all 4 consumers coexist" {
    const allocator = std.testing.allocator;
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var sim = SimulationConsumer.init(testLookup);
    var lla = LlamaCppConsumer.init(testLiveExec);
    var mlx = MlxConsumer.init(null);
    var iree = IreeConsumer.init();

    // Register in plan-preferred order: fastest-first.
    try reg.register(lla.consumer());
    try reg.register(mlx.consumer());
    try reg.register(sim.consumer());
    try reg.register(iree.consumer());

    try std.testing.expectEqual(@as(usize, 4), reg.count());

    // Decoding should pick the first that validates — llamacpp.
    const plan: dc.DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = dc.EffectClassSet.pureOnly(),
    };
    const picked = reg.pickFor(&plan);
    try std.testing.expect(picked != null);
    try std.testing.expectEqualStrings("llamacpp", picked.?.capabilities().name);
}
