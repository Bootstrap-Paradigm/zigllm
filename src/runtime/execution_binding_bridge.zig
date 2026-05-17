const std = @import("std");
const binding_mod = @import("execution_binding.zig");
const dc = @import("dispatch_consumer.zig");
const decision_mod = @import("../kernel_decision_plan.zig");
const request_mod = @import("../request_witness.zig");

pub const BindError = error{
    NoSelectedCandidate,
    ConsumerUnavailable,
} || dc.ConsumerError;

pub const LiveShellExecution = struct {
    tokens_emitted: u64,
    session_id: u64,
    first_token_id: i32,
    residency: dc.LiveResidencyWitness,
};

pub const LaunchStage = enum {
    unknown,
    create_session,
    create_prefix_session,
    prefill,
    prime_pending,
    residency,

    pub fn failureDetail(self: LaunchStage) []const u8 {
        return switch (self) {
            .unknown => "stage=unknown reason=launch_failed",
            .create_session => "stage=create_session reason=session_create_failed",
            .create_prefix_session => "stage=create_prefix_session reason=session_create_failed",
            .prefill => "stage=prefill reason=decode_failed",
            .prime_pending => "stage=prime_pending reason=prime_failed",
            .residency => "stage=residency reason=residency_failed",
        };
    }

    pub fn clientMessage(self: LaunchStage) []const u8 {
        return switch (self) {
            .unknown => "Launch failed",
            .create_prefix_session => "Create prefix session failed",
            .create_session => "Create session failed",
            .prefill => "Prefill failed",
            .prime_pending => "Prime pending token failed",
            .residency => "Residency failed",
        };
    }
};

pub const LiveShellFailure = union(enum) {
    simulated_result,
    metadata_only_result,
    missing_session_id,
    missing_first_token_id,
    missing_residency,
    not_executable,
    internal_launch: LaunchStage,

    pub fn failureDetail(self: LiveShellFailure) []const u8 {
        return switch (self) {
            .simulated_result => "stage=execute reason=simulated_result",
            .metadata_only_result => "stage=execute reason=metadata_only_result",
            .missing_session_id => "stage=create_session reason=missing_execution_witness",
            .missing_first_token_id => "stage=prime_pending reason=missing_execution_witness",
            .missing_residency => "stage=residency reason=missing_execution_witness",
            .not_executable => "stage=execute reason=consumer_not_executable",
            .internal_launch => |stage| stage.failureDetail(),
        };
    }

    pub fn clientMessage(self: LiveShellFailure) []const u8 {
        return switch (self) {
            .simulated_result, .metadata_only_result => "Launch result not live",
            .missing_session_id => "Session missing",
            .missing_first_token_id => "First token missing",
            .missing_residency => "Residency failed",
            .not_executable => "Launch context missing",
            .internal_launch => |stage| stage.clientMessage(),
        };
    }
};

pub const LiveRequestFailure = union(enum) {
    admission_all_slots_occupied,
    admission_page_budget_over_capacity,
    admission_page_budget_slot_taken,
    admission_page_budget_slot_out_of_range,
    admission_page_budget_internal_error,
    missing_bound_execution,
    live_shell: LiveShellFailure,

    pub fn failureDetail(self: LiveRequestFailure) []const u8 {
        return switch (self) {
            .admission_all_slots_occupied => "stage=admission reason=all_slots_occupied",
            .admission_page_budget_over_capacity => "stage=admission reason=page_pool_capacity",
            .admission_page_budget_slot_taken => "stage=admission reason=page_budget_slot_taken",
            .admission_page_budget_slot_out_of_range => "stage=admission reason=page_budget_slot_out_of_range",
            .admission_page_budget_internal_error => "stage=admission reason=page_budget_internal_error",
            .missing_bound_execution => "stage=bind reason=missing_bound_execution",
            .live_shell => |failure| failure.failureDetail(),
        };
    }

    pub fn clientMessage(self: LiveRequestFailure) []const u8 {
        return switch (self) {
            .admission_all_slots_occupied => "admission denied: all slots occupied\n",
            .admission_page_budget_over_capacity => "admission denied: page pool at capacity\n",
            .admission_page_budget_slot_taken => "admission denied: request slot already in use\n",
            .admission_page_budget_slot_out_of_range => "admission denied: request slot out of range\n",
            .admission_page_budget_internal_error => "admission denied: internal page-budget error\n",
            .missing_bound_execution => "Selected launch binding missing",
            .live_shell => |failure| failure.clientMessage(),
        };
    }

    pub fn statusCode(self: LiveRequestFailure) u16 {
        return switch (self) {
            .admission_all_slots_occupied,
            .admission_page_budget_over_capacity,
            .admission_page_budget_slot_taken,
            .admission_page_budget_slot_out_of_range,
            .admission_page_budget_internal_error,
            => 503,
            .missing_bound_execution, .live_shell => 500,
        };
    }

    pub fn retryAfterSeconds(self: LiveRequestFailure) ?u32 {
        return switch (self) {
            .admission_all_slots_occupied,
            .admission_page_budget_over_capacity,
            .admission_page_budget_slot_taken,
            .admission_page_budget_slot_out_of_range,
            .admission_page_budget_internal_error,
            => 1,
            .missing_bound_execution, .live_shell => null,
        };
    }
};

pub const BindFailure = enum {
    no_selected_candidate,
    consumer_unavailable,
    capability_miss,
    effect_not_supported,
    not_executable,
    internal_bind,

    pub fn rejectReason(self: BindFailure) decision_mod.RejectReason {
        return .{
            .code = .operational_fallback,
            .detail = switch (self) {
                .no_selected_candidate => "serve request spine selected no consumer-bindable candidate",
                .consumer_unavailable => "selected consumer is not registered in the live serve runtime",
                .capability_miss => "selected consumer does not cover the requested execution phase",
                .effect_not_supported => "selected consumer does not cover the request effect class",
                .not_executable => "selected consumer exists but is not executable in this serve runtime",
                .internal_bind => "selected consumer binding failed inside the serve runtime",
            },
        };
    }
};

pub const LiveShellError = error{
    SimulatedResult,
    MetadataOnlyResult,
    MissingSessionId,
    MissingFirstTokenId,
    MissingResidency,
};

pub const ExecuteLiveShellError = dc.ConsumerError || LiveShellError;

pub const BoundExecution = struct {
    binding: binding_mod.ExecutionBinding,
    consumer: dc.DispatchConsumer,
    plan_view: dc.DispatchPlanView,
    truth_class: dc.TruthClass,

    pub fn execute(self: BoundExecution) dc.ConsumerError!dc.ExecutionResult {
        return self.consumer.execute(&self.plan_view);
    }

    pub fn executeLiveShell(self: BoundExecution) ExecuteLiveShellError!LiveShellExecution {
        return requireLiveShellExecution(try self.execute());
    }
};

pub fn requireLiveShellExecution(result: dc.ExecutionResult) LiveShellError!LiveShellExecution {
    const live = switch (result) {
        .live => |live| live,
        .simulated => return error.SimulatedResult,
        .metadata_only => return error.MetadataOnlyResult,
    };
    return .{
        .tokens_emitted = live.tokens_emitted,
        .session_id = live.session_id orelse return error.MissingSessionId,
        .first_token_id = live.first_token_id orelse return error.MissingFirstTokenId,
        .residency = live.residency orelse return error.MissingResidency,
    };
}

pub fn classifyExecuteLiveShellFailure(
    err: ExecuteLiveShellError,
    launch_stage: LaunchStage,
) LiveShellFailure {
    return switch (err) {
        error.SimulatedResult => .simulated_result,
        error.MetadataOnlyResult => .metadata_only_result,
        error.MissingSessionId => .missing_session_id,
        error.MissingFirstTokenId => .missing_first_token_id,
        error.MissingResidency => .missing_residency,
        error.NotExecutable => .not_executable,
        error.InternalError => .{ .internal_launch = launch_stage },
        error.CapabilityMiss => .{ .internal_launch = launch_stage },
        error.EffectNotSupported => .{ .internal_launch = launch_stage },
    };
}

pub fn classifyBindFailure(err: BindError) BindFailure {
    return switch (err) {
        error.NoSelectedCandidate => .no_selected_candidate,
        error.ConsumerUnavailable => .consumer_unavailable,
        error.CapabilityMiss => .capability_miss,
        error.EffectNotSupported => .effect_not_supported,
        error.NotExecutable => .not_executable,
        error.InternalError => .internal_bind,
    };
}

pub fn rejectSelectedBinding(plan: *decision_mod.KernelDecisionPlan, err: BindError) void {
    plan.rejectSelectedCandidate(classifyBindFailure(err).rejectReason());
}

pub fn bindSelectedExecution(
    registry: *const dc.ConsumerRegistry,
    plan: *decision_mod.KernelDecisionPlan,
    full_plan: ?*const anyopaque,
) BindError!BoundExecution {
    const selected = plan.selectedCandidate() orelse return error.NoSelectedCandidate;
    const consumer = registry.find(selected.binding.consumer) orelse return error.ConsumerUnavailable;
    const view = toDispatchPlanView(plan, full_plan);
    try consumer.validate(&view);
    const truth_class = consumer.capabilities().truth_class;
    plan.recordSelectedTruthClass(truth_class);
    return .{
        .binding = selected.binding,
        .consumer = consumer,
        .plan_view = view,
        .truth_class = truth_class,
    };
}

pub fn toDispatchPlanView(
    plan: *const decision_mod.KernelDecisionPlan,
    full_plan: ?*const anyopaque,
) dc.DispatchPlanView {
    return .{
        .logical_program_id = plan.request.logical_program_id,
        .target_phase = mapPhase(plan.request.phase),
        .required_effects = mapEffects(plan.request.effects),
        .full_plan = full_plan,
    };
}

fn mapPhase(phase: request_mod.RequestPhase) dc.Phase {
    return switch (phase) {
        .prefill => .prefill,
        .decode => .decode,
        .verify => .verify,
    };
}

fn mapEffects(effects: request_mod.EffectRequirements) dc.EffectClassSet {
    var out: dc.EffectClassSet = .{};
    setRequiredEffect(&out, effects.strongest_effect);
    if (effects.needs_external_state) {
        out.reads_external_state = true;
        out.writes_external_state = true;
    }
    if (effects.needs_collective) out.collective_barrier = true;
    if (effects.needs_host_callback) out.host_callback = true;
    if (effects.may_rollback) out.may_rollback = true;
    if (effects.nondeterministic) out.nondeterministic = true;
    return out;
}

fn setRequiredEffect(out: *dc.EffectClassSet, effect: @import("../ir/ops.zig").EffectKind) void {
    switch (effect) {
        .pure => out.pure = true,
        .reads_external_state => out.reads_external_state = true,
        .writes_external_state => out.writes_external_state = true,
        .async_launch => out.async_launch = true,
        .host_callback => out.host_callback = true,
        .collective_barrier => out.collective_barrier = true,
        .may_rollback => out.may_rollback = true,
        .nondeterministic => out.nondeterministic = true,
    }
}

test "execution_binding_bridge binds a selected plan to the explicit llama.cpp consumer and executes live" {
    const graph_mod = @import("../ir/graph.zig");
    const tensor = @import("../ir/tensor.zig");
    const coststore = @import("coststore.zig");
    const consumers = @import("consumers.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    try g.setLogicalProgramId("bridge_live");

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");
    const node_id = try g.addNode(.flash_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});

    const request = try @import("../request_witness.zig").RequestWitness.fromNode(&g, node_id, .decode);
    var plan = decision_mod.KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const family = @import("../ir/family_witness.zig").FamilyWitness.fromNode(&g, node_id);
    const numerics = try @import("numerics_witness.zig").NumericsWitness.fromNode(&g, node_id);
    const binding = binding_mod.ExecutionBinding{
        .kernel_name = "flash_attention_fused",
        .backend = "metal-m1max",
        .consumer = "llamacpp",
    };
    _ = try plan.considerCandidate("flash_attention_fused", binding, family, numerics, .{
        .kernel_name = "flash_attention_fused",
        .backend = "metal-m1max",
        .shape = coststore.ShapeKey{ .batch = 1, .seq = 64 },
        .time_us = 1.2,
        .source_class = .measured,
        .store_source = .measured,
        .specificity = .exact_shape,
        .confidence = 1.0,
    });
    _ = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;

    var live_consumer = consumers.LlamaCppConsumer.init(testLiveExec);
    var registry = dc.ConsumerRegistry.init(a);
    defer registry.deinit();
    try registry.register(live_consumer.consumer());

    const bound = try bindSelectedExecution(&registry, &plan, null);
    try std.testing.expectEqualStrings("llamacpp", bound.consumer.capabilities().name);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, bound.truth_class);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, plan.selectedTruthClass().?);

    const result = try bound.execute();
    try std.testing.expect(result.isLive());
    try std.testing.expectEqual(@as(u64, 11), result.live.tokens_emitted);
}

test "execution_binding_bridge executeLiveShell upgrades live witness into shared shell execution" {
    const consumers = @import("consumers.zig");
    const allocator = std.testing.allocator;

    var live_consumer = consumers.LlamaCppConsumer.init(testLiveShellExec);
    var registry = dc.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    try registry.register(live_consumer.consumer());

    var plan = try testSelectedPlan(allocator, "bridge_live_shell", .flash_attention, "flash_attention_fused", "llamacpp");
    defer plan.deinit();

    const bound = try bindSelectedExecution(&registry, &plan, null);
    const live = try bound.executeLiveShell();
    try std.testing.expectEqual(@as(u64, 17), live.tokens_emitted);
    try std.testing.expectEqual(@as(u64, 9), live.session_id);
    try std.testing.expectEqual(@as(i32, 123), live.first_token_id);
    try std.testing.expectEqual(@as(i32, 3), live.residency.backend_residency_id);
    try std.testing.expectEqual(@as(u32, 64), live.residency.n_past);
    try std.testing.expect(live.residency.resident);
}

test "execution_binding_bridge surfaces missing consumers instead of silently repicking" {
    const graph_mod = @import("../ir/graph.zig");
    const tensor = @import("../ir/tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    try g.setLogicalProgramId("bridge_missing");

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const request = try @import("../request_witness.zig").RequestWitness.fromNode(&g, node_id, .decode);
    var plan = decision_mod.KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const family = @import("../ir/family_witness.zig").FamilyWitness.fromNode(&g, node_id);
    const numerics = try @import("numerics_witness.zig").NumericsWitness.fromNode(&g, node_id);
    const binding = binding_mod.ExecutionBinding{
        .kernel_name = "silu",
        .backend = "metal-m1max",
        .consumer = "missing-consumer",
    };
    _ = try plan.considerCandidate("silu", binding, family, numerics, null);
    _ = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;

    var registry = dc.ConsumerRegistry.init(a);
    defer registry.deinit();
    try std.testing.expectError(error.ConsumerUnavailable, bindSelectedExecution(&registry, &plan, null));
}

test "execution_binding_bridge preserves metadata-only truth when the selected consumer is IREE" {
    const graph_mod = @import("../ir/graph.zig");
    const tensor = @import("../ir/tensor.zig");
    const consumers = @import("consumers.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    try g.setLogicalProgramId("bridge_metadata");

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const request = try @import("../request_witness.zig").RequestWitness.fromNode(&g, node_id, .prefill);
    var plan = decision_mod.KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const family = @import("../ir/family_witness.zig").FamilyWitness.fromNode(&g, node_id);
    const numerics = try @import("numerics_witness.zig").NumericsWitness.fromNode(&g, node_id);
    const binding = binding_mod.ExecutionBinding{
        .kernel_name = "silu",
        .backend = "iree-metal",
        .consumer = "iree",
    };
    _ = try plan.considerCandidate("silu", binding, family, numerics, null);
    _ = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;

    var iree_consumer = consumers.IreeConsumer.init();
    var registry = dc.ConsumerRegistry.init(a);
    defer registry.deinit();
    try registry.register(iree_consumer.consumer());

    const bound = try bindSelectedExecution(&registry, &plan, null);
    try std.testing.expectEqual(dc.TruthClass.metadata_only, bound.truth_class);
    try std.testing.expectEqual(dc.TruthClass.metadata_only, plan.selectedTruthClass().?);
    const result = try bound.execute();
    try std.testing.expect(result.isMetadataOnly());
}

test "execution_binding_bridge classifies non-live and missing launch witness failures" {
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).simulated_result,
        std.meta.activeTag(classifyExecuteLiveShellFailure(error.SimulatedResult, .unknown)),
    );
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).metadata_only_result,
        std.meta.activeTag(classifyExecuteLiveShellFailure(error.MetadataOnlyResult, .unknown)),
    );
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).missing_session_id,
        std.meta.activeTag(classifyExecuteLiveShellFailure(error.MissingSessionId, .unknown)),
    );
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).missing_first_token_id,
        std.meta.activeTag(classifyExecuteLiveShellFailure(error.MissingFirstTokenId, .unknown)),
    );
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).missing_residency,
        std.meta.activeTag(classifyExecuteLiveShellFailure(error.MissingResidency, .unknown)),
    );
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).not_executable,
        std.meta.activeTag(classifyExecuteLiveShellFailure(error.NotExecutable, .unknown)),
    );

    const internal = classifyExecuteLiveShellFailure(error.InternalError, .prefill);
    try std.testing.expectEqual(
        std.meta.Tag(LiveShellFailure).internal_launch,
        std.meta.activeTag(internal),
    );
    try std.testing.expectEqual(LaunchStage.prefill, internal.internal_launch);

    try std.testing.expectError(
        error.SimulatedResult,
        requireLiveShellExecution(.{ .simulated = .{ .estimated_latency_ns = 3 } }),
    );
    try std.testing.expectError(
        error.MetadataOnlyResult,
        requireLiveShellExecution(.{ .metadata_only = .{ .reason = "iree stub" } }),
    );
    try std.testing.expectError(
        error.MissingSessionId,
        requireLiveShellExecution(.{ .live = .{ .tokens_emitted = 1 } }),
    );
    try std.testing.expectError(
        error.MissingFirstTokenId,
        requireLiveShellExecution(.{ .live = .{
            .tokens_emitted = 1,
            .session_id = 9,
        } }),
    );
    try std.testing.expectError(
        error.MissingResidency,
        requireLiveShellExecution(.{ .live = .{
            .tokens_emitted = 1,
            .session_id = 9,
            .first_token_id = 7,
        } }),
    );
    const missing_residency: LiveShellFailure = .missing_residency;
    const simulated_result: LiveShellFailure = .simulated_result;
    const internal_create_session: LiveShellFailure = .{ .internal_launch = .create_session };
    try std.testing.expectEqualStrings(
        "stage=residency reason=missing_execution_witness",
        missing_residency.failureDetail(),
    );
    try std.testing.expectEqualStrings(
        "Launch result not live",
        simulated_result.clientMessage(),
    );
    try std.testing.expectEqualStrings(
        "stage=prefill reason=decode_failed",
        LaunchStage.prefill.failureDetail(),
    );
    try std.testing.expectEqualStrings(
        "Create session failed",
        internal_create_session.clientMessage(),
    );
}

test "execution_binding_bridge classifies serve-time operational failures" {
    const slots_full: LiveRequestFailure = .admission_all_slots_occupied;
    const page_pool_full: LiveRequestFailure = .admission_page_budget_over_capacity;
    const slot_taken: LiveRequestFailure = .admission_page_budget_slot_taken;
    const slot_out_of_range: LiveRequestFailure = .admission_page_budget_slot_out_of_range;
    const internal_page_budget: LiveRequestFailure = .admission_page_budget_internal_error;
    const missing_bound: LiveRequestFailure = .missing_bound_execution;
    const launch_fail: LiveRequestFailure = .{ .live_shell = .{ .internal_launch = .prefill } };

    try std.testing.expectEqualStrings(
        "stage=admission reason=all_slots_occupied",
        slots_full.failureDetail(),
    );
    try std.testing.expectEqualStrings(
        "admission denied: page pool at capacity\n",
        page_pool_full.clientMessage(),
    );
    try std.testing.expectEqualStrings(
        "admission denied: request slot already in use\n",
        slot_taken.clientMessage(),
    );
    try std.testing.expectEqualStrings(
        "stage=admission reason=page_budget_slot_out_of_range",
        slot_out_of_range.failureDetail(),
    );
    try std.testing.expectEqualStrings(
        "admission denied: internal page-budget error\n",
        internal_page_budget.clientMessage(),
    );
    try std.testing.expectEqual(@as(u16, 503), slots_full.statusCode());
    try std.testing.expectEqual(@as(?u32, 1), slots_full.retryAfterSeconds());
    try std.testing.expectEqualStrings(
        "Selected launch binding missing",
        missing_bound.clientMessage(),
    );
    try std.testing.expectEqual(@as(u16, 500), missing_bound.statusCode());
    try std.testing.expectEqual(@as(?u32, null), launch_fail.retryAfterSeconds());
    try std.testing.expectEqualStrings(
        "stage=prefill reason=decode_failed",
        launch_fail.failureDetail(),
    );
}

test "execution_binding_bridge classifies bind failures and invalidates the selected candidate" {
    const graph_mod = @import("../ir/graph.zig");
    const tensor = @import("../ir/tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    try g.setLogicalProgramId("bridge_bind_reject");

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const request = try @import("../request_witness.zig").RequestWitness.fromNode(&g, node_id, .decode);
    var plan = decision_mod.KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const family = @import("../ir/family_witness.zig").FamilyWitness.fromNode(&g, node_id);
    const numerics = try @import("numerics_witness.zig").NumericsWitness.fromNode(&g, node_id);
    const binding = binding_mod.ExecutionBinding{
        .kernel_name = "silu",
        .backend = "metal-m1max",
        .consumer = "missing-consumer",
    };
    const candidate_index = try plan.considerCandidate("silu", binding, family, numerics, null);
    _ = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;

    try std.testing.expectEqual(
        BindFailure.consumer_unavailable,
        classifyBindFailure(error.ConsumerUnavailable),
    );
    rejectSelectedBinding(&plan, error.ConsumerUnavailable);

    try std.testing.expectEqual(decision_mod.DecisionState.blocked, plan.state());
    try std.testing.expect(!plan.candidates.items[candidate_index].admissible);
    try std.testing.expectEqual(
        decision_mod.RejectCode.operational_fallback,
        plan.candidates.items[candidate_index].reject_reason.?.code,
    );
    try std.testing.expectEqualStrings(
        "selected consumer is not registered in the live serve runtime",
        plan.blocked.?.reason.detail,
    );
}

fn testSelectedPlan(
    allocator: std.mem.Allocator,
    logical_program_id: []const u8,
    op: @import("../ir/ops.zig").Op,
    kernel_name: []const u8,
    consumer_name: []const u8,
) !decision_mod.KernelDecisionPlan {
    const graph_mod = @import("../ir/graph.zig");
    const tensor = @import("../ir/tensor.zig");
    const coststore = @import("coststore.zig");

    var g = graph_mod.Graph.init(allocator);
    defer g.deinit();
    try g.setLogicalProgramId(logical_program_id);

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const y = try g.addValue(t, graph_mod.NONE, "%y");
    const z = try g.addValue(t, graph_mod.NONE, "%z");
    const inputs = switch (op) {
        .flash_attention => &[_]graph_mod.ValueId{ x, y, z },
        else => &[_]graph_mod.ValueId{x},
    };
    const node_id = try g.addNode(op, switch (op) {
        .flash_attention => .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 },
        else => .{},
    }, inputs, &[_]tensor.TensorType{t});

    const request = try @import("../request_witness.zig").RequestWitness.fromNode(&g, node_id, .decode);
    var plan = decision_mod.KernelDecisionPlan.init(allocator, request);

    const family = @import("../ir/family_witness.zig").FamilyWitness.fromNode(&g, node_id);
    const numerics = try @import("numerics_witness.zig").NumericsWitness.fromNode(&g, node_id);
    const binding = binding_mod.ExecutionBinding{
        .kernel_name = kernel_name,
        .backend = "metal-m1max",
        .consumer = consumer_name,
    };
    _ = try plan.considerCandidate(kernel_name, binding, family, numerics, .{
        .kernel_name = kernel_name,
        .backend = "metal-m1max",
        .shape = coststore.ShapeKey{ .batch = 1, .seq = 64 },
        .time_us = 1.2,
        .source_class = .measured,
        .store_source = .measured,
        .specificity = .exact_shape,
        .confidence = 1.0,
    });
    _ = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;
    return plan;
}

fn testLiveExec(plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
    _ = plan;
    return .{ .live = .{ .tokens_emitted = 11 } };
}

fn testLiveShellExec(plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
    _ = plan;
    return .{ .live = .{
        .tokens_emitted = 17,
        .session_id = 9,
        .first_token_id = 123,
        .residency = .{ .backend_residency_id = 3, .n_past = 64, .resident = true },
    } };
}
