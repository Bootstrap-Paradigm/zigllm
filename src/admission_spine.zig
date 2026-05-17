const std = @import("std");
const tensor = @import("ir/tensor.zig");
const ops = @import("ir/ops.zig");
const family_mod = @import("ir/family_witness.zig");
const request_mod = @import("request_witness.zig");
const decision_mod = @import("kernel_decision_plan.zig");
const binding_mod = @import("runtime/execution_binding.zig");
const numerics_mod = @import("runtime/numerics_witness.zig");
const cost_mod = @import("runtime/cost_witness.zig");
const backend_mod = @import("backend/iree/backend.zig");
const admission_mod = @import("backend/iree/admission.zig");

pub const CandidateInput = struct {
    binding: binding_mod.ExecutionBinding,
    family: ?family_mod.FamilyWitness = null,
    numerics: ?numerics_mod.NumericsWitness = null,
    cost: ?cost_mod.CostWitness = null,
};

pub const FrontDoorInput = struct {
    logical_program_id: []const u8,
    route: backend_mod.RouteWitness,
    facts: admission_mod.FrontDoorFacts,
    phase: request_mod.RequestPhase = .decode,
    bucket: ?request_mod.BucketWitness = null,
    fingerprint_hash: ?u64 = null,
    candidates: []const CandidateInput = &.{},
};

pub const FrontDoorDecision = struct {
    admission: admission_mod.AdmissionPlan,
    plan: decision_mod.KernelDecisionPlan,

    pub fn deinit(self: *FrontDoorDecision) void {
        self.plan.deinit();
    }
};

pub fn decideFrontDoor(
    allocator: std.mem.Allocator,
    input: FrontDoorInput,
) !FrontDoorDecision {
    const admission = try admission_mod.planFrontDoor(input.route, input.facts);
    const request = buildRequestWitness(input, admission);
    var plan = decision_mod.KernelDecisionPlan.init(allocator, request);

    for (input.candidates) |candidate| {
        _ = try plan.considerCandidate(
            candidate.binding.kernel_name,
            candidate.binding,
            candidate.family orelse request.family,
            candidate.numerics orelse request.numerics,
            candidate.cost,
        );
    }

    switch (admission) {
        .ordinary_dense => {
            if (plan.chooseBestAdmissible() == null and input.candidates.len > 0) {
                plan.setBlocked(.{
                    .code = .operational_fallback,
                    .detail = "ordinary dense admission found no admissible execution binding",
                });
            }
        },
        .moe_route_tensor => {
            _ = plan.chooseBestAdmissible();
        },
        .custom_op_isolated => |isolated| {
            plan.setFallback(.{
                .code = .process_isolation_required,
                .detail = isolated.reason,
            }, null);
        },
        .blocked => |blocked| {
            plan.setBlocked(mapBlockedReason(blocked));
        },
    }

    return .{
        .admission = admission,
        .plan = plan,
    };
}

fn buildRequestWitness(
    input: FrontDoorInput,
    admission: admission_mod.AdmissionPlan,
) request_mod.RequestWitness {
    const frontier_num_experts = switch (admission) {
        .moe_route_tensor => |moe| moe.frontier.num_experts,
        else => null,
    };
    const family = routeFamily(input.route, frontier_num_experts);
    const numerics = routeNumerics(input.route);
    const effects = requestEffects(family);
    const partition = request_mod.PartitionRequirements{
        .requires_mesh = false,
        .requires_process_isolation = input.route.requiresProcessIsolation(),
        .tp_group = 0,
    };

    return .{
        .logical_program_id = input.logical_program_id,
        .node_id = std.math.maxInt(u32),
        .phase = input.phase,
        .request_class = deriveRequestClass(family, partition),
        .shape = .{
            .input_rank = if (input.route.requiresRouteFrontierInput() and input.facts.route_tensor != null) 3 else 2,
            .output_rank = if (input.route.requiresRouteFrontierInput()) 3 else 2,
            .batch = if (input.facts.has_token_ids) 1 else null,
            .seq = if (input.facts.has_token_ids) @as(?u32, @intCast(input.facts.token_count)) else null,
            .has_dynamic_dims = !input.facts.has_token_ids or (input.route.requiresRouteFrontierInput() and input.facts.route_tensor == null),
        },
        .bucket = input.bucket,
        .family = family,
        .numerics = numerics,
        .effects = effects,
        .partition = partition,
        .fingerprint_hash = input.fingerprint_hash,
    };
}

fn deriveRequestClass(
    family: family_mod.FamilyWitness,
    partition: request_mod.PartitionRequirements,
) request_mod.RequestClass {
    if (partition.requires_process_isolation) return .custom_opaque;
    if (partition.requires_mesh) return .distributed;
    if (family.isOrdinaryDenseEligible()) return .ordinary_dense;
    return .frontier_effectful;
}

fn routeFamily(
    route: backend_mod.RouteWitness,
    frontier_num_experts: ?u32,
) family_mod.FamilyWitness {
    if (route.isCustomOpLane()) {
        return .{ .opaque_effectful = .{
            .op = .custom_opaque,
            .effect = .nondeterministic,
            .name = route.lane,
            .reason = .custom_opaque,
            .signature_char = ops.Op.custom_opaque.sigChar(),
            .proof_style = .custom_opaque_contract,
        } };
    }
    if (route.requiresRouteFrontierInput()) {
        const num_experts = frontier_num_experts orelse if (route.router.top_k > 0) route.router.top_k else 1;
        return .{ .moe_router = .{
            .op = .router_topk,
            .num_experts = num_experts,
            .top_k = route.router.top_k,
            .sorted = route.router.sorted,
            .effect = .nondeterministic,
            .signature_char = ops.Op.router_topk.sigChar(),
            .proof_style = .named_opaque_contract,
        } };
    }
    return .{ .decode_lane = .{
        .causal = true,
        .exact = false,
        .effect = .pure,
        .prefix_resident = false,
    } };
}

fn routeNumerics(route: backend_mod.RouteWitness) numerics_mod.NumericsWitness {
    if (route.isCustomOpLane()) {
        return .{
            .input_dtype = .f32,
            .output_dtype = .f32,
            .accumulation_dtype = .f32,
            .deterministic = false,
            .stable_reduction_order = false,
            .tolerance_class = .opaque_backend,
            .source = .declared_contract,
        };
    }
    if (route.requiresRouteFrontierInput()) {
        return .{
            .input_dtype = .f32,
            .output_dtype = .f32,
            .accumulation_dtype = .f32,
            .deterministic = false,
            .stable_reduction_order = false,
            .tolerance_class = .reduction_sensitive,
            .source = .declared_contract,
        };
    }
    return .{
        .input_dtype = .f16,
        .output_dtype = .f16,
        .accumulation_dtype = .f32,
        .deterministic = true,
        .stable_reduction_order = false,
        .tolerance_class = .reduction_sensitive,
        .source = .declared_contract,
    };
}

fn requestEffects(family: family_mod.FamilyWitness) request_mod.EffectRequirements {
    const effect = family.effect();
    return .{
        .strongest_effect = effect,
        .needs_external_state = switch (effect) {
            .reads_external_state, .writes_external_state => true,
            else => false,
        },
        .needs_collective = effect == .collective_barrier,
        .needs_host_callback = effect == .host_callback,
        .may_rollback = effect == .may_rollback,
        .nondeterministic = effect == .nondeterministic,
    };
}

fn mapBlockedReason(blocked: admission_mod.BlockedPlan) decision_mod.RejectReason {
    if (blocked.requires_process_isolation or blocked.custom_op_admission_lane) {
        return .{
            .code = .process_isolation_required,
            .detail = blocked.reason,
        };
    }
    return switch (blocked.missing_requirement) {
        .token_ids, .route_tensor, .isolated_runtime => .{
            .code = .missing_ingress_payload,
            .detail = blocked.reason,
        },
        .none => .{
            .code = .operational_fallback,
            .detail = blocked.reason,
        },
    };
}

test "admission_spine carries ordinary dense admission into selected live execution" {
    const coststore = @import("runtime/coststore.zig");
    const bridge = @import("runtime/execution_binding_bridge.zig");
    const dc = @import("runtime/dispatch_consumer.zig");
    const consumers = @import("runtime/consumers.zig");
    const allocator = std.testing.allocator;

    var result = try decideFrontDoor(allocator, .{
        .logical_program_id = "dense_frontdoor",
        .route = .{},
        .facts = .{
            .has_token_ids = true,
            .token_count = 8,
        },
        .bucket = .{
            .request_batch = 1,
            .request_seq = 8,
            .bucket_batch = 1,
            .bucket_seq = 128,
            .exact = false,
        },
        .fingerprint_hash = 0xabc,
        .candidates = &.{
            .{
                .binding = .{
                    .kernel_name = "llama_decode_baseline",
                    .backend = "llamacpp",
                    .consumer = "llamacpp",
                },
                .cost = .{
                    .kernel_name = "llama_decode_baseline",
                    .backend = "llamacpp",
                    .shape = coststore.ShapeKey{ .batch = 1, .seq = 128 },
                    .time_us = 13.0,
                    .source_class = .measured,
                    .store_source = .measured,
                    .specificity = .exact_shape,
                    .confidence = 1.0,
                },
            },
            .{
                .binding = .{
                    .kernel_name = "flash_attention_fused",
                    .backend = "metal-m1max",
                    .consumer = "llamacpp",
                },
                .cost = .{
                    .kernel_name = "flash_attention_fused",
                    .backend = "metal-m1max",
                    .shape = coststore.ShapeKey{ .batch = 1, .seq = 128 },
                    .time_us = 7.0,
                    .source_class = .measured,
                    .store_source = .measured,
                    .specificity = .exact_shape,
                    .confidence = 1.0,
                },
            },
        },
    });
    defer result.deinit();

    try std.testing.expect(result.admission == .ordinary_dense);
    try std.testing.expectEqual(request_mod.RequestClass.ordinary_dense, result.plan.request.request_class);
    try std.testing.expectEqual(decision_mod.DecisionState.selected, result.plan.state());
    try std.testing.expectEqualStrings("flash_attention_fused", result.plan.selectedCandidate().?.kernel_name);
    try std.testing.expect(result.plan.request.bucket != null);
    try std.testing.expectEqual(@as(?u64, 0xabc), result.plan.request.fingerprint_hash);

    var live_consumer = consumers.LlamaCppConsumer.init(testLiveExec);
    var registry = dc.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    try registry.register(live_consumer.consumer());

    const bound = try bridge.bindSelectedExecution(&registry, &result.plan, null);
    const exec_result = try bound.execute();
    try std.testing.expect(exec_result.isLive());
    try std.testing.expectEqual(@as(u64, 17), exec_result.live.tokens_emitted);
}

test "admission_spine turns custom-op admission lanes into explicit fallback plans" {
    const allocator = std.testing.allocator;

    var result = try decideFrontDoor(allocator, .{
        .logical_program_id = "custom_frontdoor",
        .route = .{
            .lane = "custom_op_admission_lane",
            .kind = .bounded_frontier,
            .ordinary_dense_runtime_allowed = false,
            .requires_process_isolation = true,
            .custom_op_admission_lane = true,
            .next_action = "route_to_isolated_stream",
            .reason = "unknown numerics/effects require isolated execution",
        },
        .facts = .{
            .has_token_ids = true,
            .token_count = 2,
        },
    });
    defer result.deinit();

    try std.testing.expect(result.admission == .custom_op_isolated);
    try std.testing.expectEqual(request_mod.RequestClass.custom_opaque, result.plan.request.request_class);
    try std.testing.expectEqual(decision_mod.DecisionState.fallback, result.plan.state());
    try std.testing.expectEqual(decision_mod.RejectCode.process_isolation_required, result.plan.fallback.?.reason.code);
}

test "admission_spine records missing route tensor as explicit blocked ingress" {
    const allocator = std.testing.allocator;

    var result = try decideFrontDoor(allocator, .{
        .logical_program_id = "moe_frontdoor",
        .route = .{
            .lane = "deepseek_noaux_sorted_true",
            .kind = .named_frontier_lane,
            .ordinary_dense_runtime_allowed = false,
            .requires_router_runtime_object = true,
            .next_action = "promote_deepseek_sorted_true_intake_lane",
            .reason = "bounded router/topk/permute runtime object still missing",
            .router = .{
                .enabled = true,
                .top_k = 4,
                .sorted = true,
                .uses_gather = true,
                .uses_scatter = true,
            },
        },
        .facts = .{
            .has_token_ids = true,
            .token_count = 4,
        },
    });
    defer result.deinit();

    try std.testing.expect(result.admission == .blocked);
    try std.testing.expectEqual(request_mod.RequestClass.frontier_effectful, result.plan.request.request_class);
    try std.testing.expectEqual(decision_mod.DecisionState.blocked, result.plan.state());
    try std.testing.expectEqual(decision_mod.RejectCode.missing_ingress_payload, result.plan.blocked.?.reason.code);
}

fn testLiveExec(plan: *const @import("runtime/dispatch_consumer.zig").DispatchPlanView) @import("runtime/dispatch_consumer.zig").ConsumerError!@import("runtime/dispatch_consumer.zig").ExecutionResult {
    _ = plan;
    return .{ .live = .{ .tokens_emitted = 17 } };
}
