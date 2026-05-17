const std = @import("std");
const request_mod = @import("request_witness.zig");
const family_mod = @import("ir/family_witness.zig");
const binding_mod = @import("runtime/execution_binding.zig");
const numerics_mod = @import("runtime/numerics_witness.zig");
const cost_mod = @import("runtime/cost_witness.zig");
const dc = @import("runtime/dispatch_consumer.zig");

pub const RejectCode = enum {
    family_mismatch,
    unsupported_effect,
    unsupported_partition,
    process_isolation_required,
    numerics_mismatch,
    explicit_fallback_only,
    bucket_unavailable,
    probe_scheduled,
    probe_pending,
    budget_exhausted,
    force_exact_cache_miss,
    missing_ingress_payload,
    operational_fallback,
};

pub const RejectReason = struct {
    code: RejectCode,
    detail: []const u8 = "",
};

pub const CandidateVerdict = struct {
    kernel_name: []const u8,
    binding: binding_mod.ExecutionBinding,
    family: family_mod.FamilyWitness,
    numerics: numerics_mod.NumericsWitness,
    cost: ?cost_mod.CostWitness = null,
    admissible: bool = false,
    reject_reason: ?RejectReason = null,
    selected: bool = false,

    pub fn effectiveCost(self: CandidateVerdict) f32 {
        return if (self.cost) |cost| cost.effectiveTimeUs() else std.math.inf(f32);
    }
};

pub const FallbackRecord = struct {
    reason: RejectReason,
    binding: ?binding_mod.ExecutionBinding = null,
};

pub const DeferredRecord = struct {
    reason: RejectReason,
};

pub const BlockedRecord = struct {
    reason: RejectReason,
};

pub const DecisionState = enum {
    unresolved,
    selected,
    deferred,
    fallback,
    blocked,
};

pub const KernelDecisionPlan = struct {
    allocator: std.mem.Allocator,
    request: request_mod.RequestWitness,
    candidates: std.ArrayList(CandidateVerdict) = .{},
    chosen_index: ?usize = null,
    selected_truth_class: ?dc.TruthClass = null,
    deferred: ?DeferredRecord = null,
    fallback: ?FallbackRecord = null,
    blocked: ?BlockedRecord = null,

    pub fn init(allocator: std.mem.Allocator, request: request_mod.RequestWitness) KernelDecisionPlan {
        return .{
            .allocator = allocator,
            .request = request,
        };
    }

    pub fn deinit(self: *KernelDecisionPlan) void {
        self.candidates.deinit(self.allocator);
    }

    fn clearSelectedFlags(self: *KernelDecisionPlan) void {
        for (self.candidates.items) |*candidate| candidate.selected = false;
    }

    fn clearTerminalState(self: *KernelDecisionPlan) void {
        self.deferred = null;
        self.fallback = null;
        self.blocked = null;
    }

    pub fn considerCandidate(
        self: *KernelDecisionPlan,
        kernel_name: []const u8,
        binding: binding_mod.ExecutionBinding,
        family: family_mod.FamilyWitness,
        numerics: numerics_mod.NumericsWitness,
        cost: ?cost_mod.CostWitness,
    ) !usize {
        var verdict = CandidateVerdict{
            .kernel_name = kernel_name,
            .binding = binding,
            .family = family,
            .numerics = numerics,
            .cost = cost,
        };

        if (!family.compatibleWith(self.request.family)) {
            verdict.reject_reason = .{ .code = .family_mismatch, .detail = "candidate family is not semantically compatible with the request witness" };
        } else if (self.request.partition.requires_mesh and !binding.capabilities.collectives) {
            verdict.reject_reason = .{ .code = .unsupported_partition, .detail = "request requires mesh-aware execution but binding does not advertise collective support" };
        } else if (self.request.partition.requires_process_isolation and !binding.capabilities.isolated) {
            verdict.reject_reason = .{ .code = .process_isolation_required, .detail = "request requires explicit isolated execution" };
        } else if (!binding.supportsEffect(self.request.effects.strongest_effect)) {
            verdict.reject_reason = .{ .code = .unsupported_effect, .detail = "binding does not support the request effect class" };
        } else if (!numerics.compatibleWith(self.request.numerics)) {
            verdict.reject_reason = .{ .code = .numerics_mismatch, .detail = "candidate numerics witness does not satisfy request numerics requirements" };
        } else if (binding.isFallbackOnly()) {
            verdict.reject_reason = .{ .code = .explicit_fallback_only, .detail = "binding is marked fallback/debug only and cannot win ordinary-path selection" };
        } else {
            verdict.admissible = true;
        }

        try self.candidates.append(self.allocator, verdict);
        return self.candidates.items.len - 1;
    }

    pub fn chooseBestAdmissible(self: *KernelDecisionPlan) ?usize {
        var best_index: ?usize = null;
        var best_cost = std.math.inf(f32);

        for (self.candidates.items, 0..) |candidate, index| {
            if (!candidate.admissible) continue;
            const candidate_cost = candidate.effectiveCost();
            if (best_index == null or candidate_cost < best_cost) {
                best_index = index;
                best_cost = candidate_cost;
            }
        }

        if (best_index) |index| {
            self.clearSelectedFlags();
            self.clearTerminalState();
            self.candidates.items[index].selected = true;
            self.chosen_index = index;
            self.selected_truth_class = null;
            return index;
        }
        return null;
    }

    pub fn selectedCandidate(self: *const KernelDecisionPlan) ?CandidateVerdict {
        if (self.chosen_index) |index| return self.candidates.items[index];
        return null;
    }

    pub fn selectedTruthClass(self: *const KernelDecisionPlan) ?dc.TruthClass {
        return self.selected_truth_class;
    }

    pub fn selectCandidateByKernelName(self: *KernelDecisionPlan, kernel_name: []const u8) ?usize {
        for (self.candidates.items, 0..) |candidate, index| {
            if (!candidate.admissible) continue;
            if (!std.mem.eql(u8, candidate.kernel_name, kernel_name)) continue;
            self.clearSelectedFlags();
            self.clearTerminalState();
            self.candidates.items[index].selected = true;
            self.chosen_index = index;
            self.selected_truth_class = null;
            return index;
        }
        return null;
    }

    pub fn recordSelectedTruthClass(self: *KernelDecisionPlan, truth_class: dc.TruthClass) void {
        if (self.chosen_index != null) self.selected_truth_class = truth_class;
    }

    pub fn setDeferred(self: *KernelDecisionPlan, reason: RejectReason) void {
        self.clearSelectedFlags();
        self.clearTerminalState();
        self.chosen_index = null;
        self.selected_truth_class = null;
        self.deferred = .{ .reason = reason };
    }

    pub fn setFallback(self: *KernelDecisionPlan, reason: RejectReason, binding: ?binding_mod.ExecutionBinding) void {
        self.clearSelectedFlags();
        self.clearTerminalState();
        self.chosen_index = null;
        self.selected_truth_class = null;
        self.fallback = .{ .reason = reason, .binding = binding };
    }

    pub fn setBlocked(self: *KernelDecisionPlan, reason: RejectReason) void {
        self.clearSelectedFlags();
        self.clearTerminalState();
        self.chosen_index = null;
        self.selected_truth_class = null;
        self.blocked = .{ .reason = reason };
    }

    pub fn rejectSelectedCandidate(self: *KernelDecisionPlan, reason: RejectReason) void {
        if (self.chosen_index) |index| {
            self.candidates.items[index].selected = false;
            self.candidates.items[index].admissible = false;
            self.candidates.items[index].reject_reason = reason;
        }
        self.setBlocked(reason);
    }

    pub fn state(self: *const KernelDecisionPlan) DecisionState {
        if (self.chosen_index != null) return .selected;
        if (self.deferred != null) return .deferred;
        if (self.fallback != null) return .fallback;
        if (self.blocked != null) return .blocked;
        return .unresolved;
    }
};

test "kernel_decision_plan ranks admissible candidates by cost and records semantic rejects" {
    const graph_mod = @import("ir/graph.zig");
    const tensor = @import("ir/tensor.zig");
    const coststore = @import("runtime/coststore.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");

    const flash_id = try g.addNode(.flash_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});
    const paged_id = try g.addNode(.paged_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});

    const request = try request_mod.RequestWitness.fromNode(&g, flash_id, .decode);
    var plan = KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const admissible_binding = binding_mod.ExecutionBinding{
        .kernel_name = "flash_fast",
        .backend = "metal-m1max",
        .consumer = "llamacpp",
    };
    const second_binding = binding_mod.ExecutionBinding{
        .kernel_name = "flash_faster",
        .backend = "metal-m1max",
        .consumer = "llamacpp",
    };
    const mismatch_binding = binding_mod.ExecutionBinding{
        .kernel_name = "paged_kernel",
        .backend = "metal-m1max",
        .consumer = "llamacpp",
        .capabilities = .{ .external_state = true },
    };

    const flash_family = family_mod.FamilyWitness.fromNode(&g, flash_id);
    const flash_numerics = try numerics_mod.NumericsWitness.fromNode(&g, flash_id);
    const paged_family = family_mod.FamilyWitness.fromNode(&g, paged_id);
    const paged_numerics = try numerics_mod.NumericsWitness.fromNode(&g, paged_id);

    _ = try plan.considerCandidate("flash_fast", admissible_binding, flash_family, flash_numerics, .{
        .kernel_name = "flash_fast",
        .backend = "metal-m1max",
        .shape = coststore.ShapeKey{ .batch = 1, .seq = 64 },
        .time_us = 14.0,
        .source_class = .measured,
        .store_source = .measured,
        .specificity = .exact_shape,
        .confidence = 1.0,
    });
    const faster_index = try plan.considerCandidate("flash_faster", second_binding, flash_family, flash_numerics, .{
        .kernel_name = "flash_faster",
        .backend = "metal-m1max",
        .shape = coststore.ShapeKey{ .batch = 1, .seq = 64 },
        .time_us = 9.0,
        .source_class = .measured,
        .store_source = .measured,
        .specificity = .exact_shape,
        .confidence = 1.0,
    });
    const reject_index = try plan.considerCandidate("paged_kernel", mismatch_binding, paged_family, paged_numerics, .{
        .kernel_name = "paged_kernel",
        .backend = "metal-m1max",
        .shape = coststore.ShapeKey{ .batch = 1, .seq = 64 },
        .time_us = 4.0,
        .source_class = .measured,
        .store_source = .measured,
        .specificity = .exact_shape,
        .confidence = 1.0,
    });

    const chosen = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;
    try std.testing.expectEqual(faster_index, chosen);
    try std.testing.expectEqual(DecisionState.selected, plan.state());
    try std.testing.expectEqualStrings("flash_faster", plan.selectedCandidate().?.kernel_name);
    try std.testing.expectEqual(@as(?dc.TruthClass, null), plan.selectedTruthClass());
    try std.testing.expect(!plan.candidates.items[reject_index].admissible);
    try std.testing.expectEqual(RejectCode.family_mismatch, plan.candidates.items[reject_index].reject_reason.?.code);
}

test "kernel_decision_plan refuses non-isolated bindings for custom opaque requests and can record explicit fallback" {
    const graph_mod = @import("ir/graph.zig");
    const tensor = @import("ir/tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 16 }), .f32, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.custom_opaque, .{ .custom_name = "dangerous_op" }, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const request = try request_mod.RequestWitness.fromNode(&g, node_id, .prefill);
    var plan = KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const family = family_mod.FamilyWitness.fromNode(&g, node_id);
    const numerics = try numerics_mod.NumericsWitness.fromNode(&g, node_id);
    const live_binding = binding_mod.ExecutionBinding{
        .kernel_name = "dangerous_live",
        .backend = "metal-m1max",
        .consumer = "llamacpp",
        .capabilities = .{ .nondeterministic = true },
    };
    const fallback_binding = binding_mod.ExecutionBinding{
        .kernel_name = "dangerous_fallback",
        .backend = "subprocess",
        .consumer = "isolated-runner",
        .mode = .fallback,
        .truth_origin = .explicit_fallback,
        .capabilities = .{ .isolated = true, .nondeterministic = true },
    };

    const index = try plan.considerCandidate("dangerous_live", live_binding, family, numerics, null);
    try std.testing.expect(!plan.candidates.items[index].admissible);
    try std.testing.expectEqual(RejectCode.process_isolation_required, plan.candidates.items[index].reject_reason.?.code);

    plan.setFallback(.{ .code = .explicit_fallback_only, .detail = "explicit isolated fallback lane retained for unsafe custom ops" }, fallback_binding);
    try std.testing.expectEqual(DecisionState.fallback, plan.state());
    try std.testing.expectEqual(@as(?dc.TruthClass, null), plan.selectedTruthClass());
}

test "kernel_decision_plan can record deferred operational decisions explicitly" {
    const graph_mod = @import("ir/graph.zig");
    const tensor = @import("ir/tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");
    const flash_id = try g.addNode(.flash_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});

    const request = try request_mod.RequestWitness.fromNode(&g, flash_id, .decode);
    var plan = KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    plan.setDeferred(.{ .code = .probe_scheduled, .detail = "probe scheduled before a cached dense path is available" });
    try std.testing.expectEqual(DecisionState.deferred, plan.state());
    try std.testing.expectEqual(@as(?dc.TruthClass, null), plan.selectedTruthClass());
}

test "kernel_decision_plan clears stale terminal state and can reject the selected candidate" {
    const graph_mod = @import("ir/graph.zig");
    const tensor = @import("ir/tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const request = try request_mod.RequestWitness.fromNode(&g, node_id, .decode);
    var plan = KernelDecisionPlan.init(a, request);
    defer plan.deinit();

    const family = family_mod.FamilyWitness.fromNode(&g, node_id);
    const numerics = try numerics_mod.NumericsWitness.fromNode(&g, node_id);
    const binding = binding_mod.ExecutionBinding{
        .kernel_name = "silu_live",
        .backend = "metal-m1max",
        .consumer = "llamacpp",
    };

    const index = try plan.considerCandidate("silu_live", binding, family, numerics, null);
    plan.setDeferred(.{ .code = .probe_pending, .detail = "probe pending" });
    _ = plan.chooseBestAdmissible() orelse return error.ExpectedChosenCandidate;
    try std.testing.expectEqual(DecisionState.selected, plan.state());
    try std.testing.expectEqual(@as(?DeferredRecord, null), plan.deferred);

    const reason: RejectReason = .{
        .code = .operational_fallback,
        .detail = "selected consumer does not cover the requested execution phase",
    };
    plan.recordSelectedTruthClass(.metadata_only);
    plan.rejectSelectedCandidate(reason);

    try std.testing.expectEqual(DecisionState.blocked, plan.state());
    try std.testing.expectEqual(@as(?dc.TruthClass, null), plan.selectedTruthClass());
    try std.testing.expect(!plan.candidates.items[index].selected);
    try std.testing.expect(!plan.candidates.items[index].admissible);
    try std.testing.expectEqual(reason.code, plan.candidates.items[index].reject_reason.?.code);
    try std.testing.expectEqualStrings(reason.detail, plan.candidates.items[index].reject_reason.?.detail);
}
