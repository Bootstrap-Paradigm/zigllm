const std = @import("std");
const host = @import("host_shell.zig");
const pst = @import("runtime/program_state_table.zig");
const probe = @import("runtime/probe_state.zig");
const request_mod = @import("request_witness.zig");
const family_mod = @import("ir/family_witness.zig");
const numerics_mod = @import("runtime/numerics_witness.zig");
const cost_mod = @import("runtime/cost_witness.zig");
const binding_mod = @import("runtime/execution_binding.zig");
const decision_mod = @import("kernel_decision_plan.zig");

pub const DecisionWithPlan = struct {
    decision: host.Decision,
    plan: decision_mod.KernelDecisionPlan,

    pub fn deinit(self: *DecisionWithPlan) void {
        self.plan.deinit();
    }
};

pub fn decideAndPlan(
    ps: *pst.ProgramState,
    fp: host.RequestFingerprint,
    ctx: host.DecisionContext,
    new_probes_this_round: *u8,
    allocator: std.mem.Allocator,
) !DecisionWithPlan {
    const decision = try host.decideRequestPath(ps, fp, ctx, new_probes_this_round);
    const request = buildRequestWitness(ps, fp);
    var plan = decision_mod.KernelDecisionPlan.init(allocator, request);

    for (ctx.candidate_paths) |path| {
        const binding = bindingForPath(path, ctx.backend_tag);
        const family = familyForPath(path, fp.effect_hint, fp.prefix_hash != 0 or fp.kv_layout != 0);
        const numerics = numericsForPath(path, fp.effect_hint);
        const cost = if (request.bucket) |bucket_info|
            costForPath(ps, ctx.backend_tag, path, bucket_info)
        else
            null;
        _ = try plan.considerCandidate(path, binding, family, numerics, cost);
    }

    switch (decision) {
        .launch => |meta| {
            if (plan.selectCandidateByKernelName(meta.path) == null) {
                _ = plan.chooseBestAdmissible();
            }
        },
        .probe_scheduled => plan.setDeferred(.{
            .code = .probe_scheduled,
            .detail = "probe scheduled before a compiler-owned dense path has cached evidence",
        }),
        .safe_fallback => |r| plan.setFallback(mapFallbackReason(r.reason), null),
        .reject => |r| plan.setBlocked(mapRejectReason(r.reason)),
    }

    return .{
        .decision = decision,
        .plan = plan,
    };
}

fn buildRequestWitness(ps: *pst.ProgramState, fp: host.RequestFingerprint) request_mod.RequestWitness {
    const sel = ps.bucket_runtime.select(fp.shape);
    const bucket_meta = switch (sel) {
        .choose => |m| m,
        .no_feasible_bucket => null,
    };
    const family = requestFamily(fp.effect_hint, fp.prefix_hash != 0 or fp.kv_layout != 0);
    const numerics = numericsForPath("<request>", fp.effect_hint);
    const effects = requestEffects(fp.effect_hint);
    const partition = request_mod.PartitionRequirements{
        .requires_mesh = false,
        .requires_process_isolation = false,
        .tp_group = 0,
    };

    return .{
        .logical_program_id = fp.logical_program_id,
        .node_id = std.math.maxInt(u32),
        .phase = .decode,
        .request_class = switch (fp.effect_hint) {
            .plain => .ordinary_dense,
            .structured_json, .host_callback, .spec_decode => .frontier_effectful,
        },
        .shape = .{
            .input_rank = 2,
            .output_rank = 2,
            .batch = @intCast(fp.shape.batch),
            .seq = @intCast(fp.shape.seq),
            .has_dynamic_dims = false,
        },
        .bucket = if (bucket_meta) |m| .{
            .request_batch = @intCast(m.request.batch),
            .request_seq = @intCast(m.request.seq),
            .bucket_batch = @intCast(m.bucket.batch),
            .bucket_seq = @intCast(m.bucket.seq),
            .exact = m.exact,
        } else null,
        .family = family,
        .numerics = numerics,
        .effects = effects,
        .partition = partition,
        .fingerprint_hash = fp.stableHash(),
    };
}

fn requestFamily(effect_hint: host.EffectKindHint, prefix_resident: bool) family_mod.FamilyWitness {
    return .{ .decode_lane = .{
        .causal = true,
        .exact = switch (effect_hint) {
            .structured_json, .host_callback => true,
            .plain, .spec_decode => false,
        },
        .effect = switch (effect_hint) {
            .plain => .pure,
            .structured_json, .host_callback => .host_callback,
            .spec_decode => .may_rollback,
        },
        .prefix_resident = prefix_resident,
    } };
}

fn familyForPath(path: []const u8, effect_hint: host.EffectKindHint, prefix_resident: bool) family_mod.FamilyWitness {
    const effect: @import("ir/ops.zig").EffectKind = if (std.mem.indexOf(u8, path, "paged") != null or std.mem.indexOf(u8, path, "kv") != null)
        .reads_external_state
    else if (std.mem.indexOf(u8, path, "spec") != null or std.mem.indexOf(u8, path, "tree") != null)
        .may_rollback
    else switch (effect_hint) {
        .structured_json, .host_callback => .host_callback,
        .plain => .pure,
        .spec_decode => .may_rollback,
    };

    return .{ .decode_lane = .{
        .causal = true,
        .exact = switch (effect_hint) {
            .structured_json, .host_callback => true,
            .plain, .spec_decode => false,
        },
        .effect = effect,
        .prefix_resident = prefix_resident,
    } };
}

fn numericsForPath(path: []const u8, effect_hint: host.EffectKindHint) numerics_mod.NumericsWitness {
    _ = path;
    return .{
        .input_dtype = .f16,
        .output_dtype = .f16,
        .accumulation_dtype = .f32,
        .deterministic = effect_hint != .spec_decode,
        .stable_reduction_order = false,
        .tolerance_class = switch (effect_hint) {
            .plain => .reduction_sensitive,
            .structured_json, .host_callback => .floating_stable,
            .spec_decode => .opaque_backend,
        },
        .source = .declared_contract,
    };
}

fn requestEffects(effect_hint: host.EffectKindHint) request_mod.EffectRequirements {
    return .{
        .strongest_effect = switch (effect_hint) {
            .plain => .pure,
            .structured_json, .host_callback => .host_callback,
            .spec_decode => .may_rollback,
        },
        .needs_external_state = false,
        .needs_collective = false,
        .needs_host_callback = effect_hint == .structured_json or effect_hint == .host_callback,
        .may_rollback = effect_hint == .spec_decode,
        .nondeterministic = false,
    };
}

fn bindingForPath(path: []const u8, backend: []const u8) binding_mod.ExecutionBinding {
    return .{
        .kernel_name = path,
        .backend = backend,
        .consumer = "llamacpp",
        .mode = .live,
        .truth_origin = .compiler_selected,
        .effect = if (std.mem.indexOf(u8, path, "paged") != null or std.mem.indexOf(u8, path, "kv") != null)
            .reads_external_state
        else if (std.mem.indexOf(u8, path, "spec") != null or std.mem.indexOf(u8, path, "tree") != null)
            .may_rollback
        else
            .pure,
        .capabilities = .{
            .external_state = std.mem.indexOf(u8, path, "paged") != null or std.mem.indexOf(u8, path, "kv") != null,
            .rollback = std.mem.indexOf(u8, path, "spec") != null or std.mem.indexOf(u8, path, "tree") != null,
            .host_callback = std.mem.indexOf(u8, path, "json") != null or std.mem.indexOf(u8, path, "grammar") != null,
        },
    };
}

fn costForPath(ps: *const pst.ProgramState, backend: []const u8, path: []const u8, bucket_info: request_mod.BucketWitness) ?cost_mod.CostWitness {
    const key = probe.ProbeKey{
        .machine = backend,
        .path = path,
        .batch = bucket_info.bucket_batch,
        .seq = bucket_info.bucket_seq,
    };
    const entry = ps.probes.peek(key) orelse return null;
    const source_class: cost_mod.EvidenceClass = switch (entry.state) {
        .fresh_measured => .measured,
        .stale_requeued => .estimated,
        .pending_coalesced, .missing_enqueued, .budget_fallback, .not_consulted => .unavailable,
    };
    if (entry.last_measured_us == null and source_class == .unavailable) return null;
    return .{
        .kernel_name = path,
        .backend = backend,
        .shape = .{
            .batch = key.batch,
            .seq = key.seq,
        },
        .time_us = entry.last_measured_us,
        .source_class = source_class,
        .store_source = null,
        .specificity = if (entry.last_measured_us != null) .exact_shape else .unavailable,
        .confidence = switch (source_class) {
            .measured => 1.0,
            .estimated => 0.6,
            .declared => 0.4,
            .unavailable => 0.0,
        },
    };
}

fn mapFallbackReason(reason: []const u8) decision_mod.RejectReason {
    if (std.mem.eql(u8, reason, "force_exact_no_cached_path")) {
        return .{ .code = .force_exact_cache_miss, .detail = reason };
    }
    if (std.mem.eql(u8, reason, "probe_pending_coalesced")) {
        return .{ .code = .probe_pending, .detail = reason };
    }
    if (std.mem.eql(u8, reason, "all_probes_budget_exhausted")) {
        return .{ .code = .budget_exhausted, .detail = reason };
    }
    return .{ .code = .operational_fallback, .detail = reason };
}

fn mapRejectReason(reason: []const u8) decision_mod.RejectReason {
    if (std.mem.eql(u8, reason, "no_feasible_bucket")) {
        return .{ .code = .bucket_unavailable, .detail = reason };
    }
    return .{ .code = .operational_fallback, .detail = reason };
}

test "host_shell_spine mirrors launch decisions into a selected kernel decision plan" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]@import("runtime/bucket_runtime.zig").Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("shadow_lpi", &buckets);

    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "flash_attention_fused",
        .batch = 1,
        .seq = 128,
    }, 1.2);
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "ggml_decode",
        .batch = 1,
        .seq = 128,
    }, 3.4);

    var new: u8 = 0;
    var result = try decideAndPlan(ps, .{
        .logical_program_id = "shadow_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0xbeef,
        .kv_layout = 1,
        .shape = .{ .batch = 1, .seq = 64 },
    }, .{}, &new, a);
    defer result.deinit();

    switch (result.decision) {
        .launch => |m| try std.testing.expectEqualStrings("flash_attention_fused", m.path),
        else => return error.ExpectedLaunch,
    }
    try std.testing.expectEqual(decision_mod.DecisionState.selected, result.plan.state());
    try std.testing.expectEqualStrings("flash_attention_fused", result.plan.selectedCandidate().?.kernel_name);
    try std.testing.expectEqualStrings("decode_lane", result.plan.request.family.kindName());
    try std.testing.expect(result.plan.request.bucket != null);
}

test "host_shell_spine records deferred probe scheduling explicitly" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]@import("runtime/bucket_runtime.zig").Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("cold_shadow_lpi", &buckets);

    var new: u8 = 0;
    var result = try decideAndPlan(ps, .{
        .logical_program_id = "cold_shadow_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, .{ .candidate_paths = &[_][]const u8{"gemm"} }, &new, a);
    defer result.deinit();

    switch (result.decision) {
        .probe_scheduled => {},
        else => return error.ExpectedProbeScheduled,
    }
    try std.testing.expectEqual(decision_mod.DecisionState.deferred, result.plan.state());
    try std.testing.expectEqual(decision_mod.RejectCode.probe_scheduled, result.plan.deferred.?.reason.code);
}

test "host_shell_spine records exact-path cache misses as explicit fallback reasons" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]@import("runtime/bucket_runtime.zig").Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("json_shadow_lpi", &buckets);

    var new: u8 = 0;
    var result = try decideAndPlan(ps, .{
        .logical_program_id = "json_shadow_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
        .effect_hint = .structured_json,
    }, .{ .candidate_paths = &[_][]const u8{"gemm"} }, &new, a);
    defer result.deinit();

    switch (result.decision) {
        .safe_fallback => |r| try std.testing.expectEqualStrings("force_exact_no_cached_path", r.reason),
        else => return error.ExpectedSafeFallback,
    }
    try std.testing.expectEqual(decision_mod.DecisionState.fallback, result.plan.state());
    try std.testing.expectEqual(decision_mod.RejectCode.force_exact_cache_miss, result.plan.fallback.?.reason.code);
}
