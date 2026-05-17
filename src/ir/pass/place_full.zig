// place_full.zig — Full 5-axis Placement propagation: TP × DP × PP × CP × EP.
//
// Extends place.zig (which handled TP-only) to the complete Mesh. Key rules:
//
//   TP (tensor parallel):
//     column-parallel GEMM: Rep × Shard(-1, tp) → Shard(-1, tp)
//     row-parallel GEMM:    Shard(-1, tp) × Shard(0, tp) → Partial(tp)
//     → post-row-parallel collective = AllReduce OR ReduceScatter (if CP active)
//
//   CP (context/sequence parallel, 109:177-194):
//     hidden activations [B, S, H] → Shard(-2, cp) along seq dim
//     RMSNorm/LayerNorm shard-safe (per-token reduction)
//     Attention: ring-attention or flash-ring — kernel concern, not placement
//     Post-row-parallel collective under CP = ReduceScatter instead of AllReduce
//     → saves 75% activation memory, same bandwidth
//
//   EP (expert parallel):
//     router_permute → All-to-All on EP group; tokens distributed across ranks
//     expert_gemm runs on local slice of experts
//     router_combine → All-to-All back
//
//   PP (pipeline parallel):
//     layers partitioned: stage i holds layers [i × L/P, (i+1) × L/P)
//     boundary send/recv on hidden state after residual
//     Collective info includes stage index for each collective
//
//   DP (data parallel):
//     no weight sharding; batch split; inference = pure replication per DP rank
//     (training adds gradient AllReduce across DP)
//
// Each collective entry now records { kind, mesh_axis, group_size, stage }
// so the host-side scheduler knows which communicator to use.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const tensor = @import("../tensor.zig");
const ops = @import("../ops.zig");
const mesh_mod = @import("../mesh.zig");
const permutation = @import("../permutation.zig");

pub const PlacementKind = enum { replicated, shard, partial };

/// Placement now tracks BOTH the TP shard (feature dim) and CP shard (seq dim)
/// independently. A value can be TP-sharded AND CP-sharded simultaneously.
pub const Placement = struct {
    kind: PlacementKind,
    // Tensor-parallel (feature dim): which logical dim, group size.
    tp_shard_dim: i8 = -128, // sentinel "not TP-sharded"
    tp_group: u8 = 1,
    // Context-parallel (seq dim): usually the 2nd axis of [B, S, H].
    cp_sharded: bool = false,
    cp_group: u8 = 1,
    // Expert-parallel (for MoE): the 0th dim of [E, capacity, H].
    ep_sharded: bool = false,
    ep_group: u8 = 1,
    // Partial-sum flag: output awaiting AllReduce / ReduceScatter.
    partial_tp: bool = false,
    partial_cp: bool = false,
    // Pipeline stage (which PP rank holds the value).
    pp_stage: u8 = 0,

    pub fn replicated() Placement {
        return .{ .kind = .replicated };
    }
    pub fn shardTP(dim: i8, tp: u8) Placement {
        return .{ .kind = .shard, .tp_shard_dim = dim, .tp_group = tp };
    }
    pub fn partialTP(tp: u8) Placement {
        return .{ .kind = .partial, .tp_group = tp, .partial_tp = true };
    }
    pub fn shardCP(cp: u8) Placement {
        return .{ .kind = .shard, .cp_sharded = true, .cp_group = cp };
    }

    pub fn isTPSharded(self: Placement) bool {
        return self.tp_shard_dim != -128;
    }
};

pub const CollectiveKind = enum {
    all_reduce,
    reduce_scatter,
    all_gather,
    all_to_all,
    send,
    recv,
    broadcast,
};

pub const CollectiveAxis = enum { tp, dp, pp, cp, ep, draft };

pub const CollectiveInsertion = struct {
    after_node: graph_mod.NodeId,
    kind: CollectiveKind,
    axis: CollectiveAxis,
    group_size: u8,
    pp_stage: u8 = 0,
    module_name: []const u8,
};

pub const PlaceResult = struct {
    value_placement: []Placement,
    collectives: std.ArrayList(CollectiveInsertion),
    allocator: std.mem.Allocator,
    mesh: mesh_mod.Mesh,

    pub fn deinit(self: *PlaceResult) void {
        self.allocator.free(self.value_placement);
        self.collectives.deinit(self.allocator);
    }

    pub fn countBy(self: *const PlaceResult, kind: CollectiveKind, axis: CollectiveAxis) usize {
        var n: usize = 0;
        for (self.collectives.items) |c| {
            if (c.kind == kind and c.axis == axis) n += 1;
        }
        return n;
    }

    pub fn leakedPartials(self: *const PlaceResult) usize {
        var n: usize = 0;
        for (self.value_placement) |p| {
            if (p.kind == .partial) n += 1;
        }
        return n;
    }
};

pub const PlacePolicy = struct {
    mesh: mesh_mod.Mesh = .{},
    /// Emit ReduceScatter instead of AllReduce when CP is active (saves 75%
    /// activation memory per 109_algebraic_serving_thesis.md:177-194).
    sequence_parallel: bool = false,
};

pub fn run(
    g: *const graph_mod.Graph,
    policy: PlacePolicy,
    allocator: std.mem.Allocator,
) !PlaceResult {
    const vp = try allocator.alloc(Placement, g.valueCount());
    for (vp) |*p| p.* = Placement.replicated();

    var collectives: std.ArrayList(CollectiveInsertion) = .{};
    errdefer collectives.deinit(allocator);

    const mesh = policy.mesh;

    // --- Weight placement from symbol patterns ---
    if (mesh.tp > 1) {
        for (g.weights.items) |wb| {
            const sym = wb.symbol;
            const wk = classifyWeight(sym);
            switch (wk) {
                .column_parallel => vp[wb.value_id] = Placement.shardTP(-1, mesh.tp),
                .row_parallel => vp[wb.value_id] = Placement.shardTP(0, mesh.tp),
                .expert_column_parallel => {
                    vp[wb.value_id] = Placement{
                        .kind = .shard,
                        .tp_shard_dim = -1,
                        .tp_group = mesh.tp,
                        .ep_sharded = mesh.ep > 1,
                        .ep_group = mesh.ep,
                    };
                },
                .expert_row_parallel => {
                    vp[wb.value_id] = Placement{
                        .kind = .shard,
                        .tp_shard_dim = 1,
                        .tp_group = mesh.tp,
                        .ep_sharded = mesh.ep > 1,
                        .ep_group = mesh.ep,
                    };
                },
                .none => {},
            }
        }
    }

    // --- Propagate + insert collectives per node ---
    for (g.nodes.items) |node| {
        const out_p = try inferOutputPlacement(g, node, vp, mesh);

        if (node.outputs.len == 1) {
            vp[node.outputs[0]] = out_p;
        } else {
            for (node.outputs) |oid| vp[oid] = out_p;
        }

        // Partial along TP → resolve (AllReduce or ReduceScatter)
        if (out_p.partial_tp) {
            const coll_kind: CollectiveKind = if (policy.sequence_parallel and mesh.cp > 1)
                .reduce_scatter
            else
                .all_reduce;
            try collectives.append(allocator, .{
                .after_node = node.id,
                .kind = coll_kind,
                .axis = .tp,
                .group_size = mesh.tp,
                .pp_stage = out_p.pp_stage,
                .module_name = moduleName(node.op),
            });
            // Post-collective: output is now Rep (or Shard-seq if we chose
            // ReduceScatter under CP).
            if (node.outputs.len == 1) {
                if (coll_kind == .reduce_scatter) {
                    vp[node.outputs[0]] = Placement.shardCP(mesh.cp);
                } else {
                    vp[node.outputs[0]] = Placement.replicated();
                }
            }
        }

        // MoE router_permute / router_combine → All-to-All on EP group
        if (mesh.ep > 1) {
            if (node.op == .router_permute or node.op == .router_combine) {
                try collectives.append(allocator, .{
                    .after_node = node.id,
                    .kind = .all_to_all,
                    .axis = .ep,
                    .group_size = mesh.ep,
                    .pp_stage = out_p.pp_stage,
                    .module_name = node.op.name(),
                });
            }
        }
    }

    // --- PP boundary send/recv ---
    if (mesh.pp > 1) {
        const total_layers = countLayers(g);
        if (total_layers > 0 and total_layers % mesh.pp == 0) {
            // One send/recv pair per stage boundary (pp-1 boundaries total).
            var stage: u8 = 0;
            while (stage + 1 < mesh.pp) : (stage += 1) {
                try collectives.append(allocator, .{
                    .after_node = 0, // placeholder — real impl tracks residual exit node
                    .kind = .send,
                    .axis = .pp,
                    .group_size = 1,
                    .pp_stage = stage,
                    .module_name = "stage_boundary",
                });
                try collectives.append(allocator, .{
                    .after_node = 0,
                    .kind = .recv,
                    .axis = .pp,
                    .group_size = 1,
                    .pp_stage = stage + 1,
                    .module_name = "stage_boundary",
                });
            }
        }
    }

    return .{
        .value_placement = vp,
        .collectives = collectives,
        .allocator = allocator,
        .mesh = mesh,
    };
}

const WeightKind = enum {
    column_parallel,
    row_parallel,
    expert_column_parallel,
    expert_row_parallel,
    none,
};

fn classifyWeight(symbol: []const u8) WeightKind {
    // LoRA adapter weights (suffix `.lora_A` or `.lora_B`) are small rank-r
    // matrices that should be REPLICATED across TP ranks. Sharding them
    // triggers extra AllReduces without compute benefit (rank is 8-64, tiny).
    // Must be checked FIRST because their symbols often contain the base
    // weight name (e.g., "lora_out/blk.0.attn_output.weight.lora_A" contains
    // "attn_output").
    if (std.mem.indexOf(u8, symbol, ".lora_A") != null) return .none;
    if (std.mem.indexOf(u8, symbol, ".lora_B") != null) return .none;

    // MoE weight patterns (they contain the dense substrings).
    if (std.mem.indexOf(u8, symbol, "expert_gate_up") != null) return .expert_column_parallel;
    if (std.mem.indexOf(u8, symbol, "expert_down") != null) return .expert_row_parallel;
    // Router gate: MUST be replicated, not column-parallel. Router is a tiny
    // GEMM whose output (logits over experts) feeds a datadep top-k that needs
    // full-Rep logits. Sharding it would silently require an implicit AllGather
    // before router_topk — a silent-wrong-output hazard. Standard MoE impls
    // replicate this small (hidden × n_experts) weight.
    if (std.mem.indexOf(u8, symbol, "router_gate") != null) return .none;
    if (std.mem.indexOf(u8, symbol, "ffn_gate_inp") != null) return .none;
    // Row-parallel dense (checked before column to avoid 'output.weight' clash).
    const row = [_][]const u8{ "attn_output", "ffn_down" };
    for (row) |p| if (std.mem.indexOf(u8, symbol, p) != null) return .row_parallel;
    // Column-parallel dense.
    const col = [_][]const u8{
        "attn_qkv",   "ffn_gate_up",
        "token_embd", "output.weight",
    };
    for (col) |p| if (std.mem.indexOf(u8, symbol, p) != null) return .column_parallel;
    return .none;
}

fn moduleName(op: ops.Op) []const u8 {
    return switch (op) {
        .matmul, .batch_matmul => "linear_row_parallel",
        .attention, .flash_attention, .paged_attention => "attn",
        .expert_gemm => "expert",
        else => op.name(),
    };
}

fn countLayers(g: *const graph_mod.Graph) u32 {
    // Count rms_norm nodes with "attn_norm" weight — each indicates a layer start.
    var n: u32 = 0;
    for (g.weights.items) |wb| {
        if (std.mem.indexOf(u8, wb.symbol, "attn_norm") != null) n += 1;
    }
    return n;
}

fn inferOutputPlacement(
    g: *const graph_mod.Graph,
    node: graph_mod.Node,
    vp: []Placement,
    mesh: mesh_mod.Mesh,
) !Placement {
    var in_buf: [8]Placement = undefined;
    if (node.inputs.len > in_buf.len) return Placement.replicated();
    for (node.inputs, 0..) |vid, i| in_buf[i] = vp[vid];
    const in_p = in_buf[0..node.inputs.len];

    // expert_gemm is .contraction in math_kind but needs rank-3 weight handling
    // (weight [E, K, N] rather than [K, N]). Route it to fusedRule where the
    // expert-aware logic lives.
    if (node.op == .expert_gemm) return fusedRule(node.op, in_p, mesh);

    return switch (node.op.mathKind()) {
        .contraction => contractionRule(in_p, mesh),
        .pointwise => pointwiseRule(in_p),
        .reduction => reductionRule(in_p),
        .permutation => permutationRule(
            node.op,
            node.attrs,
            if (node.inputs.len > 0) g.getValue(node.inputs[0]).ty else null,
            in_p,
        ),
        .datadep => Placement.replicated(),
        .fused => fusedRule(node.op, in_p, mesh),
    };
}

fn contractionRule(in_p: []const Placement, mesh: mesh_mod.Mesh) Placement {
    if (in_p.len < 2) return Placement.replicated();
    const X = in_p[0];
    const W = in_p[1];
    // Row-parallel: W sharded on input dim → output Partial on TP
    if (W.kind == .shard and W.tp_shard_dim == 0) {
        return Placement.partialTP(W.tp_group);
    }
    // Column-parallel: W sharded on output dim → output sharded on -1
    if (W.kind == .shard and W.tp_shard_dim == -1) {
        return Placement.shardTP(-1, W.tp_group);
    }
    _ = mesh;
    return X;
}

fn pointwiseRule(in_p: []const Placement) Placement {
    if (in_p.len == 0) return Placement.replicated();
    return in_p[0];
}

fn reductionRule(in_p: []const Placement) Placement {
    if (in_p.len == 0) return Placement.replicated();
    const t = in_p[0];
    if (t.kind == .shard and t.tp_shard_dim == -1) return Placement.partialTP(t.tp_group);
    return t;
}

fn mapShardDimThroughTranspose(attrs: ops.OpAttrs, rank: u8, shard_dim: i8) i8 {
    if (rank == 0) return shard_dim;
    const logical_axis: u8 = if (shard_dim < 0)
        @intCast(@as(i16, rank) + shard_dim)
    else
        @intCast(shard_dim);
    const perm = if (attrs.perm_rank > 0)
        permutation.Permutation.init(attrs.permutationSlice()) catch return shard_dim
    else
        permutation.Permutation.defaultTranspose(rank) catch return shard_dim;
    const out_axis = perm.outputAxisForInputAxis(logical_axis) catch return shard_dim;
    return if (shard_dim < 0)
        @intCast(@as(i16, out_axis) - @as(i16, rank))
    else
        @intCast(out_axis);
}

fn permutationRule(op: ops.Op, attrs: ops.OpAttrs, input_ty: ?tensor.TensorType, in_p: []const Placement) Placement {
    if (in_p.len == 0) return Placement.replicated();
    const t = in_p[0];
    if (op == .transpose and t.kind == .shard and input_ty != null) {
        return Placement.shardTP(
            mapShardDimThroughTranspose(attrs, input_ty.?.shape.rank, t.tp_shard_dim),
            t.tp_group,
        );
    }
    return t;
}

fn fusedRule(op: ops.Op, in_p: []const Placement, mesh: mesh_mod.Mesh) Placement {
    if (in_p.len >= 2 and in_p[1].kind == .shard and in_p[1].tp_shard_dim == -1) {
        return Placement.shardTP(-1, in_p[1].tp_group);
    }
    // All attention variants: inherit input placement (head-parallel when Shard).
    const is_attn = switch (op) {
        .attention, .flash_attention, .paged_attention, .paged_attention_v2, .mla_attention, .sliding_window_attention, .streaming_attention, .cascade_attention, .flash_decoding, .ring_attention, .tree_attention => true,
        else => false,
    };
    if (is_attn) {
        if (in_p.len > 0 and in_p[0].kind == .shard) return in_p[0];
    }
    if (op == .expert_gemm) {
        // Expert weight has rank 3: [E, input_dim, output_dim]. For
        // expert_row_parallel, the INPUT dim (axis 1) is sharded → Partial.
        // For expert_column_parallel, the OUTPUT dim (axis -1) is sharded →
        // Shard(-1). Axis 0 (the expert axis) is EP-sharded orthogonally.
        if (in_p.len >= 2 and in_p[1].kind == .shard) {
            if (in_p[1].tp_shard_dim == 1) {
                // Row-parallel: partial on TP, plus EP marking for combine step
                return Placement{
                    .kind = .partial,
                    .tp_shard_dim = -128,
                    .tp_group = in_p[1].tp_group,
                    .partial_tp = true,
                    .ep_sharded = mesh.ep > 1,
                    .ep_group = mesh.ep,
                };
            }
            return Placement{
                .kind = .shard,
                .tp_shard_dim = in_p[1].tp_shard_dim,
                .tp_group = in_p[1].tp_group,
                .ep_sharded = mesh.ep > 1,
                .ep_group = mesh.ep,
            };
        }
    }
    return if (in_p.len > 0) in_p[0] else Placement.replicated();
}

// ============================================================
// Tests
// ============================================================

test "place_full: TP=1 DP=4 → all replicated, no collectives" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    var pr = try run(&g, .{ .mesh = .{ .dp = 4 } }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 0), pr.collectives.items.len);
    // DP only affects worldSize, not per-value placement.
    try std.testing.expectEqual(@as(u32, 4), pr.mesh.worldSize());
}

test "place_full: TP=2 on Qwen2.5-0.5B → 48 AllReduce (no CP)" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    var pr = try run(&g, .{ .mesh = .{ .tp = 2 } }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 0), pr.countBy(.reduce_scatter, .tp));
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());
}

test "place_full: TP=2 × CP=2 + sequence_parallel → ReduceScatter instead of AllReduce" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    var pr = try run(&g, .{
        .mesh = .{ .tp = 2, .cp = 2 },
        .sequence_parallel = true,
    }, a);
    defer pr.deinit();
    // 48 row-parallel boundaries now emit ReduceScatter, not AllReduce.
    try std.testing.expectEqual(@as(usize, 0), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.reduce_scatter, .tp));
}

test "place_full: TP=2 × PP=4 on 24-layer Qwen2.5 → PP send/recv inserted" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    var pr = try run(&g, .{ .mesh = .{ .tp = 2, .pp = 4 } }, a);
    defer pr.deinit();

    // 48 AllReduce (24 layers × 2 row-parallel ops) stays the same under PP
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.all_reduce, .tp));
    // PP send/recv: 3 stage boundaries × 2 (send + recv) = 6
    try std.testing.expectEqual(@as(usize, 3), pr.countBy(.send, .pp));
    try std.testing.expectEqual(@as(usize, 3), pr.countBy(.recv, .pp));
}

test "place_full: EP=8 on Mixtral → 2 All-to-All per layer" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();

    var pr = try run(&g, .{ .mesh = .{ .tp = 1, .ep = 8 } }, a);
    defer pr.deinit();
    // 32 layers × 2 (permute + combine) = 64 All-to-All
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_to_all, .ep));
}

test "place_full: TP=4 × EP=8 on Mixtral → both TP AllReduce and EP All-to-All" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();

    var pr = try run(&g, .{ .mesh = .{ .tp = 4, .ep = 8 } }, a);
    defer pr.deinit();

    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_to_all, .ep));
}

test "place_full: full 3D TP=2 × DP=2 × PP=2 on Qwen2.5-0.5B" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 2, .dp = 2, .pp = 2 };
    // Legal check: 14 heads must be divisible by TP=2 ✓, 24 layers by PP=2 ✓.
    try m.checkLegal(14, 2, 24, 0);

    var pr = try run(&g, .{ .mesh = m }, a);
    defer pr.deinit();

    try std.testing.expectEqual(@as(u32, 8), pr.mesh.worldSize());
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.send, .pp));
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.recv, .pp));
}

test "place_full: draft_tp < target_tp on spec decode" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    // Qwen2.5-0.5B has 14 heads and 2 kv_heads. TP=2 divides 14. draft_tp=1.
    const m = mesh_mod.Mesh{ .tp = 2, .draft_tp = 1 };
    try m.checkLegal(14, 2, 24, 0);
    try std.testing.expect(m.draft_tp < m.tp);

    var pr = try run(&g, .{ .mesh = m }, a);
    defer pr.deinit();

    // Target at TP=2: 48 AllReduce. Draft at draft_tp=1 runs on rank 0 only;
    // no collective. Since place_full models the target graph here, only the
    // target's 48 AllReduce show up.
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.all_reduce, .tp));
}

test "place_full: DeepSeek-V3 TP=8 × EP=8 on 61-layer MoE" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.deepseek_v3(), 1, 64);
    defer g.deinit();

    var pr = try run(&g, .{ .mesh = .{ .tp = 8, .ep = 8 } }, a);
    defer pr.deinit();

    try std.testing.expectEqual(@as(usize, 122), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 122), pr.countBy(.all_to_all, .ep));
}

test "place_full: legality rejects non-divisible TP" {
    const m = mesh_mod.Mesh{ .tp = 5 };
    try std.testing.expectError(error.HeadsNotDivisibleByTP, m.checkLegal(14, 2, 24, 0));
}
