// place.zig — Placement Lattice propagation (plan §III P2/P3).
//
// Implements Shape Type System 5-case placement traversal (104:99-163,
// 120:213-282) on the graph. Each Value gets a Placement annotation:
//   Replicated       — every rank holds the full tensor
//   Shard(dim, tp)   — split along `dim`, `tp` ranks each hold 1/tp
//   Partial(tp)      — each rank holds a partial sum; AllReduce resolves to Rep
//
// Placement Lattice meet (120:213-251):
//   meet(Rep, Rep)                = Rep
//   meet(Rep, Shard)              = Shard  (more specific wins)
//   meet(Shard(d₁), Shard(d₂))    = ⊥ if d₁ ≠ d₂  (conflict → AllGather needed)
//   meet(Partial, Rep)            = Rep via AllReduce
//
// 5-case propagation:
//   CONTRACTION column-parallel: Rep × Shard(-1, tp) → Shard(-1, tp)
//   CONTRACTION row-parallel:    Shard(-1, tp) × Shard(0, tp) → Partial(tp)
//   POINTWISE:                   requires input placements compatible; preserves
//   REDUCTION over shard dim:    → Partial; else preserves
//   PERMUTATION:                  tracks dim through permutation
//   DATADEP:                      forces Rep (gather/scatter need full info)
//
// This pass also emits the required_collectives[] manifest: a sorted list
// of (after_node, collective_kind, group) triples telling the host when to
// insert AllReduce / ReduceScatter / AllGather between per-layer vmfb
// invocations.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const tensor = @import("../tensor.zig");
const ops = @import("../ops.zig");
const permutation = @import("../permutation.zig");

pub const PlacementKind = enum { replicated, shard, partial };

pub const Placement = struct {
    kind: PlacementKind,
    shard_dim: i8 = -1, // -1 if not shard
    tp: u8 = 1,

    pub fn replicated() Placement {
        return .{ .kind = .replicated };
    }
    pub fn shard(dim: i8, tp: u8) Placement {
        return .{ .kind = .shard, .shard_dim = dim, .tp = tp };
    }
    pub fn partial(tp: u8) Placement {
        return .{ .kind = .partial, .tp = tp };
    }

    pub fn eql(a: Placement, b: Placement) bool {
        if (a.kind != b.kind) return false;
        return switch (a.kind) {
            .replicated => true,
            .shard => a.shard_dim == b.shard_dim and a.tp == b.tp,
            .partial => a.tp == b.tp,
        };
    }
};

pub const CollectiveKind = enum { all_reduce, reduce_scatter, all_gather, all_to_all };

pub const CollectiveInsertion = struct {
    /// Resolve Partial → Rep after this node's output.
    after_node: graph_mod.NodeId,
    kind: CollectiveKind,
    tp_group: u8,
    /// Module name hint for manifest (e.g., "o_proj", "expert_down").
    module_name: []const u8,
};

pub const PlaceResult = struct {
    /// value_placement[value_id] — one Placement per Value.
    value_placement: []Placement,
    collectives: std.ArrayList(CollectiveInsertion),
    allocator: std.mem.Allocator,
    tp_degree: u8,

    pub fn deinit(self: *PlaceResult) void {
        self.allocator.free(self.value_placement);
        self.collectives.deinit(self.allocator);
    }

    /// Count Partial values that weren't resolved by a collective (should be 0
    /// for a well-placed Graph — residual Partial leaks are a P3 bug).
    pub fn leakedPartials(self: *const PlaceResult) usize {
        var n: usize = 0;
        for (self.value_placement) |p| {
            if (p.kind == .partial) n += 1;
        }
        return n;
    }
};

/// Compile-time policy controlling which weights / ops shard under TP.
pub const PlacePolicy = struct {
    tp: u8 = 1,
    // Column-parallel weights (sharded along output dim): qkv_proj, gate_up,
    // router_gate, expert_gate_up, lm_head when sharded, token_embd.
    // Row-parallel weights (sharded along input dim): attn_output, ffn_down,
    // expert_down — these produce Partial and need AllReduce.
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

    // Decide per-value placement based on producer op + its input placements.
    if (policy.tp <= 1) {
        return .{
            .value_placement = vp,
            .collectives = collectives,
            .allocator = allocator,
            .tp_degree = policy.tp,
        };
    }

    // First pass: weight placements from symbol names (simple pattern match).
    for (g.weights.items) |wb| {
        const sym = wb.symbol;
        const kind = classifyWeight(sym);
        switch (kind) {
            .column_parallel => {
                // Weight sharded along output dim (last axis).
                vp[wb.value_id] = Placement.shard(-1, policy.tp);
            },
            .row_parallel => {
                // Weight sharded along input dim (first axis).
                vp[wb.value_id] = Placement.shard(0, policy.tp);
            },
            .none => {}, // leave replicated (norm gains, router_gate etc.)
        }
    }

    // Second pass: propagate to activations based on op math kind.
    for (g.nodes.items) |node| {
        const out_placement = try inferOutputPlacement(g, node, vp, policy.tp);

        // Single output ops get placed directly.
        if (node.outputs.len == 1) {
            vp[node.outputs[0]] = out_placement;
        } else {
            for (node.outputs) |oid| vp[oid] = out_placement;
        }

        // If the output is Partial, schedule an AllReduce to resolve it.
        if (out_placement.kind == .partial) {
            const module_name = moduleNameHint(node.op);
            try collectives.append(allocator, .{
                .after_node = node.id,
                .kind = .all_reduce,
                .tp_group = policy.tp,
                .module_name = module_name,
            });
            // After the collective, downstream sees Replicated.
            if (node.outputs.len == 1) {
                vp[node.outputs[0]] = Placement.replicated();
            }
        }
    }

    return .{
        .value_placement = vp,
        .collectives = collectives,
        .allocator = allocator,
        .tp_degree = policy.tp,
    };
}

const WeightKind = enum { column_parallel, row_parallel, none };

fn classifyWeight(symbol: []const u8) WeightKind {
    // Row-parallel (sharded on input dim): must be checked FIRST because
    // their names (e.g. "blk.0.attn_output.weight") contain the substring
    // "output.weight" that would otherwise match the column pattern.
    const row_patterns = [_][]const u8{
        "attn_output", "ffn_down", "expert_down",
    };
    for (row_patterns) |p| if (std.mem.indexOf(u8, symbol, p) != null) return .row_parallel;

    // Column-parallel (sharded on output dim): weight[in, out] split on out.
    const col_patterns = [_][]const u8{
        "attn_qkv",   "ffn_gate_up",   "expert_gate_up", "router_gate",
        "token_embd", "output.weight",
    };
    for (col_patterns) |p| if (std.mem.indexOf(u8, symbol, p) != null) return .column_parallel;
    return .none;
}

fn moduleNameHint(op: ops.Op) []const u8 {
    return switch (op) {
        .matmul, .batch_matmul => "o_proj_or_down",
        .attention, .flash_attention, .paged_attention => "attn",
        .expert_gemm => "expert_down",
        else => "",
    };
}

fn inferOutputPlacement(
    g: *const graph_mod.Graph,
    node: graph_mod.Node,
    vp: []Placement,
    tp: u8,
) !Placement {
    // Collect input placements.
    var in_placements_buf: [8]Placement = undefined;
    if (node.inputs.len > in_placements_buf.len) return Placement.replicated();
    for (node.inputs, 0..) |vid, i| in_placements_buf[i] = vp[vid];
    const in_p = in_placements_buf[0..node.inputs.len];

    return switch (node.op.mathKind()) {
        .contraction => contractionRule(node.op, in_p, tp),
        .pointwise => pointwiseRule(in_p),
        .reduction => reductionRule(in_p),
        .permutation => permutationRule(
            node.op,
            node.attrs,
            if (node.inputs.len > 0) g.getValue(node.inputs[0]).ty else null,
            in_p,
        ),
        .datadep => Placement.replicated(), // gather/scatter/router_topk force Rep
        .fused => fusedRule(node.op, in_p, tp),
    };
}

fn contractionRule(op: ops.Op, in_p: []const Placement, tp: u8) Placement {
    if (in_p.len < 2) return Placement.replicated();
    const X = in_p[0];
    const W = in_p[1];
    // Column-parallel weight: X Rep × W Shard(-1) → output Shard(-1)
    if (W.kind == .shard and W.shard_dim == -1) {
        return Placement.shard(-1, W.tp);
    }
    // Row-parallel weight: X Shard(-1) × W Shard(0) → output Partial
    if (W.kind == .shard and W.shard_dim == 0) {
        return Placement.partial(W.tp);
    }
    _ = op;
    _ = tp;
    return X; // both Rep → Rep
}

fn pointwiseRule(in_p: []const Placement) Placement {
    if (in_p.len == 0) return Placement.replicated();
    // Take first input's placement; compatibility is checked separately.
    return in_p[0];
}

fn reductionRule(in_p: []const Placement) Placement {
    if (in_p.len == 0) return Placement.replicated();
    const t = in_p[0];
    // If reducing over a shard dim, output is Partial. Conservative: assume
    // rms_norm / layer_norm / softmax reduce over last axis; if last axis is
    // sharded, partial. Otherwise preserved.
    if (t.kind == .shard and t.shard_dim == -1) return Placement.partial(t.tp);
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
        return Placement.shard(mapShardDimThroughTranspose(attrs, input_ty.?.shape.rank, t.shard_dim), t.tp);
    }
    return t;
}

fn fusedRule(op: ops.Op, in_p: []const Placement, tp: u8) Placement {
    // qkv_proj_fused: X Rep × W Shard(-1) → Shard(-1)
    // gate_up_fused: same
    // attention (fused): Shard input → Shard(-1) output (head-parallel)
    // swiglu: preserves
    // rms_norm_matmul_fused: matmul rule
    if (in_p.len >= 2 and in_p[1].kind == .shard and in_p[1].shard_dim == -1) {
        return Placement.shard(-1, in_p[1].tp);
    }
    if (op == .attention or op == .flash_attention or op == .paged_attention) {
        if (in_p.len > 0 and in_p[0].kind == .shard) {
            return in_p[0];
        }
    }
    if (op == .expert_gemm) {
        // Experts can be sharded across devices (expert parallelism).
        // For now treat same as contraction: if weight is col-parallel, output sharded.
        if (in_p.len >= 2 and in_p[1].kind == .shard) {
            return in_p[1];
        }
    }
    _ = tp;
    return if (in_p.len > 0) in_p[0] else Placement.replicated();
}

test "place: TP=1 is all Replicated" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    var pr = try run(&g, .{ .tp = 1 }, a);
    defer pr.deinit();
    for (pr.value_placement) |p| try std.testing.expectEqual(PlacementKind.replicated, p.kind);
    try std.testing.expectEqual(@as(usize, 0), pr.collectives.items.len);
}

test "place: TP=2 Qwen2.5-0.5B produces ~48 AllReduce (24 layers × 2)" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    var pr = try run(&g, .{ .tp = 2 }, a);
    defer pr.deinit();

    // Per layer: one AllReduce after o_proj + one after down_proj = 2.
    // 24 layers × 2 = 48 AllReduces expected.
    try std.testing.expectEqual(@as(usize, 48), pr.collectives.items.len);
    for (pr.collectives.items) |c| {
        try std.testing.expectEqual(CollectiveKind.all_reduce, c.kind);
        try std.testing.expectEqual(@as(u8, 2), c.tp_group);
    }

    // No leaked Partials after collectives.
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());
}

test "place: TP=4 Mixtral-8x7B produces AllReduce per layer" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();
    var pr = try run(&g, .{ .tp = 4 }, a);
    defer pr.deinit();

    // Per layer: 1 AllReduce after attn o_proj + 1 after expert_down (router
    // combine is datadep, not row-parallel).
    // 32 layers × 2 = 64 AllReduces.
    try std.testing.expectEqual(@as(usize, 64), pr.collectives.items.len);
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());
}

test "place: attention column-parallel weights produce sharded activations" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    var pr = try run(&g, .{ .tp = 2 }, a);
    defer pr.deinit();

    // Count Shard placements — should be > 0 (qkv_proj_fused outputs, etc.)
    var n_shards: usize = 0;
    for (pr.value_placement) |p| {
        if (p.kind == .shard) n_shards += 1;
    }
    try std.testing.expect(n_shards > 0);
}
