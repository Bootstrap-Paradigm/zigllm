// adapter.zig — Natural transformation on Category of Pipelines.
//
// LoRA / QLoRA / prefix-tune are graph rewrites that factor through a small
// ΔW perturbation without touching the base-model weights:
//
//   MatMul(W)  ↦  MatMul(W) + MatMul(B) · MatMul(A)        (LoRA)
//   MatMul(W)  ↦  MatMul(dequant(W)) + MatMul(B)·MatMul(A) (QLoRA — dequant stays as one op in IR)
//   Embed(X)   ↦  [prefix ; Embed(X)]                      (prefix-tune; KV concat, see prefix/prefix.zig)
//
// Plan §III P4 says adapter is a natural transformation `Id ⇒ α_a`: the base
// model is the initial object; adapters compose via diagonal sum when their
// parameter sets are disjoint (α_{a₁⊕a₂} = α_{a₁} ∘ α_{a₂}).
//
// Runtime adapter swap: the graph holds rank-r slot Values for A and B; runtime
// binds different weight tensors without rebuilding the graph. Hot-swap = pointer
// store on the binding map.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const tensor = @import("../tensor.zig");
const ops = @import("../ops.zig");

pub const AdapterKind = enum {
    lora,
    qlora,
    dora,
    prefix_tune,
};

pub const LoraSpec = struct {
    kind: AdapterKind = .lora,
    rank: u32, // typical 8-64 for fine-tuning
    alpha: f32 = 16.0,
    /// Pattern that selects which MatMul nodes get adapted. Nonempty substring
    /// match on weight symbol. Empty → all matmul nodes.
    target_pattern: []const u8 = "",
    /// Prefix for adapter-weight symbol names: "<prefix>/<base_symbol>.lora_A/B".
    adapter_name: []const u8 = "lora_adapter",

    pub fn scale(self: LoraSpec) f32 {
        return self.alpha / @as(f32, @floatFromInt(self.rank));
    }
};

pub const ApplyReport = struct {
    matmul_nodes_touched: u32,
    nodes_added: u32,
    weights_added: u32,
    adapter_name: []const u8,
    rank: u32,
};

/// Apply a LoRA-family spec to the graph in place. Returns how many MatMul
/// nodes were rewritten. Idempotent by adapter_name — a second apply with
/// the same name is a no-op (detected by presence of adapter weight symbols).
pub fn applyLora(
    g: *graph_mod.Graph,
    spec: LoraSpec,
) !ApplyReport {
    const a = g.allocator();
    var report = ApplyReport{
        .matmul_nodes_touched = 0,
        .nodes_added = 0,
        .weights_added = 0,
        .adapter_name = spec.adapter_name,
        .rank = spec.rank,
    };

    // Idempotent guard: if any weight symbol already starts with our adapter name, bail.
    for (g.weights.items) |wb| {
        if (std.mem.startsWith(u8, wb.symbol, spec.adapter_name)) return report;
    }

    // Snapshot the current node list — we'll mutate the graph in the loop.
    const original_node_count = g.nodes.items.len;

    var i: usize = 0;
    while (i < original_node_count) : (i += 1) {
        const node = g.nodes.items[i];
        if (node.op != .matmul) continue;
        if (node.inputs.len < 2) continue;

        // Base weight is input[1]; must be a weight-storage Value.
        const w_val = g.getValue(node.inputs[1]);
        if (w_val.ty.storage != .weight) continue;

        // Filter by target_pattern on the bound symbol.
        const sym = findSymbol(g, node.inputs[1]) orelse continue;
        if (spec.target_pattern.len > 0 and std.mem.indexOf(u8, sym, spec.target_pattern) == null) continue;

        // Weight is [K, N]; LoRA A is [K, r], LoRA B is [r, N].
        if (w_val.ty.shape.rank != 2) continue;
        const K = w_val.ty.shape.dims[0];
        const N = w_val.ty.shape.dims[1];
        const r: i64 = @intCast(spec.rank);

        // Add A weight [K, r] and B weight [r, N]
        const a_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ K, r }), w_val.ty.dtype, .weight);
        const b_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ r, N }), w_val.ty.dtype, .weight);
        const a_name = try std.fmt.allocPrint(a, "@{s}/{s}.lora_A", .{ spec.adapter_name, sym });
        const b_name = try std.fmt.allocPrint(a, "@{s}/{s}.lora_B", .{ spec.adapter_name, sym });
        const a_val = try g.addValue(a_ty, graph_mod.NONE, a_name);
        const b_val = try g.addValue(b_ty, graph_mod.NONE, b_name);

        const a_sym = try std.fmt.allocPrint(a, "{s}/{s}.lora_A", .{ spec.adapter_name, sym });
        const b_sym = try std.fmt.allocPrint(a, "{s}/{s}.lora_B", .{ spec.adapter_name, sym });
        try g.bindWeight(a_sym, a_val);
        try g.bindWeight(b_sym, b_val);

        // Insert after the original matmul node:
        //   low = matmul(x, A)    # [..., r]
        //   hi  = matmul(low, B)  # [..., N]
        //   out' = add(orig_out, hi × scale)  # we use plain add; scale is applied in hi via attrs
        // For the IR we keep it simple: emit MatMul×2 + Add.
        const x_val = node.inputs[0];
        const x_shape = g.getValue(x_val).ty.shape;

        // low: [..., K] × [K, r] → [..., r]
        var low_dims: [6]i64 = x_shape.dims;
        low_dims[x_shape.rank - 1] = r;
        const low_ty = tensor.TensorType.init(
            tensor.Shape{ .dims = low_dims, .rank = x_shape.rank },
            w_val.ty.dtype,
            .activation,
        );
        const low_node = try g.addNode(
            .matmul,
            .{},
            &[_]graph_mod.ValueId{ x_val, a_val },
            &[_]tensor.TensorType{low_ty},
        );

        // hi: [..., r] × [r, N] → [..., N]
        const hi_ty = tensor.TensorType.init(
            tensor.Shape{ .dims = blk: {
                var d = low_dims;
                d[x_shape.rank - 1] = N;
                break :blk d;
            }, .rank = x_shape.rank },
            w_val.ty.dtype,
            .activation,
        );
        const hi_node = try g.addNode(
            .matmul,
            .{},
            &[_]graph_mod.ValueId{ g.getNode(low_node).outputs[0], b_val },
            &[_]tensor.TensorType{hi_ty},
        );

        // out' = original_out + hi (scale applied inline by runtime when loading B weight)
        const orig_out = node.outputs[0];
        const add_node = try g.addNode(
            .add,
            .{},
            &[_]graph_mod.ValueId{ orig_out, g.getNode(hi_node).outputs[0] },
            &[_]tensor.TensorType{hi_ty},
        );
        _ = add_node;

        report.matmul_nodes_touched += 1;
        report.nodes_added += 3; // matmul_low + matmul_hi + add
        report.weights_added += 2;
    }

    return report;
}

fn findSymbol(g: *const graph_mod.Graph, value_id: graph_mod.ValueId) ?[]const u8 {
    for (g.weights.items) |wb| {
        if (wb.value_id == value_id) return wb.symbol;
    }
    return null;
}

// ============================================================
// Tests
// ============================================================

test "adapter: apply LoRA to a tiny matmul graph adds rank-r slots" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t_w = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 2048 }), .f16, .weight);
    const t_out = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2048 }), .f16, .activation);
    const x = try g.addValue(t_in, graph_mod.NONE, "%in");
    const w = try g.addValue(t_w, graph_mod.NONE, "@attn_qkv");
    try g.bindWeight("blk.0.attn_qkv.weight", w);
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, w }, &[_]tensor.TensorType{t_out});

    const rep = try applyLora(&g, .{ .rank = 8, .target_pattern = "attn_qkv" });
    try std.testing.expectEqual(@as(u32, 1), rep.matmul_nodes_touched);
    try std.testing.expectEqual(@as(u32, 3), rep.nodes_added); // matmul_low + matmul_hi + add
    try std.testing.expectEqual(@as(u32, 2), rep.weights_added); // A + B

    // Graph now has 4 nodes (orig matmul + 2 matmul + add) and 2 extra weights.
    try std.testing.expectEqual(@as(usize, 4), g.nodeCount());
    try std.testing.expectEqual(@as(usize, 3), g.weights.items.len); // orig + A + B
}

test "adapter: idempotent — applying twice is a no-op" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t_w = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 2048 }), .f16, .weight);
    const t_out = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2048 }), .f16, .activation);
    const x = try g.addValue(t_in, graph_mod.NONE, "%in");
    const w = try g.addValue(t_w, graph_mod.NONE, "@attn_qkv");
    try g.bindWeight("blk.0.attn_qkv.weight", w);
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, w }, &[_]tensor.TensorType{t_out});

    const rep1 = try applyLora(&g, .{ .rank = 8, .target_pattern = "attn_qkv" });
    const rep2 = try applyLora(&g, .{ .rank = 8, .target_pattern = "attn_qkv" });
    try std.testing.expectEqual(@as(u32, 1), rep1.matmul_nodes_touched);
    try std.testing.expectEqual(@as(u32, 0), rep2.matmul_nodes_touched); // no-op
}

test "adapter: target_pattern filters which MatMuls get adapted" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    // Qwen2.5-0.5B has 24 layers. attn_qkv appears once per layer → 24 matmuls.
    // But note: the qkv path is through qkv_proj_fused (fused op), NOT matmul.
    // LoRA on `attn_qkv` → 0 matmuls touched (it's already fused).
    const rep = try applyLora(&g, .{ .rank = 8, .target_pattern = "attn_qkv" });
    try std.testing.expectEqual(@as(u32, 0), rep.matmul_nodes_touched);

    // BUT `attn_output` IS a plain matmul per layer → 24 touched.
    const rep2 = try applyLora(&g, .{ .rank = 8, .target_pattern = "attn_output", .adapter_name = "lora_out" });
    try std.testing.expectEqual(@as(u32, 24), rep2.matmul_nodes_touched);
    try std.testing.expectEqual(@as(u32, 48), rep2.weights_added);
}

test "adapter: applyLora with empty pattern hits ALL matmul nodes" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    // Per layer plain matmul count: attn_output + ffn_down = 2. Plus lm_head = 1.
    // Total: 2 × 24 + 1 = 49.
    const rep = try applyLora(&g, .{ .rank = 8, .adapter_name = "lora_all" });
    try std.testing.expectEqual(@as(u32, 49), rep.matmul_nodes_touched);
}

test "adapter: rank-r slot tensors have correct shape" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 128, 512 }), .f16, .activation);
    const t_w = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 2048 }), .f16, .weight);
    const t_out = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 128, 2048 }), .f16, .activation);
    const x = try g.addValue(t_in, graph_mod.NONE, "%in");
    const w = try g.addValue(t_w, graph_mod.NONE, "@ffn_down");
    try g.bindWeight("blk.0.ffn_down.weight", w);
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, w }, &[_]tensor.TensorType{t_out});

    const RANK: u32 = 16;
    const rep = try applyLora(&g, .{ .rank = RANK });
    _ = rep;

    // Find the A and B weight bindings and check shapes.
    var a_found = false;
    var b_found = false;
    for (g.weights.items) |wb| {
        if (std.mem.indexOf(u8, wb.symbol, "lora_A") != null) {
            const t = g.getValue(wb.value_id).ty;
            try std.testing.expectEqual(@as(u8, 2), t.shape.rank);
            try std.testing.expectEqual(@as(i64, 512), t.shape.dims[0]);
            try std.testing.expectEqual(@as(i64, @intCast(RANK)), t.shape.dims[1]);
            a_found = true;
        }
        if (std.mem.indexOf(u8, wb.symbol, "lora_B") != null) {
            const t = g.getValue(wb.value_id).ty;
            try std.testing.expectEqual(@as(u8, 2), t.shape.rank);
            try std.testing.expectEqual(@as(i64, @intCast(RANK)), t.shape.dims[0]);
            try std.testing.expectEqual(@as(i64, 2048), t.shape.dims[1]);
            b_found = true;
        }
    }
    try std.testing.expect(a_found);
    try std.testing.expect(b_found);
}

test "adapter: LoRA.scale returns alpha / rank" {
    const s1 = LoraSpec{ .rank = 8, .alpha = 16 };
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), s1.scale(), 0.001);
    const s2 = LoraSpec{ .rank = 64, .alpha = 16 };
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), s2.scale(), 0.001);
}

test "adapter: verify pass after LoRA application keeps graph sound" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const verify = @import("verify.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    _ = try applyLora(&g, .{ .rank = 8, .target_pattern = "ffn_down" });

    var rep = try verify.run(&g, a);
    defer rep.deinit();
    if (!rep.ok) {
        for (rep.findings.items) |f| {
            std.debug.print("\n  adapter verify fail: node={d} op={s} kind={s}: {s}\n", .{ f.node_id, f.op.name(), @tagName(f.kind), f.message });
        }
    }
    try std.testing.expect(rep.ok);
}

test "adapter: place_full with TP=2 + LoRA → AllReduce count stays sane" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const place_full = @import("place_full.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    var pr_before = try place_full.run(&g, .{ .mesh = .{ .tp = 2 } }, a);
    defer pr_before.deinit();
    const ar_before = pr_before.countBy(.all_reduce, .tp);

    _ = try applyLora(&g, .{ .rank = 8, .target_pattern = "ffn_down" });

    var pr_after = try place_full.run(&g, .{ .mesh = .{ .tp = 2 } }, a);
    defer pr_after.deinit();
    const ar_after = pr_after.countBy(.all_reduce, .tp);

    // LoRA adds matmul_A (small) + matmul_B (small) + add per touched node.
    // Neither A nor B is row-parallel (their weights aren't classified), so
    // they shouldn't emit extra AllReduce. AR count stays equal.
    try std.testing.expectEqual(ar_before, ar_after);
}
