// moe.zig — MoE transformer template (Mixtral, DeepSeek-V3, Qwen2-MoE).
//
// Shares the attention block with dense_gqa; replaces the FFN block with the
// 10-step bounded MoE contract (`73_moe_contract_spike`):
//   rms_norm → router_gate → router_topk → router_permute → expert_gemm
//   → swiglu → expert_down → router_combine → residual
//
// All router-stage ops are marked .nondeterministic in ops.zig so eqsat
// cannot rewrite across them (EffectBoundary contract).

const std = @import("std");
const tensor = @import("../../ir/tensor.zig");
const ops = @import("../../ir/ops.zig");
const graph_mod = @import("../../ir/graph.zig");

pub const MoeConfig = struct {
    arch: []const u8,
    hidden_size: u32,
    num_layers: u32,
    num_attention_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,

    // MoE FFN
    num_experts: u32,
    top_k: u32,
    expert_intermediate_size: u32,
    capacity_factor: f32 = 1.25,
    shared_expert_intermediate_size: u32 = 0, // DeepSeek V3 has shared dense expert

    rope_theta: f32 = 10000.0,
    rms_norm_eps: f32 = 1e-6,
    weight_dtype: tensor.DType = .f16,
    activation_dtype: tensor.DType = .f16,

    pub fn qkvFusedDim(self: MoeConfig) u32 {
        return self.num_attention_heads * self.head_dim + 2 * self.num_kv_heads * self.head_dim;
    }

    pub fn logicalProgramId(self: MoeConfig, allocator: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(allocator, "{s}_h{d}_l{d}_e{d}_k{d}_ei{d}_v1", .{
            self.arch, self.hidden_size, self.num_layers, self.num_experts, self.top_k, self.expert_intermediate_size,
        });
    }
};

pub fn build(
    allocator: std.mem.Allocator,
    cfg: MoeConfig,
    batch: i64,
    seq: i64,
) !graph_mod.Graph {
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();

    const lpi = try cfg.logicalProgramId(g.allocator());
    try g.setLogicalProgramId(lpi);

    const hidden: i64 = @intCast(cfg.hidden_size);
    const act = cfg.activation_dtype;
    const w_dt = cfg.weight_dtype;

    const ids_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ batch, seq }), .i32, .activation);
    const ids = try g.addValue(ids_ty, graph_mod.NONE, "%input_ids");

    const embed_w_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ @intCast(cfg.vocab_size), hidden }),
        w_dt,
        .weight,
    );
    const embed_w = try g.addValue(embed_w_ty, graph_mod.NONE, "@embed_tokens");
    try g.bindWeight("token_embd.weight", embed_w);

    const hidden_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, hidden }),
        act,
        .activation,
    );
    const embed_node = try g.addNode(
        .embedding,
        .{},
        &[_]graph_mod.ValueId{ ids, embed_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    var h = g.getNode(embed_node).outputs[0];
    g.entry = embed_node;

    var layer: u32 = 0;
    while (layer < cfg.num_layers) : (layer += 1) {
        h = try buildLayer(&g, cfg, h, layer, batch, seq);
    }

    // Final norm + lm_head
    const final_norm_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{hidden}), w_dt, .weight),
        graph_mod.NONE,
        "@output_norm",
    );
    try g.bindWeight("output_norm.weight", final_norm_w);
    const final_norm_node = try g.addNode(
        .rms_norm,
        .{ .eps = cfg.rms_norm_eps },
        &[_]graph_mod.ValueId{ h, final_norm_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    h = g.getNode(final_norm_node).outputs[0];

    const lm_head_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ hidden, @intCast(cfg.vocab_size) }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        "@output",
    );
    try g.bindWeight("output.weight", lm_head_w);
    const logits_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.vocab_size) }),
        act,
        .activation,
    );
    const lm_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ h, lm_head_w },
        &[_]tensor.TensorType{logits_ty},
    );
    try g.markOutput(g.getNode(lm_node).outputs[0]);
    return g;
}

fn buildLayer(
    g: *graph_mod.Graph,
    cfg: MoeConfig,
    h_in: graph_mod.ValueId,
    layer: u32,
    batch: i64,
    seq: i64,
) !graph_mod.ValueId {
    const a = g.allocator();
    const hidden: i64 = @intCast(cfg.hidden_size);
    const act = cfg.activation_dtype;
    const w_dt = cfg.weight_dtype;
    const hidden_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, hidden }),
        act,
        .activation,
    );

    // ----- Attention block (same as dense_gqa) -----
    const attn_norm_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{hidden}), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_norm", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{layer}), attn_norm_w);
    const attn_norm_node = try g.addNode(
        .rms_norm,
        .{ .eps = cfg.rms_norm_eps },
        &[_]graph_mod.ValueId{ h_in, attn_norm_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const attn_norm_out = g.getNode(attn_norm_node).outputs[0];

    const qkv_dim: i64 = @intCast(cfg.qkvFusedDim());
    const qkv_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ hidden, qkv_dim }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_qkv", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_qkv.weight", .{layer}), qkv_w);
    const qkv_out_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, qkv_dim }),
        act,
        .activation,
    );
    const qkv_node = try g.addNode(
        .qkv_proj_fused,
        .{ .n_heads = cfg.num_attention_heads, .n_kv_heads = cfg.num_kv_heads, .head_dim = cfg.head_dim },
        &[_]graph_mod.ValueId{ attn_norm_out, qkv_w },
        &[_]tensor.TensorType{qkv_out_ty},
    );
    const rope_node = try g.addNode(
        .rope,
        .{ .rope_base = cfg.rope_theta },
        &[_]graph_mod.ValueId{g.getNode(qkv_node).outputs[0]},
        &[_]tensor.TensorType{qkv_out_ty},
    );
    const attn_out_width: i64 = @intCast(cfg.num_attention_heads * cfg.head_dim);
    const attn_out_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, attn_out_width }),
        act,
        .activation,
    );
    const attn_node = try g.addNode(
        .attention,
        .{ .n_heads = cfg.num_attention_heads, .n_kv_heads = cfg.num_kv_heads, .head_dim = cfg.head_dim, .causal = true },
        &[_]graph_mod.ValueId{g.getNode(rope_node).outputs[0]},
        &[_]tensor.TensorType{attn_out_ty},
    );
    const o_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ attn_out_width, hidden }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_output", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{layer}), o_w);
    const o_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(attn_node).outputs[0], o_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const res1_node = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ h_in, g.getNode(o_node).outputs[0] },
        &[_]tensor.TensorType{hidden_ty},
    );
    const res1_out = g.getNode(res1_node).outputs[0];

    // ----- MoE FFN block -----
    const ffn_norm_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{hidden}), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_ffn_norm", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{layer}), ffn_norm_w);
    const ffn_norm_node = try g.addNode(
        .rms_norm,
        .{ .eps = cfg.rms_norm_eps },
        &[_]graph_mod.ValueId{ res1_out, ffn_norm_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const ffn_norm_out = g.getNode(ffn_norm_node).outputs[0];

    // 1. router_gate: hidden → logits [B,S,E]
    const router_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ hidden, @intCast(cfg.num_experts) }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_ffn_gate_inp", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.ffn_gate_inp.weight", .{layer}), router_w);
    const router_logits_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.num_experts) }),
        act,
        .activation,
    );
    const router_node = try g.addNode(
        .router_gate,
        .{ .num_experts = cfg.num_experts },
        &[_]graph_mod.ValueId{ ffn_norm_out, router_w },
        &[_]tensor.TensorType{router_logits_ty},
    );

    // 2. router_topk: logits → top_k indices [B,S,k]
    const topk_idx_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.top_k) }),
        .i32,
        .activation,
    );
    const topk_node = try g.addNode(
        .router_topk,
        .{ .top_k = cfg.top_k, .num_experts = cfg.num_experts, .router_sorted = true },
        &[_]graph_mod.ValueId{g.getNode(router_node).outputs[0]},
        &[_]tensor.TensorType{topk_idx_ty},
    );

    // 3. router_permute: (hidden, topk_idx) → [E, capacity, H]
    const tokens: i64 = batch * seq;
    const e_i: i64 = @intCast(cfg.num_experts);
    const k_i: i64 = @intCast(cfg.top_k);
    const capacity: i64 = @intFromFloat(
        @as(f32, @floatFromInt(tokens * k_i)) / @as(f32, @floatFromInt(e_i)) * cfg.capacity_factor,
    );
    const permute_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ e_i, capacity, hidden }),
        act,
        .activation,
    );
    const permute_node = try g.addNode(
        .router_permute,
        .{ .num_experts = cfg.num_experts, .top_k = cfg.top_k, .capacity_factor = cfg.capacity_factor },
        &[_]graph_mod.ValueId{ ffn_norm_out, g.getNode(topk_node).outputs[0] },
        &[_]tensor.TensorType{permute_ty},
    );

    // 4. expert_gemm (gate_up fused across experts): [E, capacity, H] × [E, H, 2I] → [E, capacity, 2I]
    const expert_gate_up_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ e_i, hidden, 2 * @as(i64, @intCast(cfg.expert_intermediate_size)) }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_expert_gate_up", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.expert_gate_up.weight", .{layer}), expert_gate_up_w);
    const expert_gate_up_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ e_i, capacity, 2 * @as(i64, @intCast(cfg.expert_intermediate_size)) }),
        act,
        .activation,
    );
    const expert_gate_up_node = try g.addNode(
        .expert_gemm,
        .{
            .num_experts = cfg.num_experts,
            .expert_intermediate_size = 2 * cfg.expert_intermediate_size,
        },
        &[_]graph_mod.ValueId{ g.getNode(permute_node).outputs[0], expert_gate_up_w },
        &[_]tensor.TensorType{expert_gate_up_ty},
    );

    // 5. swiglu → [E, capacity, I]
    const swiglu_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ e_i, capacity, @intCast(cfg.expert_intermediate_size) }),
        act,
        .activation,
    );
    const swiglu_node = try g.addNode(
        .swiglu,
        .{},
        &[_]graph_mod.ValueId{g.getNode(expert_gate_up_node).outputs[0]},
        &[_]tensor.TensorType{swiglu_ty},
    );

    // 6. expert_gemm down: [E, capacity, I] × [E, I, H] → [E, capacity, H]
    const expert_down_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ e_i, @intCast(cfg.expert_intermediate_size), hidden }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_expert_down", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.expert_down.weight", .{layer}), expert_down_w);
    const expert_down_node = try g.addNode(
        .expert_gemm,
        .{ .num_experts = cfg.num_experts, .expert_intermediate_size = cfg.hidden_size },
        &[_]graph_mod.ValueId{ g.getNode(swiglu_node).outputs[0], expert_down_w },
        &[_]tensor.TensorType{permute_ty},
    );

    // 7. router_combine: (expert_output, hidden) → [B,S,H]
    const combine_node = try g.addNode(
        .router_combine,
        .{ .num_experts = cfg.num_experts, .top_k = cfg.top_k },
        &[_]graph_mod.ValueId{ g.getNode(expert_down_node).outputs[0], ffn_norm_out },
        &[_]tensor.TensorType{hidden_ty},
    );

    // 8. residual add
    const res2_node = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ res1_out, g.getNode(combine_node).outputs[0] },
        &[_]tensor.TensorType{hidden_ty},
    );
    return g.getNode(res2_node).outputs[0];
}

/// Preset: Mixtral-8x7B (32 layers, 8 experts, top-2).
pub fn mixtral_8x7b() MoeConfig {
    return .{
        .arch = "mixtral",
        .hidden_size = 4096,
        .num_layers = 32,
        .num_attention_heads = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .num_experts = 8,
        .top_k = 2,
        .expert_intermediate_size = 14336,
        .rope_theta = 1000000.0,
    };
}

/// Preset: Qwen2-MoE-57B-A14B (28 layers, 64 experts, top-8).
pub fn qwen2_moe_57b_a14b() MoeConfig {
    return .{
        .arch = "qwen2moe",
        .hidden_size = 3584,
        .num_layers = 28,
        .num_attention_heads = 28,
        .num_kv_heads = 4,
        .head_dim = 128,
        .vocab_size = 151936,
        .num_experts = 64,
        .top_k = 8,
        .expert_intermediate_size = 2560,
        .shared_expert_intermediate_size = 20480,
        .rope_theta = 1000000.0,
    };
}

/// Preset: DeepSeek-V3 (61 layers, 256 experts top-8 + shared expert).
pub fn deepseek_v3() MoeConfig {
    return .{
        .arch = "deepseek_v3",
        .hidden_size = 7168,
        .num_layers = 61,
        .num_attention_heads = 128,
        .num_kv_heads = 128,
        .head_dim = 128,
        .vocab_size = 129280,
        .num_experts = 256,
        .top_k = 8,
        .expert_intermediate_size = 2048,
        .shared_expert_intermediate_size = 18432,
        .rope_theta = 10000.0,
    };
}

test "moe: Mixtral-8x7B builds" {
    const a = std.testing.allocator;
    var g = try build(a, mixtral_8x7b(), 1, 128);
    defer g.deinit();

    // Per layer: 1 rms + 4 attn (qkv, rope, attn, o_proj) + 1 res + 1 rms +
    //            7 MoE (router_gate, topk, permute, expert_gemm×2, swiglu, combine) + 1 res = 15
    // Total: 1 embed + 32×15 + 1 final_norm + 1 lm_head = 483
    try std.testing.expectEqual(@as(usize, 483), g.nodeCount());
    try std.testing.expect(std.mem.indexOf(u8, g.logical_program_id, "mixtral_h4096_l32_e8_k2") != null);
}

test "moe: DeepSeek-V3 builds with 256 experts" {
    const a = std.testing.allocator;
    var g = try build(a, deepseek_v3(), 1, 64);
    defer g.deinit();

    try std.testing.expect(g.nodeCount() > 900); // 61 layers × 15 + boilerplate
    try std.testing.expect(std.mem.indexOf(u8, g.logical_program_id, "deepseek_v3") != null);
    try std.testing.expect(std.mem.indexOf(u8, g.logical_program_id, "e256_k8") != null);
}

test "moe: effect kinds include nondeterministic router" {
    const a = std.testing.allocator;
    var g = try build(a, mixtral_8x7b(), 1, 128);
    defer g.deinit();

    var found_nondet = false;
    for (g.nodes.items) |node| {
        if (node.op == .router_topk and node.op.effect() == .nondeterministic) {
            found_nondet = true;
            break;
        }
    }
    try std.testing.expect(found_nondet);
}
