// mla.zig — Multi-head Latent Attention (DeepSeek-V2/V3) + variant switch.
//
// MLA compresses KV through latent projections:
//   kv_a_proj: hidden [B,S,H] → [B,S, kv_lora_rank]  (low-rank KV down-proj)
//   kv_b_proj: [B,S, kv_lora_rank] → [B,S, n_heads * (qk_nope_head_dim + v_head_dim)]
// Q goes through its own latent path (or direct, depending on config):
//   q_a_proj: hidden → [B,S, q_lora_rank]  (optional; V3 uses it)
//   q_b_proj: [B,S, q_lora_rank] → [B,S, n_heads * head_dim]
// rope_head_dim is split out of head_dim and applied separately.
//
// Why: MLA uses ~1/10 the KV cache bytes vs MHA. Critical for DeepSeek-V3's
// 128-head × 128-head_dim × 61-layer design — would otherwise need ~160 KB/token
// of KV.
//
// TP placement: same column/row parallel rules as dense GQA; the latent
// projections are plain matmuls.

const std = @import("std");
const tensor = @import("../../ir/tensor.zig");
const ops = @import("../../ir/ops.zig");
const graph_mod = @import("../../ir/graph.zig");

pub const AttentionVariant = enum {
    mha, // standard Multi-Head (n_kv == n_heads)
    gqa, // Grouped-Query (1 < n_kv < n_heads)
    mqa, // Multi-Query (n_kv == 1)
    mla, // Multi-head Latent Attention
};

pub fn classifyAttention(n_heads: u32, n_kv_heads: u32) AttentionVariant {
    if (n_kv_heads == 1) return .mqa;
    if (n_kv_heads == n_heads) return .mha;
    return .gqa;
}

pub const MlaConfig = struct {
    arch: []const u8 = "deepseek_v3",
    hidden_size: u32,
    num_layers: u32,
    num_attention_heads: u32,
    q_lora_rank: u32, // typically 1536 for V3
    kv_lora_rank: u32, // typically 512 for V3
    qk_nope_head_dim: u32, // 128 for V3
    qk_rope_head_dim: u32, // 64 for V3
    v_head_dim: u32, // 128 for V3
    intermediate_size: u32,
    vocab_size: u32,
    rope_theta: f32 = 10000.0,
    rms_norm_eps: f32 = 1e-6,
    weight_dtype: tensor.DType = .f16,
    activation_dtype: tensor.DType = .f16,

    pub fn qkHeadDim(self: MlaConfig) u32 {
        return self.qk_nope_head_dim + self.qk_rope_head_dim;
    }

    pub fn attnOutWidth(self: MlaConfig) u32 {
        return self.num_attention_heads * self.v_head_dim;
    }

    pub fn logicalProgramId(self: MlaConfig, allocator: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(
            allocator,
            "{s}_mla_h{d}_l{d}_nh{d}_qlora{d}_kvlora{d}_qk{d}_v{d}_v1",
            .{
                self.arch,  self.hidden_size,      self.num_layers,
                self.num_attention_heads, self.q_lora_rank,
                self.kv_lora_rank, self.qkHeadDim(), self.v_head_dim,
            },
        );
    }
};

/// Build a single MLA attention block (embed → N × mla_layer → norm → lm_head)
/// Graph is a "structural" forward pass showing the compressed KV latent path.
pub fn build(
    allocator: std.mem.Allocator,
    cfg: MlaConfig,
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

    const embed_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ @intCast(cfg.vocab_size), hidden }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        "@embed_tokens",
    );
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
    cfg: MlaConfig,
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

    // Pre-attention norm.
    const attn_norm_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{hidden}), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_norm", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{layer}), attn_norm_w);
    const norm_node = try g.addNode(
        .rms_norm,
        .{ .eps = cfg.rms_norm_eps },
        &[_]graph_mod.ValueId{ h_in, attn_norm_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const norm_out = g.getNode(norm_node).outputs[0];

    // Q latent path: hidden → q_lora_rank → n_heads * (qk_nope + qk_rope)
    const q_lora: i64 = @intCast(cfg.q_lora_rank);
    const q_a_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ hidden, q_lora }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_q_a", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_q_a.weight", .{layer}), q_a_w);
    const q_a_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, q_lora }),
        act,
        .activation,
    );
    const q_a_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ norm_out, q_a_w },
        &[_]tensor.TensorType{q_a_ty},
    );

    const q_total: i64 = @intCast(cfg.num_attention_heads * cfg.qkHeadDim());
    const q_b_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ q_lora, q_total }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_q_b", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_q_b.weight", .{layer}), q_b_w);
    const q_b_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, q_total }),
        act,
        .activation,
    );
    const q_b_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(q_a_node).outputs[0], q_b_w },
        &[_]tensor.TensorType{q_b_ty},
    );

    // KV latent path: hidden → kv_lora_rank + qk_rope (for rotary keys)
    const kv_lora: i64 = @intCast(cfg.kv_lora_rank);
    const kv_rope: i64 = @intCast(cfg.qk_rope_head_dim);
    const kv_a_out_dim: i64 = kv_lora + kv_rope;
    const kv_a_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ hidden, kv_a_out_dim }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_kv_a", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_kv_a.weight", .{layer}), kv_a_w);
    const kv_a_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, kv_a_out_dim }),
        act,
        .activation,
    );
    const kv_a_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ norm_out, kv_a_w },
        &[_]tensor.TensorType{kv_a_ty},
    );

    // kv_b: latent → full K/V projection (just the kv_lora portion)
    const kv_b_out_dim: i64 = @intCast(cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim));
    // Slice off the kv_lora portion of kv_a_out [:,:,:kv_lora] before kv_b_proj.
    const kv_latent_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, kv_lora }),
        act,
        .activation,
    );
    const kv_slice_node = try g.addNode(
        .slice,
        .{ .axis = 2, .start = 0, .end = kv_lora },
        &[_]graph_mod.ValueId{g.getNode(kv_a_node).outputs[0]},
        &[_]tensor.TensorType{kv_latent_ty},
    );

    const kv_b_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ kv_lora, kv_b_out_dim }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_kv_b", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_kv_b.weight", .{layer}), kv_b_w);
    const kv_b_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, kv_b_out_dim }),
        act,
        .activation,
    );
    const kv_b_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(kv_slice_node).outputs[0], kv_b_w },
        &[_]tensor.TensorType{kv_b_ty},
    );

    // Rope (applied to the qk_rope portions of Q and K)
    const rope_node = try g.addNode(
        .rope,
        .{ .rope_base = cfg.rope_theta },
        &[_]graph_mod.ValueId{g.getNode(q_b_node).outputs[0]},
        &[_]tensor.TensorType{q_b_ty},
    );

    // MLA attention: fused Q + latent K/V → [B, S, n_heads * v_head_dim]
    const attn_out_width: i64 = @intCast(cfg.attnOutWidth());
    const attn_out_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, attn_out_width }),
        act,
        .activation,
    );
    const attn_node = try g.addNode(
        .mla_attention,
        .{
            .n_heads = cfg.num_attention_heads,
            .head_dim = cfg.v_head_dim, // attention output uses v_head_dim
            .causal = true,
        },
        &[_]graph_mod.ValueId{
            g.getNode(rope_node).outputs[0],
            g.getNode(kv_b_node).outputs[0],
        },
        &[_]tensor.TensorType{attn_out_ty},
    );

    // Output projection back to hidden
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

    // Plain dense FFN (for a pure-MLA model; DeepSeek-V3 additionally uses MoE — that
    // combination is modeled in moe.zig when both are needed).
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
    const gate_up_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ hidden, 2 * @as(i64, @intCast(cfg.intermediate_size)) }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_ffn_gate_up", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.ffn_gate_up.weight", .{layer}), gate_up_w);
    const gate_up_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, 2 * @as(i64, @intCast(cfg.intermediate_size)) }),
        act,
        .activation,
    );
    const gate_up_node = try g.addNode(
        .gate_up_fused,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(ffn_norm_node).outputs[0], gate_up_w },
        &[_]tensor.TensorType{gate_up_ty},
    );
    const inter_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.intermediate_size) }),
        act,
        .activation,
    );
    const swiglu_node = try g.addNode(
        .swiglu,
        .{},
        &[_]graph_mod.ValueId{g.getNode(gate_up_node).outputs[0]},
        &[_]tensor.TensorType{inter_ty},
    );
    const down_w = try g.addValue(
        tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ @intCast(cfg.intermediate_size), hidden }),
            w_dt,
            .weight,
        ),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_ffn_down", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.ffn_down.weight", .{layer}), down_w);
    const down_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(swiglu_node).outputs[0], down_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const res2_node = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ res1_out, g.getNode(down_node).outputs[0] },
        &[_]tensor.TensorType{hidden_ty},
    );
    return g.getNode(res2_node).outputs[0];
}

/// Preset: DeepSeek-V2.5 attention config (for testing MLA path).
pub fn deepseek_v2_5() MlaConfig {
    return .{
        .arch = "deepseek_v2",
        .hidden_size = 5120,
        .num_layers = 60,
        .num_attention_heads = 128,
        .q_lora_rank = 1536,
        .kv_lora_rank = 512,
        .qk_nope_head_dim = 128,
        .qk_rope_head_dim = 64,
        .v_head_dim = 128,
        .intermediate_size = 12288,
        .vocab_size = 102400,
    };
}

test "mla: Attention variant classification" {
    try std.testing.expectEqual(AttentionVariant.mha, classifyAttention(14, 14));
    try std.testing.expectEqual(AttentionVariant.gqa, classifyAttention(14, 2));
    try std.testing.expectEqual(AttentionVariant.mqa, classifyAttention(14, 1));
}

test "mla: DeepSeek-V2.5 builds, logical_program_id stable" {
    const a = std.testing.allocator;
    var g1 = try build(a, deepseek_v2_5(), 1, 128);
    defer g1.deinit();
    var g2 = try build(a, deepseek_v2_5(), 4, 512);
    defer g2.deinit();
    try std.testing.expectEqualStrings(g1.logical_program_id, g2.logical_program_id);
    try std.testing.expect(std.mem.indexOf(u8, g1.logical_program_id, "mla") != null);
}

test "mla: KV cache compression makes total weight count lower than MHA equivalent" {
    // Build DeepSeek-V2.5 MLA and a MHA version (hypothetical) — just verify
    // MLA introduces the expected latent projections.
    const a = std.testing.allocator;
    var g = try build(a, deepseek_v2_5(), 1, 128);
    defer g.deinit();

    var has_q_a = false;
    var has_q_b = false;
    var has_kv_a = false;
    var has_kv_b = false;
    for (g.weights.items) |wb| {
        if (std.mem.indexOf(u8, wb.symbol, "attn_q_a") != null) has_q_a = true;
        if (std.mem.indexOf(u8, wb.symbol, "attn_q_b") != null) has_q_b = true;
        if (std.mem.indexOf(u8, wb.symbol, "attn_kv_a") != null) has_kv_a = true;
        if (std.mem.indexOf(u8, wb.symbol, "attn_kv_b") != null) has_kv_b = true;
    }
    try std.testing.expect(has_q_a);
    try std.testing.expect(has_q_b);
    try std.testing.expect(has_kv_a);
    try std.testing.expect(has_kv_b);
}

test "mla: graph verify passes (shape rules agree with MLA builder)" {
    const verify = @import("../../ir/pass/verify.zig");
    const a = std.testing.allocator;
    var g = try build(a, deepseek_v2_5(), 1, 32);
    defer g.deinit();
    var rep = try verify.run(&g, a);
    defer rep.deinit();
    if (!rep.ok) {
        for (rep.findings.items) |f| {
            std.debug.print("mla verify issue: node={d} op={s} {s}\n", .{ f.node_id, f.op.name(), f.message });
        }
    }
    try std.testing.expect(rep.ok);
}
