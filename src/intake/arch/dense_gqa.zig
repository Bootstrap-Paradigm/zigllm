// dense_gqa.zig — Shared Dense-GQA transformer template.
//
// Covers the Llama / Qwen2 / Qwen3 / Gemma3 / Mistral family. All five
// share the same structural pipeline at the IR level:
//
//   embed → N × (rms_norm → qkv_proj_fused → rope → attention →
//                 o_proj → residual_add → rms_norm → gate_up_fused →
//                 swiglu → down_proj → residual_add) → rms_norm → lm_head
//
// Per-arch differences (Gemma3's post-norm variant, Qwen3's head layout, etc.)
// are currently captured only at superhyperparam level; real divergence moves
// to per-arch overrides in a later phase.

const std = @import("std");
const tensor = @import("../../ir/tensor.zig");
const ops = @import("../../ir/ops.zig");
const graph_mod = @import("../../ir/graph.zig");

pub const DenseGqaConfig = struct {
    arch: []const u8,
    hidden_size: u32,
    num_layers: u32,
    num_attention_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    intermediate_size: u32,
    vocab_size: u32,
    rope_theta: f32 = 10000.0,
    rms_norm_eps: f32 = 1e-6,
    weight_dtype: tensor.DType = .f16,
    activation_dtype: tensor.DType = .f16,
    max_seq_len: u32 = 2048,
    /// Which attention kernel to emit. Changes Op variant + attrs but not the
    /// surrounding qkv_proj / o_proj / residual structure.
    attention_variant: ops.Op = .attention,
    /// Sliding window length (used by sliding_window_attention, streaming_attention).
    window_size: u32 = 0,
    /// Number of attention sinks kept permanently (StreamingLLM).
    sink_tokens: u8 = 0,
    /// Split count for flash_decoding.
    kv_split_count: u16 = 0,
    /// Paged attention block size.
    paged_block_size: u16 = 16,

    /// Derived: fused QKV width = Q + K + V along the output axis.
    pub fn qkvFusedDim(self: DenseGqaConfig) u32 {
        return self.num_attention_heads * self.head_dim + 2 * self.num_kv_heads * self.head_dim;
    }

    pub fn gateUpFusedDim(self: DenseGqaConfig) u32 {
        return 2 * self.intermediate_size;
    }

    /// logical_program_id combines arch + shape fingerprint; stays invariant
    /// across weight source (GGUF / safetensors / MLIR) so cross-frontend
    /// equivalence tests can key on it.
    pub fn logicalProgramId(self: DenseGqaConfig, allocator: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(allocator, "{s}_h{d}_l{d}_nh{d}_kv{d}_d{d}_v{d}_v1", .{
            self.arch, self.hidden_size, self.num_layers,
            self.num_attention_heads, self.num_kv_heads, self.head_dim, self.vocab_size,
        });
    }
};

/// Build a Dense-GQA forward graph (prefill variant; decode adds KV cache,
/// phase L₃ handles). Returns graph with weight symbols matching the GGUF
/// convention `blk.<layer>.<name>.weight` so the same graph serves both
/// GGUF- and safetensors-sourced weights via a name-mapping in weight_store.zig.
pub fn build(
    allocator: std.mem.Allocator,
    cfg: DenseGqaConfig,
    batch: i64,
    seq: i64,
) !graph_mod.Graph {
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();

    const lpi = try cfg.logicalProgramId(g.allocator());
    try g.setLogicalProgramId(lpi);

    const hidden: i64 = @intCast(cfg.hidden_size);
    const act_dtype = cfg.activation_dtype;
    const w_dtype = cfg.weight_dtype;

    // Input ids [B, S] i32
    const ids_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ batch, seq }), .i32, .activation);
    const ids = try g.addValue(ids_ty, graph_mod.NONE, "%input_ids");

    // Embedding table
    const embed_w_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ @intCast(cfg.vocab_size), hidden }),
        w_dtype,
        .weight,
    );
    const embed_w = try g.addValue(embed_w_ty, graph_mod.NONE, "@embed_tokens");
    try g.bindWeight("token_embd.weight", embed_w);

    const hidden_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, hidden }),
        act_dtype,
        .activation,
    );

    // embedding(ids, table) -> hidden
    const embed_node = try g.addNode(
        .embedding,
        .{},
        &[_]graph_mod.ValueId{ ids, embed_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    var h = g.getNode(embed_node).outputs[0];
    g.entry = embed_node;

    // Transformer layers
    var layer: u32 = 0;
    while (layer < cfg.num_layers) : (layer += 1) {
        h = try buildLayer(&g, cfg, h, layer, batch, seq);
    }

    // Final rms_norm
    const final_norm_w_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{hidden}),
        w_dtype,
        .weight,
    );
    const final_norm_w = try g.addValue(final_norm_w_ty, graph_mod.NONE, "@output_norm");
    try g.bindWeight("output_norm.weight", final_norm_w);
    const final_norm_node = try g.addNode(
        .rms_norm,
        .{ .eps = cfg.rms_norm_eps },
        &[_]graph_mod.ValueId{ h, final_norm_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    h = g.getNode(final_norm_node).outputs[0];

    // LM head matmul -> [B, S, vocab]
    const lm_head_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ hidden, @intCast(cfg.vocab_size) }),
        w_dtype,
        .weight,
    );
    const lm_head_w = try g.addValue(lm_head_ty, graph_mod.NONE, "@output");
    try g.bindWeight("output.weight", lm_head_w);
    const logits_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.vocab_size) }),
        act_dtype,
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
    cfg: DenseGqaConfig,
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

    // --- Attention block ---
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

    // Fused QKV projection weight [hidden, qkv_dim]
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
        .{
            .n_heads = cfg.num_attention_heads,
            .n_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
        },
        &[_]graph_mod.ValueId{ attn_norm_out, qkv_w },
        &[_]tensor.TensorType{qkv_out_ty},
    );
    const qkv_out = g.getNode(qkv_node).outputs[0];

    // Rope (inplace on Q/K portions)
    const rope_node = try g.addNode(
        .rope,
        .{ .rope_base = cfg.rope_theta },
        &[_]graph_mod.ValueId{qkv_out},
        &[_]tensor.TensorType{qkv_out_ty},
    );
    const rope_out = g.getNode(rope_node).outputs[0];

    // Attention: Q [B,S,H,D] K [B,S,Hkv,D] V [B,S,Hkv,D] → [B,S,hidden]
    const q_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.num_attention_heads), @intCast(cfg.head_dim) }),
        act,
        .activation,
    );
    // attention output width = n_heads * head_dim (may differ from hidden_size
    // on archs where o_proj re-projects, e.g. DeepSeek-V3 128×128=16384 vs
    // hidden=7168). o_proj matmul brings it back to hidden_size.
    const attn_out_width: i64 = @intCast(cfg.num_attention_heads * cfg.head_dim);
    const attn_out_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, attn_out_width }),
        act,
        .activation,
    );
    const attn_node = try g.addNode(
        cfg.attention_variant,
        .{
            .n_heads = cfg.num_attention_heads,
            .n_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
            .causal = true,
            .window_size = cfg.window_size,
            .sink_tokens = cfg.sink_tokens,
            .kv_split_count = cfg.kv_split_count,
            .paged_block_size = cfg.paged_block_size,
            .requires_cp = cfg.attention_variant == .ring_attention,
        },
        &[_]graph_mod.ValueId{rope_out},
        &[_]tensor.TensorType{attn_out_ty},
    );
    _ = q_ty;
    const attn_out = g.getNode(attn_node).outputs[0];

    // o_proj: [attn_out_width, hidden]
    const o_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ attn_out_width, hidden }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_attn_output", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{layer}), o_w);
    const o_node = try g.addNode(
        .matmul,
        .{},
        &[_]graph_mod.ValueId{ attn_out, o_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const o_out = g.getNode(o_node).outputs[0];

    // Residual add
    const res1_node = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ h_in, o_out },
        &[_]tensor.TensorType{hidden_ty},
    );
    const res1_out = g.getNode(res1_node).outputs[0];

    // --- FFN block ---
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

    // Fused gate+up projection
    const gate_up_dim: i64 = @intCast(cfg.gateUpFusedDim());
    const gate_up_w = try g.addValue(
        tensor.TensorType.init(tensor.Shape.init(&[_]i64{ hidden, gate_up_dim }), w_dt, .weight),
        graph_mod.NONE,
        try std.fmt.allocPrint(a, "@blk_{d}_ffn_gate_up", .{layer}),
    );
    try g.bindWeight(try std.fmt.allocPrint(a, "blk.{d}.ffn_gate_up.weight", .{layer}), gate_up_w);
    const gate_up_out_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, gate_up_dim }),
        act,
        .activation,
    );
    const gate_up_node = try g.addNode(
        .gate_up_fused,
        .{},
        &[_]graph_mod.ValueId{ ffn_norm_out, gate_up_w },
        &[_]tensor.TensorType{gate_up_out_ty},
    );
    const gate_up_out = g.getNode(gate_up_node).outputs[0];

    // SwiGLU (silu(gate) * up) → intermediate_size
    const inter_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, seq, @intCast(cfg.intermediate_size) }),
        act,
        .activation,
    );
    const swiglu_node = try g.addNode(
        .swiglu,
        .{},
        // Fused layout: single input of width 2*intermediate_size. Kernel
        // splits halves internally; inferGluFused validates width / 2 = I.
        &[_]graph_mod.ValueId{gate_up_out},
        &[_]tensor.TensorType{inter_ty},
    );
    const swiglu_out = g.getNode(swiglu_node).outputs[0];

    // Down projection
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
        &[_]graph_mod.ValueId{ swiglu_out, down_w },
        &[_]tensor.TensorType{hidden_ty},
    );
    const down_out = g.getNode(down_node).outputs[0];

    // Residual add
    const res2_node = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ res1_out, down_out },
        &[_]tensor.TensorType{hidden_ty},
    );
    return g.getNode(res2_node).outputs[0];
}

/// Preset: Qwen2.5-0.5B (matches exp 48 reference config).
pub fn qwen25_0_5B() DenseGqaConfig {
    return .{
        .arch = "qwen2",
        .hidden_size = 896,
        .num_layers = 24,
        .num_attention_heads = 14,
        .num_kv_heads = 2,
        .head_dim = 64,
        .intermediate_size = 4864,
        .vocab_size = 151936,
        .rope_theta = 1000000.0,
    };
}

/// Preset: SmolLM-135M.
pub fn smollm_135M() DenseGqaConfig {
    return .{
        .arch = "llama",
        .hidden_size = 576,
        .num_layers = 30,
        .num_attention_heads = 9,
        .num_kv_heads = 3,
        .head_dim = 64,
        .intermediate_size = 1536,
        .vocab_size = 49152,
    };
}

test "dense_gqa: Qwen2.5-0.5B builds a full graph" {
    const a = std.testing.allocator;
    const cfg = qwen25_0_5B();
    var g = try build(a, cfg, 1, 128);
    defer g.deinit();

    // Sanity: 1 embed + 24 × (rms + qkv + rope + attn + o + res + rms + gate_up + swiglu + down + res) + final rms + lm_head
    // = 1 + 24*11 + 2 = 267 nodes
    try std.testing.expectEqual(@as(usize, 267), g.nodeCount());

    // logical_program_id stable
    try std.testing.expect(std.mem.indexOf(u8, g.logical_program_id, "qwen2_h896_l24") != null);

    // Weight bindings: embed + final_norm + lm_head + 24 × (attn_norm + attn_qkv + attn_output + ffn_norm + ffn_gate_up + ffn_down)
    // = 3 + 24*6 = 147
    try std.testing.expectEqual(@as(usize, 147), g.weights.items.len);

    // At least one output
    try std.testing.expect(g.outputs.items.len == 1);
}

test "dense_gqa: logical_program_id is a stable fingerprint" {
    const a = std.testing.allocator;
    const cfg = qwen25_0_5B();
    var g1 = try build(a, cfg, 4, 512);
    defer g1.deinit();
    var g2 = try build(a, cfg, 8, 2048); // different batch/seq, same config
    defer g2.deinit();

    try std.testing.expectEqualStrings(g1.logical_program_id, g2.logical_program_id);
}
