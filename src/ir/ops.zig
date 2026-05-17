// ops.zig — Op enum + OpAttrs: the morphism vocabulary of Gr.
//
// 5-case classification (104_algebraic_foundations.md:99-163, 120:214-282):
//   CONTRACTION (matmul, conv), REDUCTION (norm, softmax), POINTWISE (silu,
//   add, mul), PERMUTATION (transpose, reshape, slice), DATADEP (gather,
//   scatter, topk). Plus FUSED high-level ops that the frontend lifts when
//   pattern-matched (e.g., linalg.generic matching SwiGLU).
//
// Each Op declares its MathKind (5-case), which drives:
//   - Shape Type System placement propagation (shape_infer.zig)
//   - Algebraic Signature string "C.R.C" for PCKC registry lookup
//   - Effect classification (pure vs with-effects) for eqsat vs effectful_lowering

const std = @import("std");

pub const MathKind = enum {
    contraction,
    reduction,
    pointwise,
    permutation,
    datadep,
    fused,
};

/// One-letter signature char per MathKind — builds the Algebraic Signature
/// string ("C.R.C" for contraction → reduction → contraction).
pub fn signatureChar(k: MathKind) u8 {
    return switch (k) {
        .contraction => 'C',
        .reduction => 'R',
        .pointwise => 'P',
        .permutation => 'T',
        .datadep => 'D',
        .fused => 'F',
    };
}

pub const EffectKind = enum {
    pure, // safe for bounded equality saturation
    reads_external_state, // paged KV read
    writes_external_state, // KV update
    async_launch, // GPU dispatch
    host_callback, // grammar FSM, structured output
    collective_barrier, // AllReduce/AllGather/ReduceScatter/All-to-All
    may_rollback, // spec decode rollback
    nondeterministic, // data-dependent routing
};

pub const Op = enum(u16) {
    // --- CONTRACTION ---
    matmul, // [M,K] × [K,N] → [M,N]
    batch_matmul, // [B,M,K] × [B,K,N] → [B,M,N]
    conv1d,
    conv2d,

    // --- REDUCTION ---
    reduce_sum,
    reduce_max,
    rms_norm,
    layer_norm,
    softmax,

    // --- POINTWISE ---
    add,
    sub,
    mul,
    div,
    silu,
    gelu,
    relu,
    exp,
    tanh,
    sigmoid,
    rope, // rotary position embedding (inplace-friendly pointwise)
    cast, // dtype conversion

    // --- PERMUTATION ---
    transpose,
    reshape,
    slice,
    concat,

    // --- DATADEP ---
    embedding, // gather from vocab table by token ids
    gather,
    scatter,
    topk,

    // --- FUSED (lifted high-level ops) ---
    attention, // SDPA — flash/paged variants picked by PCKC at Schedule
    flash_attention,
    paged_attention,
    swiglu, // silu(gate) * up
    geglu, // gelu(gate) * up
    rms_norm_matmul_fused, // RMSNorm + matmul epilogue
    qkv_proj_fused, // concat-Q/K/V matmul
    gate_up_fused, // concat-gate/up matmul

    // --- COLLECTIVES (non-pure; effectful lowering path) ---
    all_reduce,
    all_gather,
    reduce_scatter,
    all_to_all,

    // --- MoE (10-step bounded contract, `73_moe_contract_spike`) ---
    router_gate, // router linear: hidden → logits per expert
    router_topk, // selects top-k experts per token + scores
    router_permute, // gathers tokens into per-expert buffers (data-dep)
    expert_gemm, // batched GEMM across experts
    router_combine, // weighted combine back to token order

    // --- Attention variants ---
    mla_attention, // Multi-head Latent Attention (DeepSeek-V2/V3), compressed KV
    sliding_window_attention, // Mistral-style local attention with fixed window
    streaming_attention, // StreamingLLM: sink tokens + sliding window
    ring_attention, // CP-required: ring communication across seq shards (Flash + CP)
    cascade_attention, // Shared prefix KV + per-request suffix (FlashInfer)
    flash_decoding, // Split-K attention for decode: KV partitioned, reduce across splits
    paged_attention_v2, // Paged with block-table indirection (vLLM/SGLang style)
    tree_attention, // Spec-decode target verify: N proposal tokens in parallel with tree mask

    // --- SCAN / SSM ---
    ssm_scan, // Mamba-style selective scan, affine monoid entry
    wkv, // RWKV

    // --- ADMISSION ---
    custom_opaque, // unknown-numerics subprocess-isolated op

    pub fn mathKind(self: Op) MathKind {
        return switch (self) {
            .matmul, .batch_matmul, .conv1d, .conv2d => .contraction,
            .reduce_sum, .reduce_max, .rms_norm, .layer_norm, .softmax => .reduction,
            .add, .sub, .mul, .div, .silu, .gelu, .relu, .exp, .tanh, .sigmoid, .rope, .cast => .pointwise,
            .transpose, .reshape, .slice, .concat => .permutation,
            .embedding, .gather, .scatter, .topk => .datadep,
            .attention, .flash_attention, .paged_attention, .mla_attention, .sliding_window_attention, .streaming_attention, .ring_attention, .cascade_attention, .flash_decoding, .paged_attention_v2, .tree_attention, .swiglu, .geglu, .rms_norm_matmul_fused, .qkv_proj_fused, .gate_up_fused, .ssm_scan, .wkv => .fused,
            .router_gate, .expert_gemm => .contraction,
            .router_topk => .datadep,
            .router_permute, .router_combine => .datadep,
            .all_reduce, .all_gather, .reduce_scatter, .all_to_all, .custom_opaque => .fused,
        };
    }

    pub fn effect(self: Op) EffectKind {
        return switch (self) {
            .all_reduce, .all_gather, .reduce_scatter, .all_to_all => .collective_barrier,
            // All paged/streaming/cascade variants touch external KV block tables
            // → effectful, not pure. eqsat MUST NOT cross these nodes.
            .paged_attention, .paged_attention_v2 => .reads_external_state,
            .streaming_attention, .cascade_attention => .reads_external_state,
            // Sliding window is pure locally (fixed-size mask) as long as KV
            // fits in the window; tracked as pure.
            .sliding_window_attention, .flash_attention, .attention, .mla_attention, .flash_decoding => .pure,
            // Tree attention verifies N proposal tokens in parallel using a
            // tree mask; may roll back rejected tokens, so mark it as
            // may_rollback rather than pure (eqsat MUST NOT lift across it).
            .tree_attention => .may_rollback,
            // Ring attention communicates during the op (per-chunk ring sends).
            .ring_attention => .collective_barrier,
            .custom_opaque => .nondeterministic,
            .router_topk, .router_permute, .router_combine => .nondeterministic,
            else => .pure,
        };
    }

    /// Signature char; fused ops contribute 'F' to the Algebraic Signature.
    pub fn sigChar(self: Op) u8 {
        return signatureChar(self.mathKind());
    }

    pub fn name(self: Op) []const u8 {
        return @tagName(self);
    }
};

/// Per-op attrs; one field per op that needs extras. Keep flat rather than
/// 40-variant union — parser / printer stays simple.
pub const OpAttrs = struct {
    // contraction
    transpose_a: bool = false,
    transpose_b: bool = false,

    // reduction
    eps: f32 = 1e-6,
    reduce_axis: i8 = -1, // -1 = reduce last axis

    // attention
    n_heads: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    causal: bool = true,

    // rope
    rope_base: f32 = 10000.0,

    // slice / concat
    axis: i8 = 0,
    start: i64 = 0,
    end: i64 = 0,

    // transpose / reshape
    perm_rank: u8 = 0, // 0 = use the historical default transpose behavior
    perm: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
    reshape_rank: u8 = 0, // 0 = shape not explicitly carried in attrs
    reshape_dims: [6]i64 = .{ 0, 0, 0, 0, 0, 0 },

    // cast
    target_dtype_tag: u8 = 0, // indexes tensor.DType

    // collective
    tp_group: u8 = 0,

    // custom_opaque
    custom_name: []const u8 = "",

    // MoE
    num_experts: u32 = 0,
    top_k: u32 = 0,
    router_sorted: bool = true, // `topk_sorted_false_then_gather` red-tag triggers isolation
    capacity_factor: f32 = 1.25,
    expert_intermediate_size: u32 = 0,

    // Attention-variant extras
    window_size: u32 = 0, // sliding window length (Mistral 4096)
    sink_tokens: u8 = 0, // StreamingLLM attention sinks
    kv_split_count: u16 = 0, // flash_decoding KV partitions
    paged_block_size: u16 = 16, // paged_attention block size (tokens per block)
    requires_cp: bool = false, // ring_attention needs CP > 1

    pub fn permutationSlice(self: *const OpAttrs) []const u8 {
        return self.perm[0..self.perm_rank];
    }

    pub fn reshapeDimsSlice(self: *const OpAttrs) []const i64 {
        return self.reshape_dims[0..self.reshape_rank];
    }
};

test "Op → MathKind → Signature" {
    try std.testing.expectEqual(MathKind.contraction, Op.matmul.mathKind());
    try std.testing.expectEqual(MathKind.reduction, Op.rms_norm.mathKind());
    try std.testing.expectEqual(MathKind.pointwise, Op.silu.mathKind());
    try std.testing.expectEqual(MathKind.permutation, Op.transpose.mathKind());
    try std.testing.expectEqual(MathKind.datadep, Op.embedding.mathKind());
    try std.testing.expectEqual(MathKind.fused, Op.attention.mathKind());

    try std.testing.expectEqual(@as(u8, 'C'), Op.matmul.sigChar());
    try std.testing.expectEqual(@as(u8, 'R'), Op.rms_norm.sigChar());
    try std.testing.expectEqual(@as(u8, 'P'), Op.silu.sigChar());
    try std.testing.expectEqual(@as(u8, 'T'), Op.transpose.sigChar());
    try std.testing.expectEqual(@as(u8, 'D'), Op.embedding.sigChar());
    try std.testing.expectEqual(@as(u8, 'F'), Op.attention.sigChar());
}

test "Effect classification" {
    try std.testing.expectEqual(EffectKind.pure, Op.matmul.effect());
    try std.testing.expectEqual(EffectKind.collective_barrier, Op.all_reduce.effect());
    try std.testing.expectEqual(EffectKind.reads_external_state, Op.paged_attention.effect());
    try std.testing.expectEqual(EffectKind.nondeterministic, Op.custom_opaque.effect());
}
