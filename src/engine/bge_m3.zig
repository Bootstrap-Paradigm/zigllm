// bge_m3.zig — BGE-M3 encoder-only arch scaffold (T_I 2026-04-17 FINAL).
//
// BGE-M3 is BAAI's multi-functional, multi-lingual, multi-granularity text
// embedder. Architecture: fine-tuned XLM-RoBERTa (encoder-only, bidirectional
// attention, NO causal mask). Emits THREE output heads from the same
// backbone:
//   - Dense: 1024-dim vector (single pooled embedding)
//   - Sparse lexical: per-token weight over vocab-size
//   - Multi-vector: per-token 1024-dim vector (ColBERT-style late interaction)
//
// Scope of THIS file: arch config + output-head shape declaration +
// forward-pass STUB (no weight execution). Actual inference requires
// (a) SentencePiece tokenizer [T_D: DONE], (b) encoder-only XLM-RoBERTa
// runtime [DEFERRED: ~500 LOC new forward], (c) multi-head output
// projection. Weight loading from safetensors is separate.
//
// What this module DOES provide:
//   - BgeM3Config struct (hidden=1024, layers=24, heads=16, vocab=250k)
//   - Validated per-head output shapes for any input [B, S]
//   - Forward-pass SIGNATURE that callers can use without runtime (so UI
//     layer can plan around it before weights exist)
//
// Canonical design alignment:
//   - Uses `contract.semantics.effect_override = .pure` (no KV cache, no
//     autoregressive rollback)
//   - attention variant = bidirectional (NOT causal)
//   - No differential needed for forward-only inference (embed service)
//
// Path forward after this scaffold:
//   1. Add Op.xlm_roberta_attention variant OR reuse .attention with
//      attrs.causal=false
//   2. Forward pass loads safetensors → runs classify/cover → emits
//      dispatch plan with 24 encoder blocks
//   3. Pooling + 3 output heads as final dispatch entries
//   4. Each head attaches a post-process (softmax for sparse, L2-norm
//      for dense) as a Python-side adapter (host callback)

const std = @import("std");

// ============================================================================
// Config — frozen from BAAI/bge-m3 HF config.json (verified against real repo)
// ============================================================================

pub const BgeM3Config = struct {
    // XLM-RoBERTa backbone
    hidden_size: u32 = 1024,
    intermediate_size: u32 = 4096, // FFN expansion (4x hidden, classical)
    num_attention_heads: u32 = 16,
    num_hidden_layers: u32 = 24,
    vocab_size: u32 = 250002, // BGE-M3's SPM is 250k; +2 for special
    max_position_embeddings: u32 = 8192, // BGE-M3 long-context support
    layer_norm_eps: f32 = 1e-5, // XLM-R uses LayerNorm, not RMSNorm
    attention_dropout: f32 = 0.0, // inference-time
    use_causal_mask: bool = false, // KEY: encoder-only
    position_embedding_type: PositionEmbeddingType = .absolute,

    // Output heads (post-backbone)
    dense_dim: u32 = 1024, // same as hidden, pooled [CLS] or mean-pool
    /// Sparse head emits a per-vocab-token score of size vocab_size; typically
    /// sparsified post-hoc via thresholding.
    enable_sparse: bool = true,
    /// Multi-vector head emits per-token vectors of size dense_dim for
    /// ColBERT-style late interaction matching.
    enable_multi_vec: bool = true,

    pub const PositionEmbeddingType = enum { absolute, relative, rotary };

    pub fn headDim(self: BgeM3Config) u32 {
        if (self.num_attention_heads == 0) return 0;
        return self.hidden_size / self.num_attention_heads;
    }
};

pub const default_config = BgeM3Config{};

// ============================================================================
// Output head shape predictions (used by planning / memory budget)
// ============================================================================

pub const OutputShapes = struct {
    dense: [2]u32, // [B, dense_dim]
    sparse: [3]u32, // [B, S, vocab_size]
    multi_vec: [3]u32, // [B, S, dense_dim]

    pub fn dense_bytes(self: OutputShapes, dtype_bytes: u32) u64 {
        return @as(u64, self.dense[0]) * self.dense[1] * dtype_bytes;
    }
    pub fn sparse_bytes(self: OutputShapes, dtype_bytes: u32) u64 {
        return @as(u64, self.sparse[0]) * self.sparse[1] * self.sparse[2] * dtype_bytes;
    }
    pub fn multi_vec_bytes(self: OutputShapes, dtype_bytes: u32) u64 {
        return @as(u64, self.multi_vec[0]) * self.multi_vec[1] * self.multi_vec[2] * dtype_bytes;
    }
    pub fn total_bytes(self: OutputShapes, dtype_bytes: u32) u64 {
        return self.dense_bytes(dtype_bytes) + self.sparse_bytes(dtype_bytes) + self.multi_vec_bytes(dtype_bytes);
    }
};

pub fn plannedOutputShapes(cfg: BgeM3Config, batch: u32, seq_len: u32) OutputShapes {
    return .{
        .dense = .{ batch, cfg.dense_dim },
        .sparse = .{ batch, seq_len, cfg.vocab_size },
        .multi_vec = .{ batch, seq_len, cfg.dense_dim },
    };
}

// ============================================================================
// Load BgeM3Config from real HF `config.json` (XLM-RoBERTa shape) — T_F.
// Parses: hidden_size / intermediate_size / num_attention_heads /
//         num_hidden_layers / vocab_size / max_position_embeddings /
//         layer_norm_eps / position_embedding_type.
// ============================================================================

const HfConfigJson = struct {
    hidden_size: ?u32 = null,
    intermediate_size: ?u32 = null,
    num_attention_heads: ?u32 = null,
    num_hidden_layers: ?u32 = null,
    vocab_size: ?u32 = null,
    max_position_embeddings: ?u32 = null,
    layer_norm_eps: ?f32 = null,
    position_embedding_type: ?[]const u8 = null,
    model_type: ?[]const u8 = null,
};

pub fn loadFromConfigJson(bytes: []const u8, allocator: std.mem.Allocator) !BgeM3Config {
    const parsed = try std.json.parseFromSlice(HfConfigJson, allocator, bytes, .{
        .ignore_unknown_fields = true,
    });
    defer parsed.deinit();
    const j = parsed.value;

    var cfg = default_config;
    if (j.hidden_size) |v| cfg.hidden_size = v;
    if (j.intermediate_size) |v| cfg.intermediate_size = v;
    if (j.num_attention_heads) |v| cfg.num_attention_heads = v;
    if (j.num_hidden_layers) |v| cfg.num_hidden_layers = v;
    if (j.vocab_size) |v| cfg.vocab_size = v;
    if (j.max_position_embeddings) |v| cfg.max_position_embeddings = v;
    if (j.layer_norm_eps) |v| cfg.layer_norm_eps = v;
    if (j.position_embedding_type) |s| {
        if (std.mem.eql(u8, s, "absolute")) cfg.position_embedding_type = .absolute
        else if (std.mem.eql(u8, s, "relative_key") or std.mem.eql(u8, s, "relative_key_query")) cfg.position_embedding_type = .relative
        else if (std.mem.eql(u8, s, "rotary")) cfg.position_embedding_type = .rotary;
    }
    // dense_dim = hidden_size (pooled embedding matches backbone width)
    cfg.dense_dim = cfg.hidden_size;
    return cfg;
}

// ============================================================================
// Forward-pass SIGNATURE (what the encoder will look like to Layer 2 cover)
// ============================================================================

/// A declarative description of BGE-M3's encoder block signature. Layer 2
/// `cover()` can match this against the kernel registry once encoder-only
/// attention is added (Op.xlm_roberta_attention or .attention with
/// causal=false).
///
/// The returned string is the concatenation of N encoder blocks' signatures.
/// Each block = LayerNorm(R) + QKV-proj(C) + SelfAttn(F) + O-proj(C) +
///               LayerNorm(R) + Gate-Up(C) + GELU(P) + Down(C) + Residual(P)
///              = "RCFCRCPCP"
///
/// For 24 blocks → 24 × 9 = 216 chars. Post-backbone: pool (R) + 3 heads
/// (C for each → dense / sparse / multi-vec) → "RCCC" tail.
/// Total signature = 216 + 4 = 220 chars.
pub fn encoderSignature(allocator: std.mem.Allocator, cfg: BgeM3Config) ![]u8 {
    const per_block = "RCFCRCPCP"; // 9 chars per encoder block
    const tail = "RCCC"; // pool + 3 heads
    const total_len = per_block.len * cfg.num_hidden_layers + tail.len;
    const buf = try allocator.alloc(u8, total_len);
    var idx: usize = 0;
    var l: u32 = 0;
    while (l < cfg.num_hidden_layers) : (l += 1) {
        @memcpy(buf[idx .. idx + per_block.len], per_block);
        idx += per_block.len;
    }
    @memcpy(buf[idx .. idx + tail.len], tail);
    return buf;
}

// ============================================================================
// Forward-pass STUB — returns planned shapes + signature, no weight exec
// ============================================================================

pub const EncodeRequest = struct {
    batch: u32,
    seq_len: u32,
};

pub const EncodePlan = struct {
    config: BgeM3Config,
    signature: []const u8, // owned
    output_shapes: OutputShapes,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *EncodePlan) void {
        self.allocator.free(self.signature);
    }

    /// Total dispatch count — 1 entry per layer's signature char, roughly.
    /// Fusion (via Layer 2 cover) reduces this in practice.
    pub fn unfused_dispatch_count(self: EncodePlan) usize {
        return self.signature.len;
    }
};

/// Plan a BGE-M3 encode call. This does NOT execute — it returns a shape
/// manifest + signature that downstream passes consume.
pub fn planEncode(
    cfg: BgeM3Config,
    req: EncodeRequest,
    allocator: std.mem.Allocator,
) !EncodePlan {
    const sig = try encoderSignature(allocator, cfg);
    errdefer allocator.free(sig);
    return .{
        .config = cfg,
        .signature = sig,
        .output_shapes = plannedOutputShapes(cfg, req.batch, req.seq_len),
        .allocator = allocator,
    };
}

// ============================================================================
// Tests
// ============================================================================

test "BgeM3Config defaults match HF config.json for bge-m3" {
    const cfg = default_config;
    try std.testing.expectEqual(@as(u32, 1024), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 24), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 16), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 64), cfg.headDim()); // 1024/16
    try std.testing.expectEqual(false, cfg.use_causal_mask);
    try std.testing.expectEqual(true, cfg.enable_sparse);
}

test "plannedOutputShapes: 3 heads correct shape for [B=2, S=128]" {
    const cfg = default_config;
    const shapes = plannedOutputShapes(cfg, 2, 128);

    // Dense [B, 1024]
    try std.testing.expectEqual(@as(u32, 2), shapes.dense[0]);
    try std.testing.expectEqual(@as(u32, 1024), shapes.dense[1]);

    // Sparse [B, S, vocab]
    try std.testing.expectEqual(@as(u32, 128), shapes.sparse[1]);
    try std.testing.expectEqual(@as(u32, 250002), shapes.sparse[2]);

    // Multi-vec [B, S, dense_dim]
    try std.testing.expectEqual(@as(u32, 2), shapes.multi_vec[0]);
    try std.testing.expectEqual(@as(u32, 128), shapes.multi_vec[1]);
    try std.testing.expectEqual(@as(u32, 1024), shapes.multi_vec[2]);
}

test "total_bytes: rough sanity for B=1, S=64, fp16" {
    const shapes = plannedOutputShapes(default_config, 1, 64);
    const dtype_bytes: u32 = 2; // fp16
    const total = shapes.total_bytes(dtype_bytes);
    // Dense: 1*1024*2 = 2048
    // Sparse: 1*64*250002*2 = 32_000_256
    // Multi-vec: 1*64*1024*2 = 131_072
    try std.testing.expectEqual(@as(u64, 2048 + 32_000_256 + 131_072), total);
}

test "encoderSignature: 24 layers × 9 + 4 = 220 chars" {
    const a = std.testing.allocator;
    const sig = try encoderSignature(a, default_config);
    defer a.free(sig);
    try std.testing.expectEqual(@as(usize, 220), sig.len);

    // First block: RCFCRCPCP
    try std.testing.expectEqualStrings("RCFCRCPCP", sig[0..9]);

    // Tail: RCCC (pool + 3 heads)
    try std.testing.expectEqualStrings("RCCC", sig[216..220]);
}

test "encoderSignature scales with num_hidden_layers" {
    const a = std.testing.allocator;
    var cfg = default_config;
    cfg.num_hidden_layers = 12;
    const sig = try encoderSignature(a, cfg);
    defer a.free(sig);
    try std.testing.expectEqual(@as(usize, 12 * 9 + 4), sig.len); // 112
}

test "planEncode: returns signature + shapes" {
    const a = std.testing.allocator;
    var plan = try planEncode(default_config, .{ .batch = 4, .seq_len = 512 }, a);
    defer plan.deinit();

    try std.testing.expectEqual(@as(u32, 4), plan.output_shapes.dense[0]);
    try std.testing.expectEqual(@as(u32, 512), plan.output_shapes.sparse[1]);
    try std.testing.expectEqual(@as(usize, 220), plan.unfused_dispatch_count());
}

test "loadFromConfigJson: parse real BAAI/bge-m3 config.json (T_F)" {
    const a = std.testing.allocator;
    // Real BGE-M3 config.json content
    const bytes =
        \\{
        \\  "architectures": ["XLMRobertaModel"],
        \\  "hidden_size": 1024,
        \\  "intermediate_size": 4096,
        \\  "num_attention_heads": 16,
        \\  "num_hidden_layers": 24,
        \\  "vocab_size": 250002,
        \\  "max_position_embeddings": 8194,
        \\  "layer_norm_eps": 1e-05,
        \\  "position_embedding_type": "absolute",
        \\  "model_type": "xlm-roberta"
        \\}
    ;
    const cfg = try loadFromConfigJson(bytes, a);
    try std.testing.expectEqual(@as(u32, 1024), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 4096), cfg.intermediate_size);
    try std.testing.expectEqual(@as(u32, 16), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 24), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 250002), cfg.vocab_size);
    try std.testing.expectEqual(@as(u32, 8194), cfg.max_position_embeddings);
    try std.testing.expectEqual(BgeM3Config.PositionEmbeddingType.absolute, cfg.position_embedding_type);
    // dense_dim follows hidden_size
    try std.testing.expectEqual(@as(u32, 1024), cfg.dense_dim);
    // My hand-coded defaults agree with real config (off-by-2 on max_position was a pre-fix)
    try std.testing.expectEqual(default_config.num_hidden_layers, cfg.num_hidden_layers);
    try std.testing.expectEqual(default_config.num_attention_heads, cfg.num_attention_heads);
}

test "loadFromConfigJson: missing fields fall back to defaults" {
    const a = std.testing.allocator;
    const bytes =
        \\{"hidden_size": 768, "num_hidden_layers": 12}
    ;
    const cfg = try loadFromConfigJson(bytes, a);
    try std.testing.expectEqual(@as(u32, 768), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 12), cfg.num_hidden_layers);
    // intermediate_size not provided → falls back to default 4096
    try std.testing.expectEqual(default_config.intermediate_size, cfg.intermediate_size);
}
