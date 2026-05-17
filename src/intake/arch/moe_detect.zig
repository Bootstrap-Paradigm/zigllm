// moe_detect.zig — Detect MoE architectures from GGUF / HF config.
//
// DeepSeekV3, Mixtral, Qwen2Moe are routed here rather than dense_gqa.
// Admission is the Frontier boundary: if detect.fromHfConfig succeeds with
// a dense arch AND this one succeeds with an MoE arch for the same file,
// we prefer the MoE path (more specific).

const std = @import("std");
const moe = @import("moe.zig");
const hf = @import("../hf_config.zig");
const gguf = @import("../gguf_reader.zig");

pub const DetectError = error{
    UnsupportedArchitecture,
    MissingField,
};

pub fn fromHfConfig(cfg: *const hf.HfConfig) DetectError!moe.MoeConfig {
    if (cfg.architectures.len == 0) return DetectError.UnsupportedArchitecture;
    const arch_raw = cfg.architectures[0];

    const arch = blk: {
        if (std.mem.eql(u8, arch_raw, "DeepseekV3ForCausalLM")) break :blk "deepseek_v3";
        if (std.mem.eql(u8, arch_raw, "MixtralForCausalLM")) break :blk "mixtral";
        if (std.mem.eql(u8, arch_raw, "Qwen2MoeForCausalLM")) break :blk "qwen2moe";
        return DetectError.UnsupportedArchitecture;
    };

    // HfConfig currently doesn't capture MoE-specific fields; tiny test
    // models (deepseek_v3_tiny) have them. For now, return a best-effort
    // config; when real HF MoE configs get parsed, we extend HfConfig with
    // num_experts, num_experts_per_tok, moe_intermediate_size.
    if (cfg.hidden_size == 0 or cfg.num_hidden_layers == 0) return DetectError.MissingField;

    const head_dim = if (cfg.head_dim > 0)
        cfg.head_dim
    else if (cfg.num_attention_heads > 0)
        cfg.hidden_size / cfg.num_attention_heads
    else
        return DetectError.MissingField;

    return .{
        .arch = arch,
        .hidden_size = cfg.hidden_size,
        .num_layers = cfg.num_hidden_layers,
        .num_attention_heads = cfg.num_attention_heads,
        .num_kv_heads = cfg.num_key_value_heads,
        .head_dim = head_dim,
        .vocab_size = if (cfg.vocab_size > 0) cfg.vocab_size else 32000,
        // These are the weakest guesses — will be refined when HfConfig learns
        // MoE fields. Sensible defaults for "some" MoE:
        .num_experts = 8,
        .top_k = 2,
        .expert_intermediate_size = cfg.intermediate_size,
        .rope_theta = cfg.rope_theta,
        .rms_norm_eps = cfg.rms_norm_eps,
    };
}

pub fn fromGguf(meta: *const gguf.Metadata) DetectError!moe.MoeConfig {
    const arch_raw = meta.architecture() orelse return DetectError.UnsupportedArchitecture;
    const arch = blk: {
        if (std.mem.eql(u8, arch_raw, "deepseek2")) break :blk "deepseek_v2";
        if (std.mem.eql(u8, arch_raw, "deepseek3")) break :blk "deepseek_v3";
        if (std.mem.eql(u8, arch_raw, "mixtral")) break :blk "mixtral";
        if (std.mem.eql(u8, arch_raw, "qwen2moe")) break :blk "qwen2moe";
        return DetectError.UnsupportedArchitecture;
    };

    var buf: [128]u8 = undefined;
    const hidden = meta.archU32("embedding_length", &buf) orelse return DetectError.MissingField;
    const layers = meta.archU32("block_count", &buf) orelse return DetectError.MissingField;
    const heads = meta.archU32("attention.head_count", &buf) orelse return DetectError.MissingField;
    const kv_heads = meta.archU32("attention.head_count_kv", &buf) orelse heads;
    const head_dim = meta.archU32("attention.key_length", &buf) orelse
        (if (heads > 0) hidden / heads else 0);
    const expert_count = meta.archU32("expert_count", &buf) orelse 0;
    const expert_used_count = meta.archU32("expert_used_count", &buf) orelse 0;
    const expert_ff = meta.archU32("expert_feed_forward_length", &buf) orelse 0;
    const rope = meta.archF32("rope.freq_base", &buf) orelse 10000.0;
    const rms_eps = meta.archF32("attention.layer_norm_rms_epsilon", &buf) orelse 1e-6;
    const vocab: u32 = if (meta.get("tokenizer.ggml.tokens")) |v|
        @intCast(v.array.length)
    else
        32000;

    if (expert_count == 0 or expert_used_count == 0) return DetectError.MissingField;

    return .{
        .arch = arch,
        .hidden_size = hidden,
        .num_layers = layers,
        .num_attention_heads = heads,
        .num_kv_heads = kv_heads,
        .head_dim = head_dim,
        .vocab_size = vocab,
        .num_experts = expert_count,
        .top_k = expert_used_count,
        .expert_intermediate_size = expert_ff,
        .rope_theta = rope,
        .rms_norm_eps = rms_eps,
    };
}

test "moe_detect: HF DeepSeek-V3 tiny config recognized" {
    const path = "../11_torch_export_verify/deepseek_v3_tiny_onnx/config.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var cfg = try hf.readFile(path, std.testing.allocator);
    defer cfg.deinit();

    const moe_cfg = try fromHfConfig(&cfg);
    try std.testing.expectEqualStrings("deepseek_v3", moe_cfg.arch);
    try std.testing.expect(moe_cfg.num_experts > 0);
}

test "moe_detect: Mixtral-like HF config would be recognized" {
    // Build a synthetic Mixtral-like config JSON in memory (no on-disk test file).
    const json =
        \\ {
        \\   "architectures": ["MixtralForCausalLM"],
        \\   "hidden_size": 4096,
        \\   "num_hidden_layers": 32,
        \\   "num_attention_heads": 32,
        \\   "num_key_value_heads": 8,
        \\   "intermediate_size": 14336,
        \\   "vocab_size": 32000,
        \\   "head_dim": 128,
        \\   "rope_theta": 1000000.0
        \\ }
    ;
    var cfg = try hf.parse(json, std.testing.allocator);
    defer cfg.deinit();
    const moe_cfg = try fromHfConfig(&cfg);
    try std.testing.expectEqualStrings("mixtral", moe_cfg.arch);
    try std.testing.expectEqual(@as(u32, 4096), moe_cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 32), moe_cfg.num_layers);
}

test "moe_detect: dense config not misclassified as MoE" {
    const path = "../11_torch_export_verify/qwen2_dynamic_onnx/config.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var cfg = try hf.readFile(path, std.testing.allocator);
    defer cfg.deinit();
    try std.testing.expectError(DetectError.UnsupportedArchitecture, fromHfConfig(&cfg));
}
