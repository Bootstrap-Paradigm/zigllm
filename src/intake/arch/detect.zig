// detect.zig — GGUF metadata / HF config → DenseGqaConfig.
//
// The heart of P1 (Feature Lattice compatibility) + P4 (Precondition
// matching): infer the model config from whatever source the user brings.
// Both paths must produce the same DenseGqaConfig → same logical_program_id
// → same Pipeline object, making cross-frontend equivalence testable.
//
// Supported arch strings:
//   GGUF general.architecture: "llama", "qwen2", "qwen3", "gemma3", "mistral"
//   HF architectures[0]:       "LlamaForCausalLM", "Qwen2ForCausalLM",
//                              "Qwen3ForCausalLM", "Gemma3ForCausalLM",
//                              "MistralForCausalLM"
// Unknown → error.UnsupportedArchitecture, Constraint Registry surfaces
// the severity (plan §III P1/P4).

const std = @import("std");
const dense_gqa = @import("dense_gqa.zig");
const gguf = @import("../gguf_reader.zig");
const hf = @import("../hf_config.zig");

pub const DetectError = error{
    UnsupportedArchitecture,
    MissingField,
};

/// GGUF metadata → DenseGqaConfig. Uses `<arch>.*` standard keys.
pub fn fromGguf(meta: *const gguf.Metadata) DetectError!dense_gqa.DenseGqaConfig {
    const arch = meta.architecture() orelse return DetectError.UnsupportedArchitecture;
    const normalized = normalizeArchString(arch);
    if (!isSupported(normalized)) return DetectError.UnsupportedArchitecture;

    var key_buf: [128]u8 = undefined;
    const hidden = meta.archU32("embedding_length", &key_buf) orelse return DetectError.MissingField;
    const layers = meta.archU32("block_count", &key_buf) orelse return DetectError.MissingField;
    const heads = meta.archU32("attention.head_count", &key_buf) orelse return DetectError.MissingField;
    const kv_heads = meta.archU32("attention.head_count_kv", &key_buf) orelse heads;
    const ff = meta.archU32("feed_forward_length", &key_buf) orelse return DetectError.MissingField;

    // GGUF may encode head_dim directly (Qwen3 >=2024.12 does); otherwise derive.
    const head_dim = meta.archU32("attention.key_length", &key_buf) orelse
        (if (heads > 0) hidden / heads else 0);
    const rope_theta = meta.archF32("rope.freq_base", &key_buf) orelse 10000.0;
    const rms_eps = meta.archF32("attention.layer_norm_rms_epsilon", &key_buf) orelse 1e-6;

    // Vocab size is stored in tokenizer list length; fallback to explicit field.
    const vocab: u32 = blk: {
        if (meta.get("tokenizer.ggml.tokens")) |v| {
            if (v == .array) break :blk @intCast(v.array.length);
        }
        if (meta.archU32("vocab_size", &key_buf)) |vs| break :blk vs;
        break :blk 32000;
    };

    return .{
        .arch = normalized,
        .hidden_size = hidden,
        .num_layers = layers,
        .num_attention_heads = heads,
        .num_kv_heads = kv_heads,
        .head_dim = head_dim,
        .intermediate_size = ff,
        .vocab_size = vocab,
        .rope_theta = rope_theta,
        .rms_norm_eps = rms_eps,
    };
}

/// HF config.json → DenseGqaConfig.
pub fn fromHfConfig(cfg: *const hf.HfConfig) DetectError!dense_gqa.DenseGqaConfig {
    if (cfg.architectures.len == 0) return DetectError.UnsupportedArchitecture;
    const normalized = normalizeArchHf(cfg.architectures[0]);
    if (!isSupported(normalized)) return DetectError.UnsupportedArchitecture;

    const head_dim = if (cfg.head_dim > 0)
        cfg.head_dim
    else if (cfg.num_attention_heads > 0)
        cfg.hidden_size / cfg.num_attention_heads
    else
        return DetectError.MissingField;

    return .{
        .arch = normalized,
        .hidden_size = cfg.hidden_size,
        .num_layers = cfg.num_hidden_layers,
        .num_attention_heads = cfg.num_attention_heads,
        .num_kv_heads = cfg.num_key_value_heads,
        .head_dim = head_dim,
        .intermediate_size = cfg.intermediate_size,
        .vocab_size = cfg.vocab_size,
        .rope_theta = cfg.rope_theta,
        .rms_norm_eps = cfg.rms_norm_eps,
        .max_seq_len = cfg.max_position_embeddings,
    };
}

fn normalizeArchString(arch: []const u8) []const u8 {
    if (std.mem.eql(u8, arch, "llama")) return "llama";
    if (std.mem.eql(u8, arch, "qwen2")) return "qwen2";
    if (std.mem.eql(u8, arch, "qwen3")) return "qwen3";
    if (std.mem.eql(u8, arch, "gemma3")) return "gemma3";
    if (std.mem.eql(u8, arch, "mistral")) return "mistral";
    return arch; // pass-through
}

fn normalizeArchHf(arch: []const u8) []const u8 {
    if (std.mem.eql(u8, arch, "Qwen2ForCausalLM")) return "qwen2";
    if (std.mem.eql(u8, arch, "Qwen3ForCausalLM")) return "qwen3";
    if (std.mem.eql(u8, arch, "LlamaForCausalLM")) return "llama";
    if (std.mem.eql(u8, arch, "Gemma3ForCausalLM")) return "gemma3";
    if (std.mem.eql(u8, arch, "MistralForCausalLM")) return "mistral";
    return arch;
}

fn isSupported(arch: []const u8) bool {
    const supported = [_][]const u8{ "llama", "qwen2", "qwen3", "gemma3", "mistral" };
    for (supported) |s| if (std.mem.eql(u8, arch, s)) return true;
    return false;
}

test "detect: GGUF Qwen2.5-0.5B → DenseGqaConfig" {
    const path = "../../models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var meta = try gguf.readFile(path, std.testing.allocator);
    defer meta.deinit();

    const cfg = try fromGguf(&meta);
    try std.testing.expectEqualStrings("qwen2", cfg.arch);
    try std.testing.expectEqual(@as(u32, 24), cfg.num_layers);
    try std.testing.expectEqual(@as(u32, 896), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 14), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 2), cfg.num_kv_heads);
    try std.testing.expectEqual(@as(u32, 64), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 4864), cfg.intermediate_size);
    try std.testing.expectEqual(@as(u32, 151936), cfg.vocab_size);
    try std.testing.expectApproxEqAbs(@as(f32, 1000000.0), cfg.rope_theta, 1.0);
}

test "detect: GGUF SmolLM → DenseGqaConfig" {
    const path = "../../models/gguf/SmolLM-135M-Instruct.Q4_K_M.gguf";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var meta = try gguf.readFile(path, std.testing.allocator);
    defer meta.deinit();

    const cfg = try fromGguf(&meta);
    try std.testing.expectEqualStrings("llama", cfg.arch);
    try std.testing.expectEqual(@as(u32, 30), cfg.num_layers);
    try std.testing.expectEqual(@as(u32, 576), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 9), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 3), cfg.num_kv_heads);
}

test "detect: GGUF Qwen2.5-1.5B → DenseGqaConfig" {
    const path = "../../models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var meta = try gguf.readFile(path, std.testing.allocator);
    defer meta.deinit();
    const cfg = try fromGguf(&meta);
    try std.testing.expectEqualStrings("qwen2", cfg.arch);
    try std.testing.expectEqual(@as(u32, 28), cfg.num_layers);
    try std.testing.expectEqual(@as(u32, 1536), cfg.hidden_size);
}

test "detect: HF Qwen2 config → DenseGqaConfig" {
    const path = "../11_torch_export_verify/qwen2_dynamic_onnx/config.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var cfg_hf = try hf.readFile(path, std.testing.allocator);
    defer cfg_hf.deinit();

    const cfg = try fromHfConfig(&cfg_hf);
    try std.testing.expectEqualStrings("qwen2", cfg.arch);
    try std.testing.expectEqual(@as(u32, 896), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 4864), cfg.intermediate_size);
}
