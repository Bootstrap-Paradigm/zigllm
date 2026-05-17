// hf_config.zig — HuggingFace config.json reader (pure Zig std.json).
//
// Extracts the fields needed to build a DenseGqaConfig. Unknown fields are
// ignored. Ties together with gguf_reader.zig: both produce the same
// architectural fingerprint (logical_program_id) when fed the same model.
//
// Supported architectures: Qwen2ForCausalLM, Qwen3ForCausalLM,
// LlamaForCausalLM, MistralForCausalLM, Gemma3ForCausalLM.

const std = @import("std");

pub const HfConfig = struct {
    architectures: [][]const u8,
    model_type: []const u8 = "",
    hidden_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    intermediate_size: u32 = 0,
    vocab_size: u32 = 0,
    max_position_embeddings: u32 = 2048,
    rope_theta: f32 = 10000.0,
    rms_norm_eps: f32 = 1e-6,
    head_dim: u32 = 0, // derived if absent
    hidden_act: []const u8 = "silu",
    tie_word_embeddings: bool = false,

    arena: *std.heap.ArenaAllocator,
    parent: std.mem.Allocator,

    pub fn deinit(self: *HfConfig) void {
        self.arena.deinit();
        self.parent.destroy(self.arena);
    }
};

pub fn readFile(path: []const u8, allocator: std.mem.Allocator) !HfConfig {
    var file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    const data = try file.readToEndAlloc(allocator, 1 << 24); // 16 MB cap
    defer allocator.free(data);
    return parse(data, allocator);
}

pub fn parse(json_bytes: []const u8, allocator: std.mem.Allocator) !HfConfig {
    const arena_ptr = try allocator.create(std.heap.ArenaAllocator);
    arena_ptr.* = std.heap.ArenaAllocator.init(allocator);
    errdefer {
        arena_ptr.deinit();
        allocator.destroy(arena_ptr);
    }
    const a = arena_ptr.allocator();

    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
    const root = parsed.value;
    if (root != .object) return error.InvalidConfig;
    const obj = root.object;

    var cfg = HfConfig{
        .architectures = &.{},
        .arena = arena_ptr,
        .parent = allocator,
    };

    // architectures: [string]
    if (obj.get("architectures")) |v| {
        if (v == .array) {
            const items = v.array.items;
            const out = try a.alloc([]const u8, items.len);
            for (items, 0..) |item, i| {
                out[i] = if (item == .string) try a.dupe(u8, item.string) else "";
            }
            cfg.architectures = out;
        }
    }
    cfg.model_type = getString(obj, "model_type", a) catch "";
    cfg.hidden_size = getU32(obj, "hidden_size") orelse 0;
    cfg.num_hidden_layers = getU32(obj, "num_hidden_layers") orelse 0;
    cfg.num_attention_heads = getU32(obj, "num_attention_heads") orelse 0;
    cfg.num_key_value_heads = getU32(obj, "num_key_value_heads") orelse cfg.num_attention_heads;
    cfg.intermediate_size = getU32(obj, "intermediate_size") orelse 0;
    cfg.vocab_size = getU32(obj, "vocab_size") orelse 0;
    cfg.max_position_embeddings = getU32(obj, "max_position_embeddings") orelse 2048;
    cfg.rope_theta = getF32(obj, "rope_theta") orelse 10000.0;
    cfg.rms_norm_eps = getF32(obj, "rms_norm_eps") orelse 1e-6;
    cfg.head_dim = getU32(obj, "head_dim") orelse
        (if (cfg.num_attention_heads > 0) cfg.hidden_size / cfg.num_attention_heads else 0);
    cfg.hidden_act = getString(obj, "hidden_act", a) catch "silu";
    cfg.tie_word_embeddings = getBool(obj, "tie_word_embeddings") orelse false;
    return cfg;
}

fn getString(obj: std.json.ObjectMap, key: []const u8, a: std.mem.Allocator) ![]const u8 {
    if (obj.get(key)) |v| {
        if (v == .string) return try a.dupe(u8, v.string);
    }
    return error.Missing;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    if (obj.get(key)) |v| {
        return switch (v) {
            .integer => |n| @intCast(n),
            .float => |f| @intFromFloat(f),
            else => null,
        };
    }
    return null;
}

fn getF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    if (obj.get(key)) |v| {
        return switch (v) {
            .integer => |n| @floatFromInt(n),
            .float => |f| @floatCast(f),
            else => null,
        };
    }
    return null;
}

fn getBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    if (obj.get(key)) |v| {
        return switch (v) {
            .bool => |b| b,
            else => null,
        };
    }
    return null;
}

test "HF config parse Qwen2" {
    const path = "../11_torch_export_verify/qwen2_dynamic_onnx/config.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var cfg = try readFile(path, std.testing.allocator);
    defer cfg.deinit();

    try std.testing.expect(cfg.architectures.len > 0);
    try std.testing.expectEqualStrings("Qwen2ForCausalLM", cfg.architectures[0]);
    try std.testing.expectEqual(@as(u32, 896), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 4864), cfg.intermediate_size);
    try std.testing.expectEqualStrings("silu", cfg.hidden_act);
}

test "HF config parse DeepSeek-V3" {
    const path = "../11_torch_export_verify/deepseek_v3_tiny_onnx/config.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var cfg = try readFile(path, std.testing.allocator);
    defer cfg.deinit();

    try std.testing.expectEqualStrings("DeepseekV3ForCausalLM", cfg.architectures[0]);
    try std.testing.expectEqualStrings("deepseek_v3", cfg.model_type);
    try std.testing.expectEqual(@as(u32, 16), cfg.hidden_size);
}
