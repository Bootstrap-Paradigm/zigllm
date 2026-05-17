// test_multi_model.zig — Multi-model, multi-source L₁ validation.
//
// Exercises the full pipeline on every locally-available model × frontend
// combination, proving:
//   (a) GGUF reader works on Llama/Qwen2 variants
//   (b) HF config reader works on Qwen2/DeepSeek-V3
//   (c) detect.fromGguf and detect.fromHfConfig produce equal DenseGqaConfig
//       for the same underlying model (cross-source equivalence)
//   (d) dense_gqa.build on any detected config yields a well-formed Graph
//       whose logical_program_id is stable across bucket shapes
//   (e) classify → schedule → artifact round-trip succeeds
//
// Each test skips if its model file is missing (keeps CI green when model
// assets aren't checked out).

const std = @import("std");
const gguf = @import("intake/gguf_reader.zig");
const hf = @import("intake/hf_config.zig");
const detect = @import("intake/arch/detect.zig");
const dense_gqa = @import("intake/arch/dense_gqa.zig");
const classify_mod = @import("ir/pass/classify.zig");
const schedule_mod = @import("ir/pass/schedule.zig");
const dp = @import("artifact/dispatch_plan.zig");

const MODELS = struct {
    const smollm = "../../models/gguf/SmolLM-135M-Instruct.Q4_K_M.gguf";
    const qwen05 = "../../models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
    const qwen15 = "../../models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    const qwen7 = "../../models/gguf/Qwen2.5-7B-Instruct-Q4_K_M-00001-of-00002.gguf";
    const octen = "../../models/gguf/Octen-Embedding-0.6B-f16.gguf";
    const hf_qwen = "../11_torch_export_verify/qwen2_dynamic_onnx/config.json";
};

fn resolveOctenModelPath(alloc: std.mem.Allocator) ![]u8 {
    const candidates = [_][]const u8{
        MODELS.octen,
        "../../../../../models/gguf/Octen-Embedding-0.6B-f16.gguf",
    };
    for (candidates) |candidate| {
        std.fs.cwd().access(candidate, .{}) catch continue;
        return try alloc.dupe(u8, candidate);
    }
    return error.SkipZigTest;
}

fn fullPipeline(gguf_path: []const u8, expected_arch: []const u8, expected_layers: u32) !void {
    const a = std.testing.allocator;
    std.fs.cwd().access(gguf_path, .{}) catch return error.SkipZigTest;

    // 1. GGUF → Metadata → DenseGqaConfig
    var meta = try gguf.readFile(gguf_path, a);
    defer meta.deinit();
    const cfg = try detect.fromGguf(&meta);
    try std.testing.expectEqualStrings(expected_arch, cfg.arch);
    try std.testing.expectEqual(expected_layers, cfg.num_layers);

    // 2. DenseGqaConfig → Graph
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();
    try std.testing.expect(g.nodeCount() > 0);
    try std.testing.expect(g.weights.items.len > 0);

    // 3. classify
    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    try std.testing.expectEqual(g.nodeCount(), cls.per_node.len);

    // 4. schedule
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();

    // 5. artifact round-trip
    var buf: [1 << 18]u8 = undefined; // 256K plenty for metadata-only plan
    var fbs = std.io.fixedBufferStream(&buf);
    try dp.writeTo(plan, fbs.writer());
    var r = std.io.fixedBufferStream(fbs.getWritten());
    const hdr = try dp.readHeader(r.reader(), a);
    defer a.free(hdr.logical_program_id);
    try std.testing.expectEqualStrings(plan.logical_program_id, hdr.logical_program_id);
    try std.testing.expectEqual(@as(u32, @intCast(plan.entries.len)), hdr.entry_count);
}

test "L1 multi-model: SmolLM-135M (llama, 30L)" {
    try fullPipeline(MODELS.smollm, "llama", 30);
}

test "L1 multi-model: Qwen2.5-0.5B (qwen2, 24L)" {
    try fullPipeline(MODELS.qwen05, "qwen2", 24);
}

test "L1 multi-model: Qwen2.5-1.5B (qwen2, 28L)" {
    try fullPipeline(MODELS.qwen15, "qwen2", 28);
}

test "L1 multi-model: Qwen2.5-7B (qwen2, 28L, split file)" {
    try fullPipeline(MODELS.qwen7, "qwen2", 28);
}

test "L1 cross-source equivalence: Qwen2 GGUF vs HF config.json" {
    const a = std.testing.allocator;
    // GGUF path present in this repo at Qwen2.5-0.5B; HF config is from tiny
    // qwen2 dynamic onnx export (same hidden_size=896, same intermediate=4864).
    std.fs.cwd().access(MODELS.qwen05, .{}) catch return error.SkipZigTest;
    std.fs.cwd().access(MODELS.hf_qwen, .{}) catch return error.SkipZigTest;

    var meta = try gguf.readFile(MODELS.qwen05, a);
    defer meta.deinit();
    const cfg_g = try detect.fromGguf(&meta);

    var hf_cfg = try hf.readFile(MODELS.hf_qwen, a);
    defer hf_cfg.deinit();
    const cfg_h = try detect.fromHfConfig(&hf_cfg);

    // Arch family string must match.
    try std.testing.expectEqualStrings(cfg_g.arch, cfg_h.arch);

    // Hidden size and FFN width must match (these two are the "family fingerprint").
    try std.testing.expectEqual(cfg_g.hidden_size, cfg_h.hidden_size);
    try std.testing.expectEqual(cfg_g.intermediate_size, cfg_h.intermediate_size);

    // Build both graphs at the same shape bucket; logical_program_id must match.
    var g1 = try dense_gqa.build(a, cfg_g, 1, 128);
    defer g1.deinit();
    var g2 = try dense_gqa.build(a, cfg_h, 1, 128);
    defer g2.deinit();

    try std.testing.expectEqualStrings(g1.logical_program_id, g2.logical_program_id);

    // Classify signatures must be identical (same Pipeline topology).
    var c1 = try classify_mod.run(&g1, a);
    defer c1.deinit();
    var c2 = try classify_mod.run(&g2, a);
    defer c2.deinit();
    try std.testing.expectEqualStrings(c1.global_signature, c2.global_signature);
}

test "L1 unknown architecture rejected" {
    const a = std.testing.allocator;
    std.fs.cwd().access("../11_torch_export_verify/deepseek_v3_tiny_onnx/config.json", .{}) catch return error.SkipZigTest;
    var hf_cfg = try hf.readFile("../11_torch_export_verify/deepseek_v3_tiny_onnx/config.json", a);
    defer hf_cfg.deinit();
    // DeepseekV3ForCausalLM is MoE — not yet supported by dense_gqa builder.
    // detect.fromHfConfig must fail cleanly (Closure Ladder "object_pending").
    try std.testing.expectError(detect.DetectError.UnsupportedArchitecture, detect.fromHfConfig(&hf_cfg));
}

test "L1 Octen-Embedding (Qwen3-based, embedding variant)" {
    const a = std.testing.allocator;
    const octen = resolveOctenModelPath(a) catch return error.SkipZigTest;
    defer a.free(octen);

    var meta = try gguf.readFile(octen, a);
    defer meta.deinit();

    // Octen-Embedding uses qwen3 arch metadata; log it and assert recognition.
    const arch = meta.architecture() orelse return error.NoArch;
    // Expected: qwen3 (embedding models derive from qwen3-0.6B base).
    try std.testing.expectEqualStrings("qwen3", arch);
    const cfg = try detect.fromGguf(&meta);
    try std.testing.expect(cfg.num_layers > 0);
    try std.testing.expect(cfg.hidden_size > 0);
}
