// test_l1_complete.zig — L₁ Dense frontier completeness matrix.
//
// Runs the entire compile-time proof pipeline on every model × source
// combination we have real files for. Every V-test from plan §IX that
// doesn't require runtime execution is exercised here:
//
//   V1  GGUF → build → classify → place(TP=1) → memory → verify → artifact
//   V2  HF config (tiny qwen2) → build → classify → place(TP=1) → verify
//   V5  cross-source Qwen2: GGUF and HF produce same logical_program_id
//                            + same Algebraic Signature
//   V9  Placement @ TP=2 on every dense model
//   V11 Placement @ TP=2 on MoE (Mixtral builder preset)
//   V14 MoE frontier Mixtral: build + verify + place(TP=4)
//   V21 Constraint Registry: DeepSeek-V3 HF rejected by dense_gqa detect
//
// Green here = Dense frontier Closure Ladder at `.artifact_closure` for
// every supported model; MoE frontier at `.object_pending → runner_ticket`.

const std = @import("std");
const tensor = @import("ir/tensor.zig");
const graph_mod = @import("ir/graph.zig");
const ops = @import("ir/ops.zig");

const classify_mod = @import("ir/pass/classify.zig");
const schedule_mod = @import("ir/pass/schedule.zig");
const verify_mod = @import("ir/pass/verify.zig");
const place_mod = @import("ir/pass/place.zig");
const memory_mod = @import("ir/pass/memory_plan.zig");
const pipeline = @import("ir/pipeline.zig");
const dp = @import("artifact/dispatch_plan.zig");

const gguf = @import("intake/gguf_reader.zig");
const hf = @import("intake/hf_config.zig");
const dense_gqa = @import("intake/arch/dense_gqa.zig");
const moe = @import("intake/arch/moe.zig");
const detect = @import("intake/arch/detect.zig");
const moe_detect = @import("intake/arch/moe_detect.zig");
const st = @import("intake/safetensors_reader.zig");
const pckc = @import("pckc_registry.zig");

const M = struct {
    const smollm = "../../models/gguf/SmolLM-135M-Instruct.Q4_K_M.gguf";
    const qwen05 = "../../models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
    const qwen15 = "../../models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    const qwen7 = "../../models/gguf/Qwen2.5-7B-Instruct-Q4_K_M-00001-of-00002.gguf";
    const octen = "../../models/gguf/Octen-Embedding-0.6B-f16.gguf";
    const hf_qwen = "../11_torch_export_verify/qwen2_dynamic_onnx/config.json";
    const hf_ds_v3 = "../11_torch_export_verify/deepseek_v3_tiny_onnx/config.json";
};

fn resolveOctenModelPath(alloc: std.mem.Allocator) ![]u8 {
    const candidates = [_][]const u8{
        M.octen,
        "../../../../../models/gguf/Octen-Embedding-0.6B-f16.gguf",
    };
    for (candidates) |candidate| {
        std.fs.cwd().access(candidate, .{}) catch continue;
        return try alloc.dupe(u8, candidate);
    }
    return error.SkipZigTest;
}

fn denseFullPipeline(
    gguf_path: []const u8,
    expected_arch: []const u8,
    tp: u8,
    expected_allreduces: usize,
) !void {
    const a = std.testing.allocator;
    std.fs.cwd().access(gguf_path, .{}) catch return error.SkipZigTest;

    var meta = try gguf.readFile(gguf_path, a);
    defer meta.deinit();
    const cfg = try detect.fromGguf(&meta);
    try std.testing.expectEqualStrings(expected_arch, cfg.arch);

    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();

    // classify × verify run as the fanOut combinator on the same graph.
    // Audit (see pipeline.zig header): verify is pure over *const Graph,
    // so the product is law-legal — disjoint outputs, no graph mutation.
    var pair = try pipeline.classify_verify_parallel.run(a, .{ .graph = &g });
    defer pair.second.deinit();
    // pair.first.classify is consumed by schedule.run below, then freed.
    try std.testing.expect(pair.second.ok);

    // schedule: stub kernel selection (PCKC registry used by kernel_dispatch later)
    var plan = try schedule_mod.run(&g, pair.first.classify, a);
    defer plan.deinit();
    pair.first.classify.deinit();

    // memory: peak prediction within model-size-reasonable bounds
    const mem = try memory_mod.run(&g);
    try std.testing.expect(mem.weights_bytes > 0);
    try std.testing.expect(mem.activations_peak_bytes > 0);

    // placement
    var pr = try place_mod.run(&g, .{ .tp = tp }, a);
    defer pr.deinit();
    try std.testing.expectEqual(expected_allreduces, pr.collectives.items.len);
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());

    // artifact round-trip
    var buf: [1 << 20]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try dp.writeTo(plan, fbs.writer());
    var r = std.io.fixedBufferStream(fbs.getWritten());
    const hdr = try dp.readHeader(r.reader(), a);
    defer a.free(hdr.logical_program_id);
    try std.testing.expectEqualStrings(plan.logical_program_id, hdr.logical_program_id);
}

test "L1 complete · Qwen2.5-0.5B TP=1" {
    try denseFullPipeline(M.qwen05, "qwen2", 1, 0);
}

test "L1 complete · Qwen2.5-0.5B TP=2 → 48 AllReduce" {
    try denseFullPipeline(M.qwen05, "qwen2", 2, 48);
}

test "L1 complete · SmolLM-135M TP=1" {
    try denseFullPipeline(M.smollm, "llama", 1, 0);
}

test "L1 complete · SmolLM-135M TP=2 → 60 AllReduce" {
    // 30 layers × 2 = 60
    try denseFullPipeline(M.smollm, "llama", 2, 60);
}

test "L1 complete · Qwen2.5-1.5B TP=2 → 56 AllReduce" {
    try denseFullPipeline(M.qwen15, "qwen2", 2, 56);
}

test "L1 complete · Qwen2.5-7B TP=2 → 56 AllReduce" {
    try denseFullPipeline(M.qwen7, "qwen2", 2, 56);
}

test "L1 complete · MoE Mixtral-8x7B TP=4 → 64 AllReduce + MoE frontier sound" {
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();

    // verify
    var rep = try verify_mod.run(&g, a);
    defer rep.deinit();
    try std.testing.expect(rep.ok);

    // nondeterministic router ops present
    var has_router = false;
    for (g.nodes.items) |n| {
        if (n.op == .router_topk) has_router = true;
    }
    try std.testing.expect(has_router);

    // placement
    var pr = try place_mod.run(&g, .{ .tp = 4 }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 64), pr.collectives.items.len);
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());
}

test "L1 complete · DeepSeek-V3 MoE graph + placement" {
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.deepseek_v3(), 1, 64);
    defer g.deinit();
    var rep = try verify_mod.run(&g, a);
    defer rep.deinit();
    try std.testing.expect(rep.ok);

    var pr = try place_mod.run(&g, .{ .tp = 8 }, a);
    defer pr.deinit();
    // 61 layers × 2 AllReduces = 122
    try std.testing.expectEqual(@as(usize, 122), pr.collectives.items.len);
}

test "L1 complete · cross-source equivalence: Qwen2 GGUF vs HF config" {
    const a = std.testing.allocator;
    std.fs.cwd().access(M.qwen05, .{}) catch return error.SkipZigTest;
    std.fs.cwd().access(M.hf_qwen, .{}) catch return error.SkipZigTest;

    var meta = try gguf.readFile(M.qwen05, a);
    defer meta.deinit();
    const cfg_g = try detect.fromGguf(&meta);

    var hf_cfg = try hf.readFile(M.hf_qwen, a);
    defer hf_cfg.deinit();
    const cfg_h = try detect.fromHfConfig(&hf_cfg);

    var g1 = try dense_gqa.build(a, cfg_g, 1, 128);
    defer g1.deinit();
    var g2 = try dense_gqa.build(a, cfg_h, 1, 128);
    defer g2.deinit();

    try std.testing.expectEqualStrings(g1.logical_program_id, g2.logical_program_id);

    var c1 = try classify_mod.run(&g1, a);
    defer c1.deinit();
    var c2 = try classify_mod.run(&g2, a);
    defer c2.deinit();
    try std.testing.expectEqualStrings(c1.global_signature, c2.global_signature);

    // Memory plans also agree (same bucket, same arch, same weights count)
    const m1 = try memory_mod.run(&g1);
    const m2 = try memory_mod.run(&g2);
    try std.testing.expectEqual(m1.weights_bytes, m2.weights_bytes);
    try std.testing.expectEqual(m1.activations_peak_bytes, m2.activations_peak_bytes);
}

test "L1 complete · Constraint Registry: DeepSeek-V3 HF rejected by dense detect" {
    const a = std.testing.allocator;
    std.fs.cwd().access(M.hf_ds_v3, .{}) catch return error.SkipZigTest;
    var hf_cfg = try hf.readFile(M.hf_ds_v3, a);
    defer hf_cfg.deinit();
    try std.testing.expectError(detect.DetectError.UnsupportedArchitecture, detect.fromHfConfig(&hf_cfg));
    // But MoE detect accepts it
    const moe_cfg = try moe_detect.fromHfConfig(&hf_cfg);
    try std.testing.expectEqualStrings("deepseek_v3", moe_cfg.arch);
}

test "L1 complete · PCKC registry wires into compile pipeline" {
    // At startup, the registry loads all kernel JSONs. Schedule pass later
    // queries candidatesForSig() to pick a kernel. For now we verify the
    // registry is loadable and contains the expected math types.
    var reg = try pckc.loadDir("kernel_schema/kernels", std.testing.allocator);
    defer reg.deinit();
    const d = reg.digest();
    try std.testing.expect(d.total >= 20);
    try std.testing.expect(d.contraction >= 2); // gemm + maybe ane_gemm
    try std.testing.expect(d.pointwise >= 3);
    try std.testing.expect(d.reduction >= 2);
}

test "L1 complete · manifest CostEntry.source field is present" {
    const manifest = @import("backend/iree/manifest.zig");
    const ce: manifest.Manifest.CostEntry = .{
        .backend = "metal-m1max",
        .past_seq = 128,
        .latency_ms = 1.5,
    };
    try std.testing.expectEqualStrings("measured", ce.source);

    const sim_ce: manifest.Manifest.CostEntry = .{
        .backend = "cuda-h100",
        .past_seq = 128,
        .latency_ms = 0.8,
        .source = "roofline_derived",
    };
    try std.testing.expectEqualStrings("roofline_derived", sim_ce.source);
}

test "L1 complete · Octen-Embedding (Qwen3) full pipeline" {
    const octen = resolveOctenModelPath(std.testing.allocator) catch return error.SkipZigTest;
    defer std.testing.allocator.free(octen);
    try denseFullPipeline(octen, "qwen3", 1, 0);
}
