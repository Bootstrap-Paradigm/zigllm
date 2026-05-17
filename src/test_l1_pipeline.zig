// test_l1_pipeline.zig — L₁ end-to-end smoke test.
//
// Exercises the full Compile-time proof pipeline on Qwen2.5-0.5B:
//   arch builder → Graph → classify → schedule → DispatchPlan → artifact round-trip.
// This verifies L₁ deliverables (per plan mossy-petting-zephyr.md Phase L₁)
// on a real model config, not just toy 2-op graphs.
//
// Acceptance: Dense frontier reaches .artifact_closure.

const std = @import("std");
const tensor = @import("ir/tensor.zig");
const graph_mod = @import("ir/graph.zig");
const ops = @import("ir/ops.zig");
const classify_mod = @import("ir/pass/classify.zig");
const schedule_mod = @import("ir/pass/schedule.zig");
const dispatch_plan_mod = @import("artifact/dispatch_plan.zig");
const dense_gqa = @import("intake/arch/dense_gqa.zig");

test "L1 end-to-end: Qwen2.5-0.5B full pipeline" {
    const a = std.testing.allocator;
    const cfg = dense_gqa.qwen25_0_5B();

    // 1. Frontend / arch builder → Graph
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 267), g.nodeCount());

    // 2. Classify pass → Algebraic Signature per node
    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    try std.testing.expectEqual(@as(usize, 267), cls.per_node.len);

    // Expected signature structure (one Dense-GQA layer):
    //   rms_norm=R, qkv_proj_fused=F, rope=P, attention=F, o_proj(matmul)=C,
    //   residual(add)=P, rms_norm=R, gate_up_fused=F, swiglu=F, down(matmul)=C,
    //   residual(add)=P → "RFPFCPRFFCP" per layer (11 chars × 24 layers)
    // plus embedding=D at start, final rms=R and lm_head=C at end.
    try std.testing.expectEqual(@as(u8, 'D'), cls.per_node[0]); // embedding
    try std.testing.expectEqual(@as(u8, 'C'), cls.per_node[266]); // lm_head matmul
    try std.testing.expectEqual(@as(u8, 'R'), cls.per_node[265]); // final rms_norm
    try std.testing.expectEqual(@as(u8, 'R'), cls.per_node[1]); // first layer attn_norm

    // 3. Schedule pass → DispatchPlan
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 267), plan.entries.len);

    // Every entry has a kernel_id (stub lookup - will become PCKC registry in L₂)
    for (plan.entries) |e| {
        try std.testing.expect(e.kernel_id.len > 0);
    }

    // 4. Artifact write round-trip
    var buf: [65536]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try dispatch_plan_mod.writeTo(plan, fbs.writer());
    try std.testing.expect(fbs.getWritten().len > 0);

    var read_fbs = std.io.fixedBufferStream(fbs.getWritten());
    const header = try dispatch_plan_mod.readHeader(read_fbs.reader(), a);
    defer a.free(header.logical_program_id);
    try std.testing.expectEqual(dispatch_plan_mod.VERSION, header.version);
    try std.testing.expectEqual(@as(u32, 267), header.entry_count);
    try std.testing.expect(std.mem.indexOf(u8, header.logical_program_id, "qwen2_h896_l24") != null);
}

test "L1: SmolLM-135M pipeline" {
    const a = std.testing.allocator;
    const cfg = dense_gqa.smollm_135M();
    var g = try dense_gqa.build(a, cfg, 1, 64);
    defer g.deinit();

    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();

    // SmolLM 30 layers + 1 embed + 1 final_norm + 1 lm_head = 333
    try std.testing.expectEqual(@as(usize, 333), plan.entries.len);
    try std.testing.expect(std.mem.indexOf(u8, plan.logical_program_id, "llama_h576_l30") != null);
}

test "L1: logical_program_id stable across different (batch, seq)" {
    // Cross-frontend equivalence cornerstone: same arch + config → same logical_program_id,
    // regardless of which ShapeBucket instantiates it or which frontend feeds it.
    const a = std.testing.allocator;
    const cfg = dense_gqa.qwen25_0_5B();

    var g_b1_s128 = try dense_gqa.build(a, cfg, 1, 128);
    defer g_b1_s128.deinit();
    var g_b4_s512 = try dense_gqa.build(a, cfg, 4, 512);
    defer g_b4_s512.deinit();
    var g_b8_s2048 = try dense_gqa.build(a, cfg, 8, 2048);
    defer g_b8_s2048.deinit();

    try std.testing.expectEqualStrings(g_b1_s128.logical_program_id, g_b4_s512.logical_program_id);
    try std.testing.expectEqualStrings(g_b4_s512.logical_program_id, g_b8_s2048.logical_program_id);

    // But dispatch plans are different (bucket-specific)
    var cls1 = try classify_mod.run(&g_b1_s128, a);
    defer cls1.deinit();
    var cls2 = try classify_mod.run(&g_b4_s512, a);
    defer cls2.deinit();
    try std.testing.expectEqualStrings(cls1.global_signature, cls2.global_signature); // topology same
}
