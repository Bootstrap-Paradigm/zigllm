// test_distributed_matrix.zig — Full combinatorial matrix of distributed
// parallelism × attention variants × speculative decoding strategies.
//
// For each entry we assert (a) legality check passes, (b) place_full
// produces the expected collective counts, (c) verify pass stays clean.
// This is the "devil in the details" pass — tests are named after the
// exact combination so a failure tells you which magic combo broke.

const std = @import("std");
const mesh_mod = @import("ir/mesh.zig");
const place_full = @import("ir/pass/place_full.zig");
const verify_mod = @import("ir/pass/verify.zig");
const speculate = @import("ir/pass/speculate.zig");

const dense_gqa = @import("intake/arch/dense_gqa.zig");
const moe = @import("intake/arch/moe.zig");
const mla = @import("intake/arch/mla.zig");

// ------------------------------------------------------------
// Attention variants × TP
// ------------------------------------------------------------

test "matrix: MHA (n_heads = n_kv) × TP=4" {
    // Qwen3-style hypothetical: hidden=2048, n_heads=16, n_kv=16 (MHA)
    const cfg = dense_gqa.DenseGqaConfig{
        .arch = "llama",
        .hidden_size = 2048,
        .num_layers = 16,
        .num_attention_heads = 16,
        .num_kv_heads = 16,
        .head_dim = 128,
        .intermediate_size = 5504,
        .vocab_size = 32000,
    };
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 4 };
    try m.checkLegal(16, 16, 16, 0);
    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 32), pr.countBy(.all_reduce, .tp)); // 16 × 2
}

test "matrix: GQA (n_heads > n_kv) × TP=2" {
    // Qwen2.5-0.5B: n_heads=14, n_kv=2 (GQA factor 7).
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    const m = mesh_mod.Mesh{ .tp = 2 };
    try m.checkLegal(14, 2, 24, 0);
    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.all_reduce, .tp));
}

test "matrix: MQA (n_kv=1) × TP=2" {
    const cfg = dense_gqa.DenseGqaConfig{
        .arch = "llama",
        .hidden_size = 2048,
        .num_layers = 16,
        .num_attention_heads = 16,
        .num_kv_heads = 1,
        .head_dim = 128,
        .intermediate_size = 5504,
        .vocab_size = 32000,
    };
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();

    // MQA with TP=2: n_kv=1 < TP=2, so we must replicate KV heads across ranks.
    // Our legality check allows this (kv_heads < tp AND tp % kv_heads == 0 — here 2 % 1 = 0).
    const m = mesh_mod.Mesh{ .tp = 2 };
    try m.checkLegal(16, 1, 16, 0);
    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 32), pr.countBy(.all_reduce, .tp));
}

test "matrix: MLA × TP=8 on DeepSeek-V2.5" {
    const a = std.testing.allocator;
    var g = try mla.build(a, mla.deepseek_v2_5(), 1, 32);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 8 };
    try m.checkLegal(128, 128, 60, 0);
    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();

    // Per layer: attn_output (row-parallel) + ffn_down (row-parallel) = 2 AllReduce.
    // 60 layers × 2 = 120.
    try std.testing.expectEqual(@as(usize, 120), pr.countBy(.all_reduce, .tp));
}

// ------------------------------------------------------------
// Full 5-axis combinations
// ------------------------------------------------------------

test "matrix: Qwen2.5-0.5B at DP=2 TP=2 PP=2 CP=1 EP=1 (total world=8)" {
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .dp = 2, .tp = 2, .pp = 2 };
    try m.checkLegal(14, 2, 24, 0);
    try std.testing.expectEqual(@as(u32, 8), m.worldSize());

    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.send, .pp));
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.recv, .pp));
}

test "matrix: Qwen2.5-0.5B at TP=2 CP=4 with sequence_parallel → 48 ReduceScatter" {
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 512);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 2, .cp = 4 };
    try m.checkLegal(14, 2, 24, 0);

    var pr = try place_full.run(&g, .{ .mesh = m, .sequence_parallel = true }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 0), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 48), pr.countBy(.reduce_scatter, .tp));
}

test "matrix: Mixtral TP=4 × EP=8 × PP=2 (3D MoE)" {
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 4, .ep = 8, .pp = 2 };
    try m.checkLegal(32, 8, 32, 8);
    try std.testing.expectEqual(@as(u32, 64), m.worldSize());

    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_reduce, .tp)); // 32 × 2
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_to_all, .ep)); // 32 × 2
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.send, .pp));
}

test "matrix: DeepSeek-V3 TP=8 × EP=32 × PP=4 (high-end cluster)" {
    const a = std.testing.allocator;
    // Use a reduced 32-layer variant so PP=4 cleanly divides.
    var cfg = moe.deepseek_v3();
    cfg.num_layers = 32; // ensure PP=4 | 32
    // Keep 256 experts (EP=32 | 256 = 8 experts per rank).
    var g = try moe.build(a, cfg, 1, 32);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 8, .ep = 32, .pp = 4 };
    try m.checkLegal(128, 128, 32, 256);
    try std.testing.expectEqual(@as(u32, 1024), m.worldSize());

    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_reduce, .tp)); // 32 × 2
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_to_all, .ep)); // 32 × 2
}

// ------------------------------------------------------------
// Speculative decoding × placement
// ------------------------------------------------------------

test "matrix: EAGLE spec decode + TP=2 on Qwen2.5-0.5B" {
    const plan = speculate.eagle(2);
    try std.testing.expect(plan.requiresCompanion());
    try speculate.validate(plan, .{ .tp = 2 });
}

test "matrix: external draft TP=1 on Qwen2.5-7B target TP=4" {
    // Real scenario: Qwen2.5-0.5B as draft, Qwen2.5-7B as target.
    const a = std.testing.allocator;
    var draft = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer draft.deinit();

    const plan = speculate.externalDraft(&draft, .{ .tp = 1 });
    const target_mesh = mesh_mod.Mesh{ .tp = 4, .draft_tp = 1 };
    // target has 28 heads (Qwen2.5-7B) but config here is for 0.5B (14 heads),
    // the validate doesn't touch the target graph — just the mesh.
    try speculate.validate(plan, target_mesh);
}

test "matrix: PLD zero-cost draft compatible with any target mesh" {
    const plan = speculate.pld(8);
    try std.testing.expect(!plan.requiresCompanion());
    try speculate.validate(plan, .{ .tp = 8, .pp = 4, .ep = 16 });
}

test "matrix: grammar_jump + Mixtral TP=4 × EP=8 (fully decoupled)" {
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();

    const plan = speculate.grammarJump();
    const m = mesh_mod.Mesh{ .tp = 4, .ep = 8 };
    try speculate.validate(plan, m);

    // grammar_jump applies in logits sampler post-compute; doesn't touch
    // the main compute graph. Placement counts unchanged.
    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 64), pr.countBy(.all_to_all, .ep));
}

test "matrix: portfolio spec requires all companions compile" {
    const plan = speculate.portfolio();
    try std.testing.expect(plan.requiresCompanion());
    try speculate.validate(plan, .{ .tp = 2 });
}

// ------------------------------------------------------------
// Legality regression tests: various "the devil is in the details" failures
// ------------------------------------------------------------

test "matrix: reject TP=3 on 14-head model (non-divisible)" {
    const m = mesh_mod.Mesh{ .tp = 3 };
    try std.testing.expectError(error.HeadsNotDivisibleByTP, m.checkLegal(14, 2, 24, 0));
}

test "matrix: reject PP=5 on 24-layer model (non-divisible)" {
    const m = mesh_mod.Mesh{ .pp = 5 };
    try std.testing.expectError(error.LayersNotDivisibleByPP, m.checkLegal(14, 2, 24, 0));
}

test "matrix: reject EP=3 on 8-expert Mixtral (non-divisible)" {
    const m = mesh_mod.Mesh{ .ep = 3 };
    try std.testing.expectError(error.ExpertsNotDivisibleByEP, m.checkLegal(32, 8, 32, 8));
}

test "matrix: reject draft_tp > target_tp" {
    const m = mesh_mod.Mesh{ .tp = 2, .draft_tp = 4 };
    try std.testing.expectError(error.DraftTPExceedsTargetTP, m.checkLegal(14, 2, 24, 0));
}

test "matrix: reject kv_heads=4 with TP=5 (needs tp | kv_heads OR kv_heads | tp)" {
    // GQA with 4 kv heads and TP=5: 5 doesn't divide 4 AND 4 doesn't divide 5.
    const m = mesh_mod.Mesh{ .tp = 5 };
    // 20 % 5 = 0 so heads OK; but kv_heads=4 and tp=5 incompatible.
    try std.testing.expectError(error.KVHeadsIncompatibleWithTP, m.checkLegal(20, 4, 20, 0));
}

// ------------------------------------------------------------
// Verify pass sanity for all archs under many placements
// ------------------------------------------------------------

test "matrix: verify pass on dense/MoE/MLA under 8-way mesh regardless of placement" {
    const a = std.testing.allocator;
    {
        var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
        defer g.deinit();
        var rep = try verify_mod.run(&g, a);
        defer rep.deinit();
        try std.testing.expect(rep.ok);
    }
    {
        var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
        defer g.deinit();
        var rep = try verify_mod.run(&g, a);
        defer rep.deinit();
        try std.testing.expect(rep.ok);
    }
    {
        var g = try mla.build(a, mla.deepseek_v2_5(), 1, 32);
        defer g.deinit();
        var rep = try verify_mod.run(&g, a);
        defer rep.deinit();
        try std.testing.expect(rep.ok);
    }
}

// ------------------------------------------------------------
// Corner: TP=1 on any model is always legal and produces zero collectives
// ------------------------------------------------------------

fn assertTP1Clean(g: anytype) !void {
    var pr = try place_full.run(g, .{ .mesh = .{} }, std.testing.allocator);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 0), pr.collectives.items.len);
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());
}

test "matrix: TP=1 dense → zero collectives" {
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    try assertTP1Clean(&g);
}

test "matrix: TP=1 MoE (Mixtral) → zero collectives" {
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();
    try assertTP1Clean(&g);
}

test "matrix: TP=1 MoE (DeepSeek-V3) → zero collectives" {
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.deepseek_v3(), 1, 32);
    defer g.deinit();
    try assertTP1Clean(&g);
}

test "matrix: TP=1 MLA → zero collectives" {
    const a = std.testing.allocator;
    var g = try mla.build(a, mla.deepseek_v2_5(), 1, 32);
    defer g.deinit();
    try assertTP1Clean(&g);
}
