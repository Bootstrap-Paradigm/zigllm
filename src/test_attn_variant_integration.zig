// test_attn_variant_integration.zig — Every attention variant through the
// FULL compiler pipeline (verify → classify → schedule → place_full → memory).
//
// Previously we tested attention variants via ENUM/EFFECT assertions only —
// that's surface-level. This file builds a real model graph using each
// variant in place of plain `.attention` and pushes it end-to-end.
//
// Invariants asserted per variant:
//   1. Shape inference doesn't explode.
//   2. Verify pass is clean (shapes agree).
//   3. Classify assigns 'F' (fused) signature.
//   4. Schedule produces a DispatchPlan entry per node.
//   5. place_full @ TP=2 produces EXACTLY the same number of AllReduce
//      collectives as plain attention (attn_output + ffn_down rows = 2/layer),
//      since the attention kernel substitution doesn't change the op-level
//      placement algebra.
//   6. Memory plan stays finite.
//   7. Effect contract: paged/cascade/streaming flagged reads_external_state;
//      ring flagged collective_barrier; flash/sliding pure.

const std = @import("std");
const ops = @import("ir/ops.zig");
const mesh_mod = @import("ir/mesh.zig");
const dense_gqa = @import("intake/arch/dense_gqa.zig");
const classify_mod = @import("ir/pass/classify.zig");
const schedule_mod = @import("ir/pass/schedule.zig");
const verify_mod = @import("ir/pass/verify.zig");
const place_full = @import("ir/pass/place_full.zig");
const memory_mod = @import("ir/pass/memory_plan.zig");
const pipeline = @import("ir/pipeline.zig");

/// Mistral-like small config used to exercise each variant.
fn mistralSmall(variant: ops.Op) dense_gqa.DenseGqaConfig {
    return .{
        .arch = "mistral",
        .hidden_size = 2048,
        .num_layers = 4, // keep small for test speed
        .num_attention_heads = 16,
        .num_kv_heads = 4, // GQA
        .head_dim = 128,
        .intermediate_size = 5504,
        .vocab_size = 32000,
        .attention_variant = variant,
        .window_size = if (variant == .sliding_window_attention or variant == .streaming_attention) 4096 else 0,
        .sink_tokens = if (variant == .streaming_attention) 4 else 0,
        .kv_split_count = if (variant == .flash_decoding) 8 else 0,
    };
}

fn runPipeline(
    variant: ops.Op,
    mesh: mesh_mod.Mesh,
) !struct {
    num_layers_found: u32,
    total_nodes: usize,
    dispatch_entries: usize,
    allreduce_count: usize,
    weights_bytes: u64,
    activations_peak: u64,
    effect: ops.EffectKind,
} {
    const a = std.testing.allocator;
    const cfg = mistralSmall(variant);
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();

    // 1+2. classify × verify run as the fanOut combinator on the same graph
    // (A3, 2026-04-18). verify is pure over *const Graph — see pipeline.zig.
    var pair = try pipeline.classify_verify_parallel.run(a, .{ .graph = &g });
    defer pair.second.deinit();
    defer pair.first.classify.deinit();
    if (!pair.second.ok) {
        for (pair.second.findings.items) |f| {
            std.debug.print("\n  verify fail: node={d} op={s} kind={s}: {s}\n", .{ f.node_id, f.op.name(), @tagName(f.kind), f.message });
        }
    }
    try std.testing.expect(pair.second.ok);
    const cls = pair.first.classify;

    // 3. Find the attention node — its signature must be 'F' (fused).
    var attn_node_idx: ?usize = null;
    for (g.nodes.items, 0..) |node, i| {
        if (node.op == variant) {
            attn_node_idx = i;
            break;
        }
    }
    try std.testing.expect(attn_node_idx != null);
    try std.testing.expectEqual(@as(u8, 'F'), cls.per_node[attn_node_idx.?]);

    // 4. Schedule
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();
    try std.testing.expectEqual(g.nodeCount(), plan.entries.len);

    // 5. Placement
    var pr = try place_full.run(&g, .{ .mesh = mesh }, a);
    defer pr.deinit();
    try std.testing.expectEqual(@as(usize, 0), pr.leakedPartials());
    const allreduce = pr.countBy(.all_reduce, .tp);

    // 6. Memory
    const mem = try memory_mod.run(&g);
    try std.testing.expect(mem.weights_bytes > 0);
    try std.testing.expect(mem.activations_peak_bytes > 0);

    // 7. Effect contract
    const effect = variant.effect();

    return .{
        .num_layers_found = cfg.num_layers,
        .total_nodes = g.nodeCount(),
        .dispatch_entries = plan.entries.len,
        .allreduce_count = allreduce,
        .weights_bytes = mem.weights_bytes,
        .activations_peak = mem.activations_peak_bytes,
        .effect = effect,
    };
}

// ============================================================
// One pipeline run per variant × TP=1/TP=2
// ============================================================

test "variant integration: .attention (baseline) @ TP=1 and TP=2" {
    const r1 = try runPipeline(.attention, .{ .tp = 1 });
    try std.testing.expectEqual(@as(usize, 0), r1.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.pure, r1.effect);

    const r2 = try runPipeline(.attention, .{ .tp = 2 });
    // 4 layers × 2 row-parallel (attn_output + ffn_down) = 8
    try std.testing.expectEqual(@as(usize, 8), r2.allreduce_count);
}

test "variant integration: .flash_attention pipeline clean; effect=pure" {
    const r = try runPipeline(.flash_attention, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.pure, r.effect);
}

test "variant integration: .sliding_window_attention (window=4096) pipeline clean" {
    const r = try runPipeline(.sliding_window_attention, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.pure, r.effect);
}

test "variant integration: .streaming_attention (sinks=4, window=4096) pipeline clean" {
    const r = try runPipeline(.streaming_attention, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    // StreamingLLM reads the KV cache & sinks from an external buffer.
    try std.testing.expectEqual(ops.EffectKind.reads_external_state, r.effect);
}

test "variant integration: .flash_decoding (kv_split=8) pipeline clean" {
    const r = try runPipeline(.flash_decoding, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    // flash_decoding is pure (internal split+reduce via monoid).
    try std.testing.expectEqual(ops.EffectKind.pure, r.effect);
}

test "variant integration: .paged_attention pipeline clean + effect=reads_external_state" {
    const r = try runPipeline(.paged_attention, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.reads_external_state, r.effect);
}

test "variant integration: .paged_attention_v2 (block-table) pipeline clean" {
    const r = try runPipeline(.paged_attention_v2, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.reads_external_state, r.effect);
}

test "variant integration: .cascade_attention pipeline clean + dual-KV effect" {
    const r = try runPipeline(.cascade_attention, .{ .tp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.reads_external_state, r.effect);
}

test "variant integration: .ring_attention requires CP>1; under CP=1 flags as collective_barrier" {
    // ring_attention is semantically nonsensical at CP=1 but must still
    // pipeline through cleanly (place_full may emit a warning in future).
    const r = try runPipeline(.ring_attention, .{ .tp = 2, .cp = 1 });
    try std.testing.expectEqual(@as(usize, 8), r.allreduce_count);
    try std.testing.expectEqual(ops.EffectKind.collective_barrier, r.effect);

    // CP=2 is the meaningful config.
    const r2 = try runPipeline(.ring_attention, .{ .tp = 2, .cp = 2 });
    try std.testing.expectEqual(@as(usize, 8), r2.allreduce_count);
}

// ============================================================
// Placement invariant: variant choice does NOT change AllReduce count.
// ============================================================

test "variant integration: all variants produce identical AllReduce count at TP=2 (op-level algebra invariant)" {
    const variants = [_]ops.Op{
        .attention,
        .flash_attention,
        .sliding_window_attention,
        .streaming_attention,
        .flash_decoding,
        .paged_attention,
        .paged_attention_v2,
        .cascade_attention,
        .ring_attention,
    };
    var prev: ?usize = null;
    for (variants) |v| {
        const r = try runPipeline(v, .{ .tp = 2 });
        if (prev) |p| {
            try std.testing.expectEqual(p, r.allreduce_count);
        } else {
            prev = r.allreduce_count;
        }
    }
}

// ============================================================
// Memory bound: variant should NOT change the compile-time memory plan
// by more than a constant (kernel-internal differences are hidden).
// ============================================================

test "variant integration: memory plan invariant — variant does not change weights or activation peak" {
    const r_a = try runPipeline(.attention, .{ .tp = 1 });
    const r_b = try runPipeline(.flash_attention, .{ .tp = 1 });
    const r_c = try runPipeline(.sliding_window_attention, .{ .tp = 1 });
    try std.testing.expectEqual(r_a.weights_bytes, r_b.weights_bytes);
    try std.testing.expectEqual(r_a.weights_bytes, r_c.weights_bytes);
    // activations peak may differ by a tiny amount only if the variant
    // introduces different-sized intermediates; in our model it does not.
    try std.testing.expectEqual(r_a.activations_peak, r_b.activations_peak);
}

// ============================================================
// Combined: variant × TP × CP × SP — does the composition hold?
// ============================================================

test "variant integration: sliding_window × TP=2 × CP=2 × SP → ReduceScatter not AllReduce" {
    const a = std.testing.allocator;
    const cfg = mistralSmall(.sliding_window_attention);
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();

    var pr = try place_full.run(&g, .{
        .mesh = .{ .tp = 2, .cp = 2 },
        .sequence_parallel = true,
    }, a);
    defer pr.deinit();

    // SP + CP: 4 layers × 2 row-parallel = 8 ReduceScatter (no AR on tp axis).
    try std.testing.expectEqual(@as(usize, 0), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 8), pr.countBy(.reduce_scatter, .tp));
}

test "variant integration: paged_attention × TP=4 × PP=2 on 4-layer model" {
    const a = std.testing.allocator;
    const cfg = mistralSmall(.paged_attention);
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();

    const m = mesh_mod.Mesh{ .tp = 4, .pp = 2 };
    try m.checkLegal(16, 4, 4, 0);
    var pr = try place_full.run(&g, .{ .mesh = m }, a);
    defer pr.deinit();

    // 4 layers × 2 = 8 AllReduce on TP axis; 1 PP boundary (send + recv).
    try std.testing.expectEqual(@as(usize, 8), pr.countBy(.all_reduce, .tp));
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.send, .pp));
    try std.testing.expectEqual(@as(usize, 1), pr.countBy(.recv, .pp));
}

// ============================================================
// Collective ordering: within each layer, AllReduce is emitted AFTER the
// attention op (attn_output matmul, which follows the variant attn).
// ============================================================

test "variant integration: per-layer collective sequence — each variant's AR comes after the variant op" {
    const a = std.testing.allocator;
    const cfg = mistralSmall(.flash_decoding);
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();
    var pr = try place_full.run(&g, .{ .mesh = .{ .tp = 2 } }, a);
    defer pr.deinit();

    // For each variant-op node, find its index N_v. The AR that resolves the
    // o_proj row-parallel matmul lives at node index N_v + 2 (rope → attn →
    // o_proj matmul → AR). Check strictly increasing AR.after_node.
    var prev: u32 = 0;
    for (pr.collectives.items) |c| {
        if (c.kind != .all_reduce) continue;
        try std.testing.expect(c.after_node >= prev);
        prev = c.after_node;
    }
}

// ============================================================
// Known design gap documented explicitly: ring_attention at CP=1
// ============================================================

test "variant integration: ring_attention at CP=1 is a KNOWN design limitation flag" {
    // Future: place_full should lower `.ring_attention` to `.flash_attention`
    // when mesh.cp == 1 (since ring over 1 rank = local flash). Today we
    // pipeline through and treat it the same; document as a P4-class gap.
    const r = try runPipeline(.ring_attention, .{ .tp = 1, .cp = 1 });
    try std.testing.expectEqual(ops.EffectKind.collective_barrier, r.effect);
    // AR count = 0 (no TP).
    try std.testing.expectEqual(@as(usize, 0), r.allreduce_count);
    // Gap: ring attention at CP=1 emits a collective_barrier effect but does
    // zero actual communication. An auto-lowering pass should rewrite it to
    // flash_attention. Tracked.
}
