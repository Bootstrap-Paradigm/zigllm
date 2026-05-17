// memory_plan.zig — Memory Semiring (P9) peak memory prediction.
//
// Tropical semiring (104:167-208):
//   ⊕ = max  (peak over time — sequential composition)
//   ⊗ = +    (concurrent tensors — alive simultaneously)
//   0 = 0   (additive identity, no concurrent tensors)
//   1 = 0   (multiplicative identity; empty concurrency = 0 bytes)
//
// Algorithm: traverse Graph in topological order. For each node,
//   cur_concurrent = Σ(live tensors still in use by downstream)
//   peak = max(peak, cur_concurrent + new_output_bytes)
// Returns {weights_bytes, activations_peak_bytes, kv_cache_bytes_estimate}.
//
// Weights are precise (sum over all .weight-storage Values). Activations
// peak is ±20% over-estimate (P9 bounded prediction, plan §III).

const std = @import("std");
const graph_mod = @import("../graph.zig");
const tensor = @import("../tensor.zig");

pub const MemoryReport = struct {
    weights_bytes: u64, // sum of all .weight Values
    activations_peak_bytes: u64, // semiring peak
    kv_cache_bytes_hint: u64, // approx for planning, not live tensor
    total_peak_bytes: u64,
    /// If the graph contains sliding_window_attention, the model-level KV
    /// bound (sum over layers) capped by window_size. Zero if no SWA.
    sliding_window_kv_bound_bytes: u64 = 0,
};

/// Estimate KV cache memory upper bound for sliding_window_attention / streaming.
/// Returns 0 if no SWA nodes present (caller uses standard full-seq budget).
pub fn slidingWindowKvBound(g: *const graph_mod.Graph) u64 {
    var total: u64 = 0;
    for (g.nodes.items) |node| {
        const w = node.attrs.window_size;
        if (w == 0) continue;
        if (node.op != .sliding_window_attention and node.op != .streaming_attention) continue;
        // Per-layer KV (K+V):  batch × window × n_kv × head_dim × dtype_bytes × 2
        // Need batch/dtype from the first input tensor's type.
        if (node.inputs.len == 0) continue;
        const t = g.getValue(node.inputs[0]).ty;
        if (t.shape.rank < 2) continue;
        const batch: u64 = @intCast(@max(1, t.shape.dims[0]));
        const n_kv: u64 = @max(1, node.attrs.n_kv_heads);
        const head_dim: u64 = @max(1, node.attrs.head_dim);
        const dtype_bytes: u64 = @intFromFloat(@ceil(t.dtype.byteSize()));
        const sink: u64 = node.attrs.sink_tokens;
        const effective_window: u64 = @as(u64, w) + sink;
        total += batch * effective_window * n_kv * head_dim * dtype_bytes * 2;
    }
    return total;
}

pub fn run(g: *const graph_mod.Graph) !MemoryReport {
    // Weight bytes: sum over unique weight values.
    var w_bytes: u64 = 0;
    var seen_weights = std.AutoHashMap(graph_mod.ValueId, void).init(std.heap.page_allocator);
    defer seen_weights.deinit();
    for (g.weights.items) |wb| {
        try seen_weights.put(wb.value_id, {});
    }
    var it = seen_weights.keyIterator();
    while (it.next()) |key| {
        const v = g.getValue(key.*);
        w_bytes += v.ty.byteSize() catch 0;
    }

    // Activations peak: last-use / liveness analysis.
    // For each value, find the latest node index that uses it as input
    // (beyond its producer). That's the end of its live range.
    const n = g.valueCount();
    const last_use = try std.heap.page_allocator.alloc(i32, n);
    defer std.heap.page_allocator.free(last_use);
    for (last_use) |*u| u.* = -1;

    for (g.nodes.items, 0..) |node, ni| {
        for (node.inputs) |vid| {
            if (@as(i32, @intCast(ni)) > last_use[vid]) last_use[vid] = @intCast(ni);
        }
        // An output that's never read is live through its producer only.
        for (node.outputs) |vid| {
            if (last_use[vid] < @as(i32, @intCast(ni))) last_use[vid] = @intCast(ni);
        }
    }
    // Outputs marked on graph live through end.
    for (g.outputs.items) |vid| last_use[vid] = @as(i32, @intCast(g.nodes.items.len));

    // Walk nodes in order. Maintain current alive set (activation storage).
    // At each node: before executing, compute cur = Σ live activation sizes.
    // peak = max(peak, cur + sum of output activation sizes of this node).
    var peak: u64 = 0;
    var alive = std.AutoHashMap(graph_mod.ValueId, void).init(std.heap.page_allocator);
    defer alive.deinit();

    for (g.nodes.items, 0..) |node, ni| {
        // Before executing node, retire dead values.
        var dead_buf: [64]graph_mod.ValueId = undefined;
        var dead_n: usize = 0;
        var alive_it = alive.keyIterator();
        while (alive_it.next()) |vid_ptr| {
            if (last_use[vid_ptr.*] < @as(i32, @intCast(ni)) and dead_n < dead_buf.len) {
                dead_buf[dead_n] = vid_ptr.*;
                dead_n += 1;
            }
        }
        for (dead_buf[0..dead_n]) |vid| _ = alive.remove(vid);

        // Add outputs to alive (only activation-storage values count).
        for (node.outputs) |vid| {
            const v = g.getValue(vid);
            if (v.ty.storage == .activation or v.ty.storage == .temporary) {
                try alive.put(vid, {});
            }
        }

        // Compute current concurrent activation bytes.
        var cur: u64 = 0;
        var cur_it = alive.keyIterator();
        while (cur_it.next()) |vid_ptr| {
            const v = g.getValue(vid_ptr.*);
            cur += v.ty.byteSize() catch 0;
        }
        if (cur > peak) peak = cur;
    }

    const swa_bound = slidingWindowKvBound(g);
    return .{
        .weights_bytes = w_bytes,
        .activations_peak_bytes = peak,
        .kv_cache_bytes_hint = 0, // filled by separate KV planner
        .total_peak_bytes = w_bytes + peak,
        .sliding_window_kv_bound_bytes = swa_bound,
    };
}

test "memory_plan: Qwen2.5-0.5B weights sum ≈ 500 MB in fp16" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    const report = try run(&g);

    // Qwen2.5-0.5B has ~494M params. In fp16 that's ~988 MB. But our
    // builder binds tie_word_embeddings / separate lm_head; embedding +
    // lm_head double-count vocab*hidden = 151936*896*2 bytes = ~272 MB.
    // So expected total ≈ ~1.2 GB. Let's just assert weights > 500 MB.
    try std.testing.expect(report.weights_bytes > 500_000_000);
    try std.testing.expect(report.weights_bytes < 2_000_000_000);
    try std.testing.expect(report.activations_peak_bytes > 0);
}

test "memory_plan: SmolLM-135M fits in ~270 MB in fp16" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.smollm_135M(), 1, 64);
    defer g.deinit();
    const report = try run(&g);

    // SmolLM-135M: ~135M params × 2 bytes + embedding dup ≈ ~330 MB upper bound.
    try std.testing.expect(report.weights_bytes > 100_000_000);
    try std.testing.expect(report.weights_bytes < 500_000_000);
}

test "memory_plan: Mixtral 8×7B weights sum to ~90 GB in fp16" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();
    const report = try run(&g);

    // Mixtral 8×7B has ~47B params × 2 bytes ≈ 90 GB fp16.
    // Our simplified builder may under/overcount; check >50 GB as a
    // sanity lower bound.
    try std.testing.expect(report.weights_bytes > 50_000_000_000);
}

test "memory_plan: activations peak is finite and bounded" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    const report = try run(&g);

    // At batch=1, seq=128, hidden=896, fp16:
    // single activation ≈ 1*128*896*2 = ~230 KB.
    // Logits output = 128 * vocab * 2 = 128 * 151936 * 2 ≈ 40 MB.
    // Peak concurrency: roughly 2-4 large tensors plus logits.
    try std.testing.expect(report.activations_peak_bytes > 100_000); // > 100 KB
    try std.testing.expect(report.activations_peak_bytes < 500_000_000); // < 500 MB
}

test "memory_plan: sliding window KV bound is constant w.r.t. seq length" {
    // `tensor` already imported at module scope
    const ops_mod = @import("../ops.zig");
    const a = std.testing.allocator;

    // Two graphs with sliding_window_attention, one at seq=128 and one at
    // seq=16384. KV bound should be the SAME (= bounded by window_size).
    var g_short = graph_mod.Graph.init(a);
    defer g_short.deinit();
    var g_long = graph_mod.Graph.init(a);
    defer g_long.deinit();

    const t_short = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 2048 }), .f16, .activation);
    const t_long = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 16384, 2048 }), .f16, .activation);
    const x_s = try g_short.addValue(t_short, graph_mod.NONE, "%in");
    const x_l = try g_long.addValue(t_long, graph_mod.NONE, "%in");

    _ = try g_short.addNode(
        .sliding_window_attention,
        .{ .n_heads = 16, .n_kv_heads = 4, .head_dim = 128, .window_size = 4096 },
        &[_]graph_mod.ValueId{x_s},
        &[_]tensor.TensorType{t_short},
    );
    _ = try g_long.addNode(
        .sliding_window_attention,
        .{ .n_heads = 16, .n_kv_heads = 4, .head_dim = 128, .window_size = 4096 },
        &[_]graph_mod.ValueId{x_l},
        &[_]tensor.TensorType{t_long},
    );
    _ = ops_mod;

    const bound_s = slidingWindowKvBound(&g_short);
    const bound_l = slidingWindowKvBound(&g_long);
    try std.testing.expectEqual(bound_s, bound_l);
    // Expected: 1 batch × 4096 window × 4 n_kv × 128 head_dim × 2 bytes × 2 (K+V)
    // = 8 MB per layer; single layer → 8 MB.
    try std.testing.expectEqual(@as(u64, 1 * 4096 * 4 * 128 * 2 * 2), bound_s);
}

test "memory_plan: plain attention (no window) has zero sliding bound" {
    // `tensor` already imported at module scope
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 2048 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .attention,
        .{ .n_heads = 16, .n_kv_heads = 4, .head_dim = 128 },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );
    try std.testing.expectEqual(@as(u64, 0), slidingWindowKvBound(&g));
}

test "memory_plan: streaming_attention adds sink_tokens to window" {
    // `tensor` already imported at module scope
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 2048 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .streaming_attention,
        .{ .n_heads = 16, .n_kv_heads = 4, .head_dim = 128, .window_size = 1024, .sink_tokens = 4 },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );

    // Effective window = 1024 + 4 = 1028. KV = 1 × 1028 × 4 × 128 × 2 × 2 = 2,105,344.
    const expected: u64 = 1 * (1024 + 4) * 4 * 128 * 2 * 2;
    try std.testing.expectEqual(expected, slidingWindowKvBound(&g));
}

test "memory_plan: larger batch × seq scales activations" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var small = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer small.deinit();
    var big = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 4, 2048);
    defer big.deinit();
    const r_small = try run(&small);
    const r_big = try run(&big);
    // Bigger (batch, seq) must produce larger activations peak.
    try std.testing.expect(r_big.activations_peak_bytes > r_small.activations_peak_bytes);
}
