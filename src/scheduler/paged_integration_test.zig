// paged_integration_test.zig — End-to-end flow over the three new primitives.
//
// This test does NOT touch llama.cpp or Metal; it validates the bookkeeping
// is internally consistent when you combine:
//   1. PagePool + PageTable — shared-prefix + per-request pages
//   2. CascadeAttention merge — produces same result as naive
//   3. RaggedBatch — packs variable-len queries driven by the table
//
// Shape: 1 shared system prompt (16 tokens) + 3 concurrent requests with
// tail lengths [24, 8, 40]. Verifies:
//   - Pool utilization goes 1 prefix + (2+1+3) tail = 7 pages, not 3*(1+3) = 12.
//   - Each closed request releases tail pages; prefix stays alive until
//     its last referent closes.
//   - Ragged batch encodes 1 query per request (decode tick).

const std = @import("std");
// Direct imports of the three primitives so this file compiles standalone
// (no @import("c") → no llama.cpp link). scheduler.zig re-exports these at
// the same names; see scheduler.paged_kv / scheduler.cascade_attention /
// scheduler.RaggedBatch for the public surface.
const paged_kv = @import("paged_kv.zig");
const cascade_attention = @import("cascade_attention.zig");
const ragged_batch = @import("ragged_batch.zig");

const scheduler = struct {
    const PagePool = paged_kv.PagePool;
    const PageTable = paged_kv.PageTable;
    const RaggedBatch = ragged_batch.RaggedBatch;
    const cascade_attention = @import("cascade_attention.zig");
};

const testing = std.testing;

test "shared prefix with 3 concurrent requests uses fewer pages than non-shared" {
    const page_size: u16 = 8;
    var pool = try scheduler.PagePool.init(testing.allocator, .{
        .num_pages = 16,
        .page_size = page_size,
        .max_requests = 4,
        .max_pages_per_request = 8,
    });
    defer pool.deinit();

    var table = try scheduler.PageTable.init(testing.allocator, &pool);
    defer table.deinit();

    // Slot 0 = parent holding the shared system prompt (16 tokens = 2 pages).
    // Use noteTokensAppended exclusively — it allocates pages as needed so
    // the invariant "pages[0..n-1] are full, pages[n-1] has last_page_len
    // tokens" holds. Then read the page IDs back for sharing.
    try table.openRequest(0);
    try table.noteTokensAppended(0, 16);
    try testing.expectEqual(@as(u32, 2), table.request_pages[0].n_pages);
    try testing.expectEqual(@as(u32, 16), table.tokenCount(0));
    const prefix_p0 = table.request_pages[0].pages[0];
    const prefix_p1 = table.request_pages[0].pages[1];

    // Slots 1-3 = children that share the prefix and grow their own tails.
    const tail_lens = [_]u16{ 24, 8, 40 };
    for (tail_lens, 1..) |tail_len, slot| {
        try table.openRequest(@intCast(slot));
        try table.appendSharedPage(@intCast(slot), prefix_p0);
        try table.appendSharedPage(@intCast(slot), prefix_p1);
        try table.noteTokensAppended(@intCast(slot), tail_len);
    }

    // Pages used:
    //   prefix pages: 2
    //   tail pages: ceil(24/8) + ceil(8/8) + ceil(40/8) = 3 + 1 + 5 = 9
    // Total = 11 physical pages.
    try testing.expectEqual(@as(u32, 11), pool.usedCount());
    // Non-shared alternative would need each request to hold its own copy of
    // the 2 prefix pages: 3*(2 + own tail) = (2+3)+(2+1)+(2+5) = 15 pages.
    // Shared: 11 physical pages, saving 4 (~27%). Refcount = 1 (parent) + 3
    // (children) for each prefix page.
    try testing.expectEqual(@as(u32, 4), pool.refCount(prefix_p0));
    try testing.expectEqual(@as(u32, 4), pool.refCount(prefix_p1));

    // Close one child — prefix refcounts drop by 1, tail pages reclaimed.
    try table.closeRequest(1);
    try testing.expectEqual(@as(u32, 3), pool.refCount(prefix_p0));
    try testing.expectEqual(@as(u32, 3), pool.refCount(prefix_p1));
    // Tail pages from closed child 1 (3 pages) went back; physical still has
    // prefix (2) + tails [1 of child2, 5 of child3] = 8 pages.
    try testing.expectEqual(@as(u32, 8), pool.usedCount());

    // Close remaining children — prefix refcount drops to 1 (parent only).
    try table.closeRequest(2);
    try table.closeRequest(3);
    try testing.expectEqual(@as(u32, 1), pool.refCount(prefix_p0));
    // Only parent left; parent still holds 2 prefix pages.
    try testing.expectEqual(@as(u32, 2), pool.usedCount());

    try table.closeRequest(0);
    try testing.expectEqual(@as(u32, 16), pool.freeCount());
}

test "ragged batch encodes one decode token per active request" {
    const page_size: u16 = 8;
    var pool = try scheduler.PagePool.init(testing.allocator, .{
        .num_pages = 16,
        .page_size = page_size,
        .max_requests = 4,
        .max_pages_per_request = 8,
    });
    defer pool.deinit();
    var table = try scheduler.PageTable.init(testing.allocator, &pool);
    defer table.deinit();

    // Set up 3 requests with token counts [16, 24, 40].
    const token_counts = [_]u32{ 16, 24, 40 };
    for (token_counts, 0..) |tok_count, i| {
        try table.openRequest(@intCast(i));
        try table.noteTokensAppended(@intCast(i), @intCast(tok_count));
    }

    var batch = try scheduler.RaggedBatch.init(testing.allocator, 64, 4);
    defer batch.deinit();
    batch.reset();

    // Each request contributes 1 decode token.
    for (token_counts, 0..) |tok_count, i| {
        const tok: i32 = @intCast(100 + i);
        const one = [_]i32{tok};
        try batch.append(.{
            .request_slot = @intCast(i),
            .n_query_tokens = 1,
            .n_kv_prior = tok_count,
            .kind = .decode,
        }, &one);
    }

    try testing.expectEqual(@as(u32, 3), batch.n_requests);
    try testing.expectEqual(@as(u32, 3), batch.n_tokens);
    try testing.expectEqual(@as(u32, 16 + 1 + 24 + 1 + 40 + 1), batch.totalKvTokens());

    for (0..3) |i| try table.closeRequest(@intCast(i));
}

test "cascade merge matches naive over paged-shaped split" {
    // Use the same numerical merge primitive a real attention kernel would
    // call, on data whose split boundary comes from page boundaries.
    const page_size: usize = 8;
    const n_prefix_pages: usize = 2;
    const n_tail_tokens: usize = 5;
    const head_dim: usize = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const n_prefix = n_prefix_pages * page_size; // 16
    const n_q = 1;

    var prng = std.Random.DefaultPrng.init(0xabcdef);
    const r = prng.random();

    var q: [n_q * head_dim]f32 = undefined;
    var k_full: [(n_prefix + n_tail_tokens) * head_dim]f32 = undefined;
    var v_full: [(n_prefix + n_tail_tokens) * head_dim]f32 = undefined;
    for (&q) |*x| x.* = r.float(f32) * 2 - 1;
    for (&k_full) |*x| x.* = r.float(f32) * 2 - 1;
    for (&v_full) |*x| x.* = r.float(f32) * 2 - 1;

    // Naive single-pass reference.
    var out_naive: [n_q * head_dim]f32 = undefined;
    var lse_naive: [n_q]f32 = undefined;
    try scheduler.cascade_attention.attentionReference(
        &q,
        &k_full,
        &v_full,
        &out_naive,
        &lse_naive,
        n_q,
        n_prefix + n_tail_tokens,
        head_dim,
        scale,
        false,
    );

    // Cascade: prefix pass is computed once per shared group (here a group of 1,
    // but the merge machinery still applies).
    var out_p: [n_q * head_dim]f32 = undefined;
    var lse_p: [n_q]f32 = undefined;
    try scheduler.cascade_attention.attentionReference(
        &q,
        k_full[0 .. n_prefix * head_dim],
        v_full[0 .. n_prefix * head_dim],
        &out_p,
        &lse_p,
        n_q,
        n_prefix,
        head_dim,
        scale,
        false,
    );

    var out_t: [n_q * head_dim]f32 = undefined;
    var lse_t: [n_q]f32 = undefined;
    try scheduler.cascade_attention.attentionReference(
        &q,
        k_full[n_prefix * head_dim ..],
        v_full[n_prefix * head_dim ..],
        &out_t,
        &lse_t,
        n_q,
        n_tail_tokens,
        head_dim,
        scale,
        false,
    );

    var out_merged: [n_q * head_dim]f32 = undefined;
    _ = try scheduler.cascade_attention.mergeStates(&out_p, lse_p[0], &out_t, lse_t[0], &out_merged, head_dim);

    var i: usize = 0;
    while (i < head_dim) : (i += 1) {
        try testing.expectApproxEqAbs(out_naive[i], out_merged[i], 1e-4);
    }
}
