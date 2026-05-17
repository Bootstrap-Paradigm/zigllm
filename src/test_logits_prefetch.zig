// test_logits_prefetch.zig — U9 FOUNDATION test entry point.
//
// Aggregator that:
//   1. Re-exports the in-file tests from `src/engine/logits_prefetch.zig`
//      via `refAllDecls` so `zig build test-logits-prefetch` runs them.
//   2. Adds end-to-end tests that simulate the decode → prefetch →
//      sample pipeline with a mock context so the caller-side flow is
//      covered.
//   3. Runs a micro-bench reporting median ns for 50 prefetch calls.
//      This bench is informational only (it does not assert a
//      performance threshold) because the meaningful win is
//      cross-iteration GPU/CPU overlap, which a foundation test cannot
//      measure without a live llama_context.
//
// This file is intentionally the ONLY one that references
// `src/engine/logits_prefetch.zig` at the repo-relative path, so build
// wiring stays disjoint from other test files.

const std = @import("std");
const lp = @import("engine/logits_prefetch.zig");

// Keep the in-file tests live under this aggregator.
test {
    std.testing.refAllDecls(lp);
}

// ============================================================================
// E2E simulation: decode → prefetch → sample.
// ============================================================================

/// Simulated sampler that scans the logits tile and returns argmax.
/// Stands in for `llama_sampler_sample`; the point of the test is not
/// to exercise real sampling, but to confirm the **ordering** of
/// prefetch then sampler matches the U9 contract.
fn mockSample(logits: []const f32) usize {
    var best: usize = 0;
    var bv: f32 = logits[0];
    var i: usize = 1;
    while (i < logits.len) : (i += 1) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}

test "E2E: prefetch then sample returns expected argmax" {
    const vocab_size: usize = 1024;
    var buf = try std.testing.allocator.alloc(f32, vocab_size);
    defer std.testing.allocator.free(buf);
    for (buf, 0..) |*v, idx| v.* = @floatFromInt(idx);
    // Make one entry clearly the max so argmax is deterministic.
    buf[777] = 10_000.0;

    var mock = lp.MockContext.init(buf);

    // Post-decode prefetch, then sample.
    lp.prefetchGeneric(lp.MockContext, &mock, -1);
    const chosen = mockSample(buf);

    try std.testing.expectEqual(@as(usize, 777), chosen);
    // Exactly one prefetch touched the ctx.
    try std.testing.expectEqual(@as(u32, 1), mock.get_logits_calls);
}

test "E2E: prefetchFull then sample for large vocab" {
    const vocab_size: usize = 152_064; // Qwen3 vocab
    var buf = try std.testing.allocator.alloc(f32, vocab_size);
    defer std.testing.allocator.free(buf);
    for (buf, 0..) |*v, idx| v.* = @floatFromInt(idx % 1000);
    buf[123_456] = 99_999.0;

    var mock = lp.MockContext.init(buf);

    lp.prefetchFullGeneric(lp.MockContext, &mock, -1, vocab_size);
    const chosen = mockSample(buf);

    try std.testing.expectEqual(@as(usize, 123_456), chosen);
    try std.testing.expectEqual(@as(u32, 1), mock.get_logits_calls);
}

test "E2E: null-logits context does not crash the pipeline" {
    var mock = lp.MockContext.initNull();
    lp.prefetchGeneric(lp.MockContext, &mock, 0);
    // If we reach here the no-op path worked.
    try std.testing.expectEqual(@as(u32, 1), mock.get_logits_calls);
}

// ============================================================================
// Micro-bench (informational; no pass/fail assertion).
// ============================================================================

/// Which prefetch primitive to time in a given bench run.
const Variant = enum { single, full };

/// Measure median ns of one prefetch call over N iterations. Reports
/// to stderr so CI logs capture a timing signal per build.
///
/// NOT a correctness assertion — the number is meaningful only as a
/// comparison point against a future integration PR that wires U9 into
/// the scheduler. Without a live llama_context this is pure memory
/// traffic; it establishes a floor, not a win.
fn medianPrefetchNs(
    allocator: std.mem.Allocator,
    variant: Variant,
    vocab_size: usize,
    n_trials: u32,
) !u64 {
    const buf = try allocator.alloc(f32, vocab_size);
    defer allocator.free(buf);
    // Non-constant fill so the optimiser cannot collapse the tile.
    var rng = std.Random.DefaultPrng.init(0xC0FFEE);
    for (buf) |*v| v.* = rng.random().float(f32);

    const samples = try allocator.alloc(u64, n_trials);
    defer allocator.free(samples);

    var i: u32 = 0;
    while (i < n_trials) : (i += 1) {
        // doNotOptimizeAway keeps each trial's buf reference live so
        // the loop body cannot be hoisted out; it does NOT evict the
        // cache line.
        _ = std.mem.doNotOptimizeAway(buf);
        const t0 = std.time.nanoTimestamp();
        switch (variant) {
            .single => lp.prefetch(buf.ptr),
            .full => lp.prefetchFull(buf.ptr, vocab_size),
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @intCast(@max(t1 - t0, 0));
    }

    std.sort.block(u64, samples, {}, std.sort.asc(u64));
    return samples[n_trials / 2];
}

test "micro-bench: 50-trial prefetch median (informational)" {
    const allocator = std.testing.allocator;
    const vocab_size: usize = 32_000;
    const n_trials: u32 = 50;

    const med_one = try medianPrefetchNs(allocator, .single, vocab_size, n_trials);
    const med_full = try medianPrefetchNs(allocator, .full, vocab_size, n_trials);

    // Report but do not assert a tight band. The meaningful comparison
    // is prefetch_ns (reported here) vs. sampler_ns after U9 wires in,
    // which lives in an integration PR.
    std.debug.print(
        "\n[u9-bench] vocab={d} n_trials={d} prefetch_median_ns={d} prefetch_full_median_ns={d}\n",
        .{ vocab_size, n_trials, med_one, med_full },
    );

    // Loose sanity band — pure memory ops on a tiny alloc should not
    // exceed these budgets unless the runner is heavily swamped.
    try std.testing.expect(med_one < 1_000_000);
    try std.testing.expect(med_full < 10_000_000);
}

test "bench reports non-zero for large vocab" {
    // Edge-check: a 152k vocab should produce a measurable
    // prefetchFull time (it issues ~9500 @prefetch hints). Reporting
    // 0 ns would mean DCE ate the loop, which is the failure mode U9
    // most needs to avoid.
    const allocator = std.testing.allocator;
    const vocab_size: usize = 152_064;
    const n_trials: u32 = 20;

    const med_full = try medianPrefetchNs(allocator, .full, vocab_size, n_trials);
    try std.testing.expect(med_full >= 1);
}
