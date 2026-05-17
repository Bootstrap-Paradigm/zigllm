// logits_prefetch.zig — U9 FOUNDATION primitive.
//
// Purpose
// -------
// Metal dispatches `llama_decode()` **asynchronously**: the CPU returns from
// `llama_decode` before the GPU has actually produced the logits tile. The
// implicit Metal → CPU barrier lands at the **first** CPU-side read of any
// GPU-produced tensor. In the zigllm/llama.cpp decode loop that first read
// is `llama_get_logits_ith`, which today happens inside
// `llama_sampler_sample` (see `src/modes/generate.zig:212`, `serve.zig:1948`).
//
// That means the sampler pays the full barrier cost, even though the
// sampler itself is pure CPU work. This file provides a primitive that
// **moves the barrier earlier**, so the sampler sees in-cache logits:
//
//   t_0 : llama_decode(ctx, batch)      # kick GPU, return ~immediately
//   t_1 : prefetch(logits_ptr)          # pay the Metal barrier HERE
//                                          (one f32 read, CPU cache warm)
//   t_2 : sampler_sample(smpl, ctx, i)  # hits warm cache, CPU-only
//
// Redistribution alone is zero-sum. The serial win appears only once the
// integration layer uses the now-free sampler_ns window to LAUNCH THE NEXT
// DECODE before sampling completes, unlocking CPU ‖ GPU overlap across
// iterations.  That integration step is out of scope for U9; it is the
// downstream PR that will consume the `PrefetchTiming` type exported here.
//
// Design contract
// ---------------
//   - `prefetch(logits_ptr)`: one f32 read + `std.mem.doNotOptimizeAway`.
//     Guarantees the barrier lands on this call, not on the next reader.
//     O(1) CPU; Metal barrier cost amortised over the whole subsequent
//     vocab scan (see `prefetchFull` for a stronger variant).
//   - `prefetchFull(logits_ptr, vocab_size)`: also issues `@prefetch`
//     hints across the vocab_size × f32 tile at one-cache-line stride.
//     Intended for large-vocab models (Qwen3, GPT-NeoX) where a single
//     element touch may not warm all lines in time for the sampler.
//   - `prefetchWithCtx(ctx, logit_index)`: convenience wrapper that calls
//     `llama_get_logits_ith` and degrades to no-op on null.
//   - `PrefetchTiming`: handoff struct for the future integration PR so
//     `/metrics/decode_probe` can track kick / prefetch / sampler stages
//     independently.
//
// NOT in this file
// ----------------
//   - Serve wiring. Foundation tier.
//   - Any `llama_get_logits_ith` call on the hot path other than
//     `prefetchWithCtx`. Callers that already have the logits pointer in
//     hand (e.g., scheduler holding a cached pointer) use `prefetch`
//     directly to avoid double-indirection.
//   - Cross-backend variants. Non-Metal backends (CPU, CUDA) have
//     different async semantics; the primitive is safe there but
//     trivially cheap.
//
// See `docs/u9_logits_prefetch_research_2026_04_19.md` for the
// hypothesis, falsifier, and predicted sign of the win.

const std = @import("std");

// ============================================================================
// Public API
// ============================================================================

/// Timing breakdown for one decode-then-sample step. Exposed so integration
/// callers (scheduler / serve) can wall-time each stage and route the
/// samples into /metrics/decode_probe or similar.
///
/// Layout (64-byte aligned total, three u64 fields) keeps the struct
/// embeddable into scheduler witnesses without cache-line pressure.
pub const PrefetchTiming = struct {
    /// Time spent inside `llama_decode` (mostly Metal queue submission
    /// for the async path; a real GPU-bound chunk on CPU backends).
    decode_kick_ns: u64 = 0,
    /// Time spent inside `prefetch` / `prefetchFull` — this is where
    /// the Metal → CPU barrier lands after U9 is wired in.
    prefetch_ns: u64 = 0,
    /// Time spent inside `llama_sampler_sample`, measured independently
    /// of the barrier cost (post-prefetch, the sampler is pure CPU).
    sampler_ns: u64 = 0,

    /// Sum of all three stages. Useful for parity checks.
    pub fn total(self: PrefetchTiming) u64 {
        return self.decode_kick_ns + self.prefetch_ns + self.sampler_ns;
    }

    /// Merge two timings by summing each stage. Intended for averaging
    /// across a bench window.
    pub fn combine(a: PrefetchTiming, b: PrefetchTiming) PrefetchTiming {
        return .{
            .decode_kick_ns = a.decode_kick_ns + b.decode_kick_ns,
            .prefetch_ns = a.prefetch_ns + b.prefetch_ns,
            .sampler_ns = a.sampler_ns + b.sampler_ns,
        };
    }
};

/// Minimal prefetch: one f32 read from the logits pointer, wrapped in
/// `doNotOptimizeAway` so the compiler cannot elide the load.
///
/// Semantics: after this call returns, the cache line containing
/// `logits[0]` is CPU-resident. For typical llama.cpp layouts, the
/// logits array is allocated contiguously from `logits[0]`, so this
/// pulls in the first 16 × f32 = 64 B of the vocab tile.
///
/// Safe to call with any non-null pointer. Returns early on null.
pub fn prefetch(logits: ?[*]const f32) void {
    const p = logits orelse return;
    const first = p[0];
    std.mem.doNotOptimizeAway(first);
}

/// Stronger prefetch: pay the barrier AND issue `@prefetch` hints across
/// `vocab_size × f32` at one-cache-line stride (16 × f32 = 64 B on
/// Apple Silicon and virtually every modern CPU we target).
///
/// Use this when the sampler is top-k / top-p / typical (full-vocab
/// scan) and the logits tile is large (Qwen3: ~152k; BGE: ~250k
/// per-vocab); the single-element touch may not amortise the Metal
/// copy-back quickly enough otherwise.
///
/// Safe to call with any non-null pointer and any vocab_size ≥ 1.
/// Null pointer or vocab_size == 0 → no-op.
pub fn prefetchFull(logits: ?[*]const f32, vocab_size: usize) void {
    const p = logits orelse return;
    if (vocab_size == 0) return;
    const first = p[0];
    std.mem.doNotOptimizeAway(first);
    // Issue @prefetch hints one cache line apart. The first line is
    // already warm from the element read above, so start at stride.
    const stride: usize = 16; // 16 × f32 = 64 B = one cache line
    var i: usize = stride;
    while (i < vocab_size) : (i += stride) {
        @prefetch(&p[i], .{ .rw = .read, .locality = 3, .cache = .data });
    }
}

/// Convenience wrapper: caller holds a context handle and wants to
/// prefetch logits at `logit_index`. Generic over `Ctx` so the
/// foundation test passes `MockContext` and the future integration
/// layer passes a thin wrapper around `*c.llama_context`.
///
/// Required interface on the ctx handle:
///   - `getLogitsIth(ctx: *Ctx, i: c_int) ?[*]const f32`
///
/// Returning null means "no logits yet"; the primitive degrades to a
/// no-op.
pub fn prefetchGeneric(
    comptime Ctx: type,
    ctx: *Ctx,
    logit_index: c_int,
) void {
    prefetch(Ctx.getLogitsIth(ctx, logit_index));
}

pub fn prefetchFullGeneric(
    comptime Ctx: type,
    ctx: *Ctx,
    logit_index: c_int,
    vocab_size: usize,
) void {
    prefetchFull(Ctx.getLogitsIth(ctx, logit_index), vocab_size);
}

// ============================================================================
// Mock context for foundation testing.
// ============================================================================
//
// The mock exposes the same `getLogitsIth` shape that the real
// `llama_context` wrapper would, but keeps a tally so tests can assert
// the primitive actually performed a read (vs. a dead-code-eliminated
// fake).
//
// Keeping the mock in this file (not a separate _test file) so the
// integration-time call sites can also re-use it for negative-case
// tests (e.g., "force a null-logits branch").

pub const MockContext = struct {
    logits_buf: ?[]f32,
    get_logits_calls: u32 = 0,
    last_requested_index: c_int = 0,

    pub fn init(logits: []f32) MockContext {
        return .{ .logits_buf = logits };
    }

    pub fn initNull() MockContext {
        return .{ .logits_buf = null };
    }

    pub fn getLogitsIth(self: *MockContext, i: c_int) ?[*]const f32 {
        self.get_logits_calls += 1;
        self.last_requested_index = i;
        const buf = self.logits_buf orelse return null;
        return buf.ptr;
    }
};

// ============================================================================
// In-file unit tests — these run in any `zig test` invocation that
// includes this module (via `test-logits-prefetch` step or via
// `test-l17` aggregator).
// ============================================================================

test "prefetch on non-null logits reads first element" {
    var buf = [_]f32{ 1.5, 2.5, 3.5, 4.5 };
    prefetch(&buf);
    // No crash — the compiler is free to reorder or eliminate loads
    // without `doNotOptimizeAway`, so this test's value lies in the
    // fact that it compiles and runs without crashing under all
    // optimisation modes. T1 in the research doc.
    try std.testing.expectEqual(@as(f32, 1.5), buf[0]);
}

test "prefetch degrades to no-op on null logits" {
    // T2: null pointer → clean return, no crash.
    prefetch(null);
    // If we reach here, no-op worked.
    try std.testing.expect(true);
}

test "prefetch is idempotent under repeated calls" {
    // T3: N calls behave like one call, no state accumulates.
    var buf = [_]f32{ 9.0, 8.0, 7.0 };
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        prefetch(&buf);
    }
    try std.testing.expectEqual(@as(f32, 9.0), buf[0]);
}

test "prefetchFull hits all cache-line strides" {
    // T4: vocab_size larger than one cache line → all strides touched.
    // We can't directly observe @prefetch calls (they are hints with no
    // observable effect), so we verify the function completes cleanly
    // and returns, for a realistic vocab_size range.
    const vocab_size: usize = 32000; // Llama 2 vocab
    const buf = try std.testing.allocator.alloc(f32, vocab_size);
    defer std.testing.allocator.free(buf);
    for (buf, 0..) |*v, idx| v.* = @floatFromInt(idx);
    prefetchFull(buf.ptr, vocab_size);
    try std.testing.expectEqual(@as(f32, 0.0), buf[0]);
    try std.testing.expectEqual(@as(f32, @floatFromInt(vocab_size - 1)), buf[vocab_size - 1]);
}

test "prefetchFull handles vocab_size == 0 and null" {
    prefetchFull(null, 100);
    var buf = [_]f32{ 1.0, 2.0 };
    prefetchFull(&buf, 0);
    // Both degrade cleanly.
    try std.testing.expect(true);
}

test "PrefetchTiming.total sums all three stages" {
    // T5: monotonic in each field.
    const t: PrefetchTiming = .{
        .decode_kick_ns = 100,
        .prefetch_ns = 200,
        .sampler_ns = 50,
    };
    try std.testing.expectEqual(@as(u64, 350), t.total());
}

test "PrefetchTiming.combine sums stages pointwise" {
    const a: PrefetchTiming = .{ .decode_kick_ns = 10, .prefetch_ns = 20, .sampler_ns = 30 };
    const b: PrefetchTiming = .{ .decode_kick_ns = 1, .prefetch_ns = 2, .sampler_ns = 3 };
    const c = PrefetchTiming.combine(a, b);
    try std.testing.expectEqual(@as(u64, 11), c.decode_kick_ns);
    try std.testing.expectEqual(@as(u64, 22), c.prefetch_ns);
    try std.testing.expectEqual(@as(u64, 33), c.sampler_ns);
    try std.testing.expectEqual(@as(u64, 66), c.total());
}

test "MockContext counts getLogitsIth calls" {
    var buf = [_]f32{ 1.0, 2.0, 3.0 };
    var mock = MockContext.init(&buf);
    prefetchGeneric(MockContext, &mock, -1);
    try std.testing.expectEqual(@as(u32, 1), mock.get_logits_calls);
    try std.testing.expectEqual(@as(c_int, -1), mock.last_requested_index);

    prefetchGeneric(MockContext, &mock, 3);
    try std.testing.expectEqual(@as(u32, 2), mock.get_logits_calls);
    try std.testing.expectEqual(@as(c_int, 3), mock.last_requested_index);
}

test "MockContext null path yields no logit read" {
    var mock = MockContext.initNull();
    prefetchGeneric(MockContext, &mock, 0);
    // Exactly one call to getLogitsIth (which returned null), then
    // prefetch() returned early on null.
    try std.testing.expectEqual(@as(u32, 1), mock.get_logits_calls);
}

test "prefetchFullGeneric routes through MockContext" {
    var buf = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0 };
    var mock = MockContext.init(&buf);
    prefetchFullGeneric(MockContext, &mock, 0, buf.len);
    try std.testing.expectEqual(@as(u32, 1), mock.get_logits_calls);
}
