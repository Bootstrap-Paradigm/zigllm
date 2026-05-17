// decode_probe.zig — per-stage ns accumulators for the serve decode hot
// path (phase 2 of docs/decode_probe_plan_research_2026_04_19.md).
//
// Goal: make /metrics/decode_probe report ns-per-token per decode stage
// so the 22% gap between zigllm (157 tok/s) and llama-bench (201 tok/s)
// — measured in bench_2026_04_19 §2.5 — can be attributed to a concrete
// stage rather than guessed at.
//
// Design tenets (research doc §3.1):
//   * single-reader, multiple-writer — use atomic .monotonic stores so
//     the scrape endpoint can read while the event loop is writing.
//     The writer side is itself single-threaded (event loop), but the
//     atomic op is cheap (~5 ns on M1 arm64) and keeps the same
//     contract as the existing post_decode_* counters at serve.zig:649.
//   * zero dynamic allocation; one fixed-size struct lives for the
//     life of the serve process.
//   * observer-only — a probe call never changes control flow.
//   * each stage records cumulative ns AND call count so mean-per-call
//     is computable at scrape time. (Per-token mean is derived from
//     tokens_emitted_total when the stage fires once per token.)
//
// Caveats:
//   * llama_decode is batched: one call covers N packed sessions. Divide
//     llama_decode_ns by scheduler.decode_batch_packed_sessions_total to
//     amortise per-token, or by llama_decode_calls for per-batch.
//   * Metal enqueues llama_decode asynchronously; the CPU-side wall time
//     of llama_decode can be tiny while the GPU finishes after return.
//     First CPU read of logits (inside llama_sampler_sample) blocks on
//     the Metal barrier. This is the "barrier misattribution" hypothesis
//     in the research doc §6.

const std = @import("std");

/// One accumulator pair: cumulative ns + call count. `calls` is bumped
/// at the SAME point as `ns_total` so the two remain in lock-step.
pub const StageCounter = struct {
    ns_total: std.atomic.Value(u64) = .init(0),
    calls: std.atomic.Value(u64) = .init(0),

    pub inline fn record(self: *StageCounter, delta_ns: i128) void {
        const n: u64 = @intCast(@max(delta_ns, 0));
        _ = self.ns_total.fetchAdd(n, .monotonic);
        _ = self.calls.fetchAdd(1, .monotonic);
    }

    pub fn snapshot(self: *const StageCounter) StageSnapshot {
        return .{
            .ns_total = self.ns_total.load(.monotonic),
            .calls = self.calls.load(.monotonic),
        };
    }
};

pub const StageSnapshot = struct {
    ns_total: u64,
    calls: u64,
};

/// The full probe surface. 10 per-stage counters + the "whole-loop
/// iteration" counter + a tokens-emitted total for denominator work.
///
/// Per the research doc §3.3, stage P3 (sampler) and P4 (detokenize)
/// are NOT in this struct — they already live in serve.zig as
/// `post_decode_sample_*_total` + `post_decode_detokenize_*_total`
/// and the scrape endpoint reads both for a unified view.
pub const DecodeProbe = struct {
    // Hot-path stages (fired every iteration of the serve main loop):
    loop_iter: StageCounter = .{},
    loop_iter_work: StageCounter = .{},  // iters where n_sessions > 0
    collect_frontier: StageCounter = .{},

    // Scheduler stage (fired once per runDecodeFrontierBatch call):
    llama_decode: StageCounter = .{},

    // Per-decoded-session stages (fired once per entry in batch.entries
    // per runDecodeFrontierBatch, i.e. once per token emitted):
    sample_then_read: StageCounter = .{}, // wraps sampler + detok (for cross-check)
    append_response: StageCounter = .{},
    tool_buf_feed: StageCounter = .{},
    sse_write: StageCounter = .{},
    commit_frontier: StageCounter = .{},

    // Prefill chunk (fired once per loop iter if any session is still
    // in processing_prompt state):
    prefill_chunk: StageCounter = .{},

    // Sampler lifecycle (phase 2 of sampler_optimization_research_2026_04_19):
    //
    // - sampler_init: fired once per HTTP request at setupChatCompletion
    //   time. Wraps llama_sampler_chain_init + chain_add calls (greedy OR
    //   top_k/top_p/temp/dist). Does NOT include grammar compile (grammar
    //   sampler is fetched from getOrBuildGrammarSampler cache; compile
    //   cost accrues there, not here).
    //
    // - sampler_sample: fired once per decoded token. Wraps the exact
    //   llama_sampler_sample call. Note that on Metal, the first logits
    //   read inside this call triggers a GPU barrier; that cost is
    //   already separately measured by sample_then_read above. The
    //   sampler_sample counter exists to cross-check that the two
    //   bracket the same wall time (as an invariant) and to quantify
    //   pure sampler-chain CPU cost via `sampler_sample_ns - gpu_sync_ns`
    //   once we land a pre-sample llama_synchronize diagnostic bracket.
    sampler_init: StageCounter = .{},
    sampler_sample: StageCounter = .{},

    // Tokens denominator.
    tokens_emitted_total: std.atomic.Value(u64) = .init(0),

    pub fn init() DecodeProbe {
        return .{};
    }

    pub inline fn bumpTokensEmitted(self: *DecodeProbe) void {
        _ = self.tokens_emitted_total.fetchAdd(1, .monotonic);
    }

    /// Read-only snapshot. All fields are .monotonic loads so a writer
    /// mid-iteration can only skew by at most one add per field.
    pub fn snapshot(self: *const DecodeProbe) Snapshot {
        return .{
            .loop_iter = self.loop_iter.snapshot(),
            .loop_iter_work = self.loop_iter_work.snapshot(),
            .collect_frontier = self.collect_frontier.snapshot(),
            .llama_decode = self.llama_decode.snapshot(),
            .sample_then_read = self.sample_then_read.snapshot(),
            .append_response = self.append_response.snapshot(),
            .tool_buf_feed = self.tool_buf_feed.snapshot(),
            .sse_write = self.sse_write.snapshot(),
            .commit_frontier = self.commit_frontier.snapshot(),
            .prefill_chunk = self.prefill_chunk.snapshot(),
            .sampler_init = self.sampler_init.snapshot(),
            .sampler_sample = self.sampler_sample.snapshot(),
            .tokens_emitted_total = self.tokens_emitted_total.load(.monotonic),
        };
    }
};

pub const Snapshot = struct {
    loop_iter: StageSnapshot,
    loop_iter_work: StageSnapshot,
    collect_frontier: StageSnapshot,
    llama_decode: StageSnapshot,
    sample_then_read: StageSnapshot,
    append_response: StageSnapshot,
    tool_buf_feed: StageSnapshot,
    sse_write: StageSnapshot,
    commit_frontier: StageSnapshot,
    prefill_chunk: StageSnapshot,
    sampler_init: StageSnapshot,
    sampler_sample: StageSnapshot,
    tokens_emitted_total: u64,

    /// Emit JSON schema v1. Writer is any `anytype` that exposes
    /// `print(fmt, args) anyerror!void`. Uses a single stream-print
    /// style; no allocation. Max emitted size ≤ 2 KiB for
    /// the current schema.
    pub fn writeJson(self: Snapshot, w: anytype) !void {
        try w.writeAll("{\"schema_version\":1,");
        try w.print("\"tokens_emitted_total\":{d},", .{self.tokens_emitted_total});
        try w.writeAll("\"stages_ns_total\":{");
        try w.print("\"loop_iter\":{d},", .{self.loop_iter.ns_total});
        try w.print("\"loop_iter_work\":{d},", .{self.loop_iter_work.ns_total});
        try w.print("\"collect_frontier\":{d},", .{self.collect_frontier.ns_total});
        try w.print("\"llama_decode\":{d},", .{self.llama_decode.ns_total});
        try w.print("\"sample_then_read\":{d},", .{self.sample_then_read.ns_total});
        try w.print("\"append_response\":{d},", .{self.append_response.ns_total});
        try w.print("\"tool_buf_feed\":{d},", .{self.tool_buf_feed.ns_total});
        try w.print("\"sse_write\":{d},", .{self.sse_write.ns_total});
        try w.print("\"commit_frontier\":{d},", .{self.commit_frontier.ns_total});
        try w.print("\"prefill_chunk\":{d},", .{self.prefill_chunk.ns_total});
        try w.print("\"sampler_init\":{d},", .{self.sampler_init.ns_total});
        try w.print("\"sampler_sample\":{d}", .{self.sampler_sample.ns_total});
        try w.writeAll("},\"stages_calls\":{");
        try w.print("\"loop_iter\":{d},", .{self.loop_iter.calls});
        try w.print("\"loop_iter_work\":{d},", .{self.loop_iter_work.calls});
        try w.print("\"collect_frontier\":{d},", .{self.collect_frontier.calls});
        try w.print("\"llama_decode\":{d},", .{self.llama_decode.calls});
        try w.print("\"sample_then_read\":{d},", .{self.sample_then_read.calls});
        try w.print("\"append_response\":{d},", .{self.append_response.calls});
        try w.print("\"tool_buf_feed\":{d},", .{self.tool_buf_feed.calls});
        try w.print("\"sse_write\":{d},", .{self.sse_write.calls});
        try w.print("\"commit_frontier\":{d},", .{self.commit_frontier.calls});
        try w.print("\"prefill_chunk\":{d},", .{self.prefill_chunk.calls});
        try w.print("\"sampler_init\":{d},", .{self.sampler_init.calls});
        try w.print("\"sampler_sample\":{d}", .{self.sampler_sample.calls});
        try w.writeAll("}}");
    }
};

/// Helper: compute now() in ns, matching the existing
/// post_decode_{sample,detokenize}_ns_total pattern in serve.zig.
pub inline fn now() i128 {
    return std.time.nanoTimestamp();
}

// ---------------------------------------------------------------
// Unit tests — keep them pure-CPU so `zig build test-properties`
// doesn't pull in llama.cpp. Covered laws:
//   L1 counter monotonicity
//   L2 JSON schema round-trip (field names stable)
// ---------------------------------------------------------------

test "decode_probe: record increments both ns and calls" {
    var probe = DecodeProbe.init();
    probe.collect_frontier.record(123);
    probe.collect_frontier.record(456);
    const snap = probe.snapshot();
    try std.testing.expectEqual(@as(u64, 579), snap.collect_frontier.ns_total);
    try std.testing.expectEqual(@as(u64, 2), snap.collect_frontier.calls);
}

test "decode_probe: negative delta clamps to zero" {
    var probe = DecodeProbe.init();
    // Simulate clock skew or same-timestamp: end<start → delta<0.
    probe.sample_then_read.record(-42);
    const snap = probe.sample_then_read.snapshot();
    try std.testing.expectEqual(@as(u64, 0), snap.ns_total);
    try std.testing.expectEqual(@as(u64, 1), snap.calls);
}

test "decode_probe: JSON schema v1 round-trip" {
    var probe = DecodeProbe.init();
    probe.llama_decode.record(1_000_000);
    probe.sse_write.record(50_000);
    probe.sampler_init.record(250_000);
    probe.sampler_sample.record(75_000);
    probe.bumpTokensEmitted();
    probe.bumpTokensEmitted();
    probe.bumpTokensEmitted();

    var buf: [2048]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try probe.snapshot().writeJson(fbs.writer());
    const out = fbs.getWritten();

    // Load-bearing assertions: schema_version present, stage field names
    // match the /metrics/decode_probe contract.
    try std.testing.expect(std.mem.indexOf(u8, out, "\"schema_version\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"tokens_emitted_total\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"llama_decode\":1000000") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"sse_write\":50000") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"sampler_init\":250000") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"sampler_sample\":75000") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"stages_ns_total\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"stages_calls\"") != null);
}

test "decode_probe: independent stages don't cross-contaminate" {
    var probe = DecodeProbe.init();
    probe.llama_decode.record(9_999_999);
    const snap = probe.snapshot();
    try std.testing.expectEqual(@as(u64, 9_999_999), snap.llama_decode.ns_total);
    try std.testing.expectEqual(@as(u64, 1), snap.llama_decode.calls);
    try std.testing.expectEqual(@as(u64, 0), snap.sse_write.ns_total);
    try std.testing.expectEqual(@as(u64, 0), snap.sse_write.calls);
    try std.testing.expectEqual(@as(u64, 0), snap.sample_then_read.ns_total);
}
