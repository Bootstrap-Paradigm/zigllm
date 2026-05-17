// prefix_cache_bench.zig — Phase 5 Step 1: measure the RAG prefix-cache win.
//
// Answers two concrete questions for the RAG serving scenario:
//   1. How expensive is `llama_memory_seq_cp` vs re-prefilling a doc?
//   2. For a 2nd request that shares an N-token doc prefix, how much
//      wall-clock does the prefix cache actually save?
//
// This is the clean in-isolation number behind the "prefix cache is the
// real RAG win" claim in PHASE_4_RESEARCH_LOG.md Exploration 13. No
// HTTP, no scheduler, just llama.cpp primitives.
//
// Methodology:
//   - Prefill a simulated retrieved-doc prompt of N tokens on seq 0.
//   - Scenario A ("no cache"): clear seq 0, prefill [doc + query] afresh.
//   - Scenario B ("cache hit"): seq_cp seq 0 → seq 1 for doc positions,
//     prefill only the query suffix on seq 1.
//   - Report: prefill(doc), seq_cp, prefill(query), and saved time.
//
// Build:  zig build prefix-cache-bench
// Run:    ./zig-out/bin/prefix-cache-bench \
//            --model models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
//            --doc-tokens 512 --query-tokens 32 --iters 3

const std = @import("std");

const llama = @cImport({
    @cInclude("llama.h");
});

fn writeFmt(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(s) catch {};
}

fn parseU32(arg: []const u8) ?u32 {
    return std.fmt.parseInt(u32, arg, 10) catch null;
}

fn nowNs() i128 {
    return std.time.nanoTimestamp();
}

fn msElapsed(t0: i128) f64 {
    const dt: i64 = @intCast(nowNs() - t0);
    return @as(f64, @floatFromInt(dt)) / 1_000_000.0;
}

/// Run llama_decode on a token slice in chunks of `batch_sz` to avoid the
/// internal batch-size limit. Returns wall time in ms.
fn prefill(
    ctx: *llama.llama_context,
    tokens: []const llama.llama_token,
    seq: llama.llama_seq_id,
    pos_start: llama.llama_pos,
    batch_sz: u32,
) !f64 {
    const t0 = nowNs();
    var remaining = tokens;
    var pos: llama.llama_pos = pos_start;
    // Use llama_batch_init for multi-seq decode. Fill tokens + positions +
    // seq_ids manually. We use a shared "all tokens get logits" policy for
    // simplicity — this bench doesn't actually consume logits.
    var batch = llama.llama_batch_init(@intCast(batch_sz), 0, 1);
    defer llama.llama_batch_free(batch);

    while (remaining.len > 0) {
        const n = @min(remaining.len, batch_sz);
        batch.n_tokens = @intCast(n);
        for (0..n) |i| {
            batch.token[i] = remaining[i];
            batch.pos[i] = pos + @as(llama.llama_pos, @intCast(i));
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq;
            // We don't need logits for this bench; set all to 0 to skip
            // output buffer allocation.
            batch.logits[i] = 0;
        }
        // But llama_decode requires at least one logits position. Set the last.
        batch.logits[@intCast(n - 1)] = 1;
        const rc = llama.llama_decode(ctx, batch);
        if (rc != 0) return error.LlamaDecodeFailed;
        pos += @intCast(n);
        remaining = remaining[n..];
    }
    return msElapsed(t0);
}

fn seqCp(
    ctx: *llama.llama_context,
    src: llama.llama_seq_id,
    dst: llama.llama_seq_id,
    p0: llama.llama_pos,
    p1: llama.llama_pos,
) f64 {
    const t0 = nowNs();
    llama.llama_memory_seq_cp(llama.llama_get_memory(ctx), src, dst, p0, p1);
    return msElapsed(t0);
}

fn seqRm(
    ctx: *llama.llama_context,
    seq: llama.llama_seq_id,
) void {
    _ = llama.llama_memory_seq_rm(llama.llama_get_memory(ctx), seq, 0, -1);
}

/// Run a fake decode loop: for `n` steps, decode 1 token at a time,
/// sampling greedily from the previous step's logits. This is what
/// real request post-prefill looks like, with all the per-token
/// overhead (KV cache growth, sample). Returns total ms.
fn decodeN(
    ctx: *llama.llama_context,
    seq: llama.llama_seq_id,
    pos_start: llama.llama_pos,
    n: u32,
) !f64 {
    if (n == 0) return 0;
    const t0 = nowNs();
    var batch = llama.llama_batch_init(1, 0, 1);
    defer llama.llama_batch_free(batch);
    var pos = pos_start;
    // Seed token: reuse any token the model has seen. The logits from
    // the prefill's last position are already in the context; we can
    // sample-greedy from them, but to keep this bench deterministic
    // we pick a fixed token id. The bench measures latency, not
    // correctness.
    var tok: llama.llama_token = 42;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        batch.n_tokens = 1;
        batch.token[0] = tok;
        batch.pos[0] = pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = seq;
        batch.logits[0] = 1;
        const rc = llama.llama_decode(ctx, batch);
        if (rc != 0) return error.LlamaDecodeFailed;
        pos += 1;
        // Use the position-0 logits as the next token (greedy-ish, but
        // argmax would cost a vocab-sized scan we don't want to include
        // in the measurement). Just pin to the seed token to avoid
        // divergent-trajectory variance across iters.
        tok = 42;
    }
    return msElapsed(t0);
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    // --- args ---
    var model_path: []const u8 = "models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    var doc_tokens: u32 = 512;
    var query_tokens: u32 = 32;
    var iters: u32 = 3;
    var batch_sz: u32 = 512;
    // Default n_ctx scales up because we run A and B scenarios across multiple
    // seqs and llama.cpp shares one KV-cache pool across all of them.
    // 16k is enough for docs up to ~3800 tokens × 4 seqs.
    var n_ctx: u32 = 16384;
    // Decode N tokens after prefill. Set to 0 to measure prefill only (the
    // prefill-only number is optimistic for whole-request latency; including
    // decode gives the honest end-to-end number for fixed-length responses).
    var decode_tokens: u32 = 0;

    var args = std.process.args();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = args.next() orelse break;
        } else if (std.mem.eql(u8, arg, "--doc-tokens")) {
            const v = args.next() orelse break;
            doc_tokens = parseU32(v) orelse doc_tokens;
        } else if (std.mem.eql(u8, arg, "--query-tokens")) {
            const v = args.next() orelse break;
            query_tokens = parseU32(v) orelse query_tokens;
        } else if (std.mem.eql(u8, arg, "--iters")) {
            const v = args.next() orelse break;
            iters = parseU32(v) orelse iters;
        } else if (std.mem.eql(u8, arg, "--batch-size")) {
            const v = args.next() orelse break;
            batch_sz = parseU32(v) orelse batch_sz;
        } else if (std.mem.eql(u8, arg, "--n-ctx")) {
            const v = args.next() orelse break;
            n_ctx = parseU32(v) orelse n_ctx;
        } else if (std.mem.eql(u8, arg, "--decode-tokens")) {
            const v = args.next() orelse break;
            decode_tokens = parseU32(v) orelse decode_tokens;
        }
    }

    writeFmt(
        "[prefix-cache-bench] Phase 5 Step 1: RAG prefix-cache win measurement\n" ++
            "[prefix-cache-bench] model = {s}\n" ++
            "[prefix-cache-bench] doc tokens = {d}, query tokens = {d}, iters = {d}\n\n",
        .{ model_path, doc_tokens, query_tokens, iters },
    );

    // --- load model ---
    llama.llama_backend_init();
    defer llama.llama_backend_free();
    llama.ggml_backend_load_all();
    // Silence llama's per-op log noise so our numbers stand out.
    const silent_log: llama.ggml_log_callback = struct {
        fn f(_: llama.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(.c) void {}
    }.f;
    llama.llama_log_set(silent_log, null);

    const model_path_z = try alloc.dupeZ(u8, model_path);
    defer alloc.free(model_path_z);

    var mparams = llama.llama_model_default_params();
    mparams.n_gpu_layers = -1;
    const t_load = nowNs();
    const model = llama.llama_model_load_from_file(model_path_z.ptr, mparams) orelse {
        writeFmt("FATAL: model load failed for {s}\n", .{model_path});
        return;
    };
    defer llama.llama_model_free(model);
    const load_ms = msElapsed(t_load);
    writeFmt("[prefix-cache-bench] model loaded in {d:.0} ms\n", .{load_ms});

    // Force the vocab to be loaded even though this bench doesn't sample.
    // llama_model_load skips vocab if nobody asks. Keeping the call ensures
    // any model-load deferred work actually runs before we start timing.
    _ = llama.llama_model_get_vocab(model) orelse return;

    var cparams = llama.llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = batch_sz;
    cparams.n_ubatch = batch_sz;
    // Two active seqs: seq 0 for the doc template, seq 1 for cached requests.
    // Plus a few headroom seqs for the "no-cache" scenario's fresh runs.
    cparams.n_seq_max = 4;

    const ctx = llama.llama_init_from_model(model, cparams) orelse return;
    defer llama.llama_free(ctx);

    // --- build token streams ---
    // doc_stream: synthetic tokens 100..100+doc_tokens. These don't have to be
    // linguistically valid — llama_decode processes them either way, and this
    // bench only cares about wall-clock for the forward pass.
    //
    // Using real tokens would be more faithful to a real RAG system, but the
    // internal KV cache cost depends only on position count and batch shape,
    // not token identity.
    const doc = try alloc.alloc(llama.llama_token, doc_tokens);
    defer alloc.free(doc);
    for (doc, 0..) |*t, i| t.* = @intCast(100 + (i % 10000));

    const query = try alloc.alloc(llama.llama_token, query_tokens);
    defer alloc.free(query);
    for (query, 0..) |*t, i| t.* = @intCast(5000 + (i % 1000));

    const doc_plus_query = try alloc.alloc(llama.llama_token, doc_tokens + query_tokens);
    defer alloc.free(doc_plus_query);
    @memcpy(doc_plus_query[0..doc_tokens], doc);
    @memcpy(doc_plus_query[doc_tokens..], query);

    // --- warmup: one full prefill, dropped ---
    seqRm(ctx, 2);
    const warmup_ms = try prefill(ctx, doc_plus_query, 2, 0, batch_sz);
    seqRm(ctx, 2);
    writeFmt("[prefix-cache-bench] warmup prefill {d} tokens: {d:.1} ms (dropped)\n\n", .{ doc_plus_query.len, warmup_ms });

    // --- scenario A: no cache — full prefill of doc+query N times ---
    // This represents a naive RAG server that doesn't reuse the doc KV.
    writeFmt("Scenario A (no cache): full prefill of doc+query each time\n", .{});
    var total_full_ms: f64 = 0;
    var total_full_decode_ms: f64 = 0;
    var it: u32 = 0;
    while (it < iters) : (it += 1) {
        seqRm(ctx, 0);
        const ms = try prefill(ctx, doc_plus_query, 0, 0, batch_sz);
        const dec_ms = if (decode_tokens > 0)
            try decodeN(ctx, 0, @intCast(doc_plus_query.len), decode_tokens)
        else
            0;
        total_full_ms += ms;
        total_full_decode_ms += dec_ms;
        if (decode_tokens > 0) {
            writeFmt("  iter {d}: prefill {d:.1} ms + decode {d:.1} ms = {d:.1} ms\n", .{ it + 1, ms, dec_ms, ms + dec_ms });
        } else {
            writeFmt("  iter {d}: {d:.1} ms\n", .{ it + 1, ms });
        }
    }
    const avg_full_ms = total_full_ms / @as(f64, @floatFromInt(iters));
    const avg_full_decode_ms = total_full_decode_ms / @as(f64, @floatFromInt(iters));
    const avg_full_total = avg_full_ms + avg_full_decode_ms;
    writeFmt("  avg prefill = {d:.1} ms", .{avg_full_ms});
    if (decode_tokens > 0) writeFmt(", avg decode = {d:.1} ms, avg total = {d:.1} ms", .{ avg_full_decode_ms, avg_full_total });
    writeFmt("\n\n", .{});

    // --- scenario B: cache hit — prefill doc once on seq 0, reuse via seq_cp ---
    writeFmt("Scenario B (cache hit): prefill doc on seq 0 once, seq_cp → seq 1, then prefill query on seq 1\n", .{});
    seqRm(ctx, 0);
    const seed_ms = try prefill(ctx, doc, 0, 0, batch_sz);
    writeFmt("  seed: prefill doc {d} tokens on seq 0 = {d:.1} ms\n", .{ doc_tokens, seed_ms });

    var total_cache_hit_ms: f64 = 0;
    var total_seq_cp_ms: f64 = 0;
    var total_query_prefill_ms: f64 = 0;
    var total_cache_decode_ms: f64 = 0;
    it = 0;
    while (it < iters) : (it += 1) {
        // New "request" on a fresh seq id. Copy doc KV from seq 0, then
        // prefill only the query suffix at position doc_tokens.
        const dst_seq: llama.llama_seq_id = @intCast(1);
        seqRm(ctx, dst_seq);
        // llama.cpp's seq_cp asserts "full KV buffer" when a partial range is
        // requested on a buffer that already has cells outside [p0,p1). Use
        // p1 = -1 which documents as "to the end" and matches engine.zig:587
        // and scheduler.zig:502 usage in this repo.
        const cp_ms = seqCp(ctx, 0, dst_seq, 0, -1);
        const q_ms = try prefill(ctx, query, dst_seq, @intCast(doc_tokens), batch_sz);
        const dec_ms = if (decode_tokens > 0)
            try decodeN(ctx, dst_seq, @intCast(doc_tokens + query_tokens), decode_tokens)
        else
            0;
        const total_ms = cp_ms + q_ms;
        total_seq_cp_ms += cp_ms;
        total_query_prefill_ms += q_ms;
        total_cache_hit_ms += total_ms;
        total_cache_decode_ms += dec_ms;
        if (decode_tokens > 0) {
            writeFmt("  iter {d}: seq_cp {d:.2} + query {d:.1} + decode {d:.1} ms = {d:.1} ms\n", .{ it + 1, cp_ms, q_ms, dec_ms, total_ms + dec_ms });
        } else {
            writeFmt("  iter {d}: seq_cp {d:.2} ms + query prefill {d:.1} ms = {d:.1} ms\n", .{ it + 1, cp_ms, q_ms, total_ms });
        }
    }
    const avg_cache_hit_ms = total_cache_hit_ms / @as(f64, @floatFromInt(iters));
    const avg_seq_cp_ms = total_seq_cp_ms / @as(f64, @floatFromInt(iters));
    const avg_query_ms = total_query_prefill_ms / @as(f64, @floatFromInt(iters));
    const avg_cache_decode_ms = total_cache_decode_ms / @as(f64, @floatFromInt(iters));
    const avg_cache_total = avg_cache_hit_ms + avg_cache_decode_ms;
    writeFmt("  avg cache-hit prefill = {d:.1} ms  (seq_cp {d:.2} + query {d:.1})", .{ avg_cache_hit_ms, avg_seq_cp_ms, avg_query_ms });
    if (decode_tokens > 0) writeFmt(", avg decode = {d:.1} ms, total = {d:.1} ms", .{ avg_cache_decode_ms, avg_cache_total });
    writeFmt("\n\n", .{});

    // --- summary ---
    const saved_prefill_ms = avg_full_ms - avg_cache_hit_ms;
    const saved_pct_prefill = if (avg_full_ms > 0) saved_prefill_ms / avg_full_ms * 100.0 else 0;
    const speedup_prefill = if (avg_cache_hit_ms > 0) avg_full_ms / avg_cache_hit_ms else 0;

    writeFmt("=== Prefix-cache win summary ===\n", .{});
    writeFmt("  no-cache prefill:  {d:7.1} ms\n", .{avg_full_ms});
    writeFmt("  cache-hit prefill: {d:7.1} ms   (seq_cp + query suffix)\n", .{avg_cache_hit_ms});
    writeFmt("  prefill saved:     {d:7.1} ms   ({d:.1}%)  speedup {d:.2}x\n", .{ saved_prefill_ms, saved_pct_prefill, speedup_prefill });

    if (decode_tokens > 0) {
        const total_saved_ms = avg_full_total - avg_cache_total;
        const saved_pct_total = if (avg_full_total > 0) total_saved_ms / avg_full_total * 100.0 else 0;
        const speedup_total = if (avg_cache_total > 0) avg_full_total / avg_cache_total else 0;
        writeFmt("\n  no-cache whole request   ({d} decode tok): {d:7.1} ms\n", .{ decode_tokens, avg_full_total });
        writeFmt("  cache-hit whole request  ({d} decode tok): {d:7.1} ms\n", .{ decode_tokens, avg_cache_total });
        writeFmt("  whole-request saved:     {d:7.1} ms ({d:.1}%)  speedup {d:.2}x\n", .{ total_saved_ms, saved_pct_total, speedup_total });
    }

    if (doc_tokens > 0 and saved_prefill_ms > 0) {
        const per_token_doc_ms = seed_ms / @as(f64, @floatFromInt(doc_tokens));
        writeFmt("\n  per-doc-token seed cost: {d:.3} ms (only paid on FIRST request)\n", .{per_token_doc_ms});
        writeFmt("  break-even hits:         {d:.2}  (beyond this, cache is net win)\n", .{seed_ms / saved_prefill_ms});
    }
}
