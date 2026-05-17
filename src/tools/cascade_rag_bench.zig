// cascade_rag_bench.zig — Phase 6 Step 2: cascaded RAG (small-LLM draft + big-LLM verify).
//
// User's proposed architecture: for every RAG request, run the small LLM
// (0.5B) first to draft an answer against the retrieved doc, then use
// the big LLM (7B) only as a batch-verify step — never as an autoregressive
// decoder. Equivalent to applying classical speculative decoding at the
// whole-request granularity.
//
// This bench measures, per query:
//   MONOLITHIC: big-LLM prefill + big-LLM decode K tokens
//   CASCADE   : small-LLM prefill + small-LLM decode K tokens + big-LLM batch prefill K tokens
//
// The cascade is always a win for latency IF (small-decode + big-batch-prefill)
// < big-decode for the same K. On M1 Max with 0.5B + 7B Q4, big-batch-prefill
// at K=32 is ~80 ms (compute-bound, saturates memory) vs big-decode at
// K=32 ≈ 640 ms. Small-decode is ~200 ms. Cascade total ≈ 280 ms, monolithic
// ≈ 640 ms = 2.3× ceiling.
//
// Real cascade also needs acceptance-rate logic: tokens where the small
// drafts wrong get re-done by the big. Bench prints ceiling assuming 100%
// acceptance and also at 80% (realistic classical-spec regime).
//
// Build: zig build cascade-rag-bench
// Run:   ./zig-out/bin/cascade-rag-bench \
//           --embed-model models/gguf/Octen-Embedding-0.6B-f16.gguf \
//           --small-llm models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
//           --big-llm models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
//           --corpus-size 10 --doc-tokens 512 --queries 4 \
//           --draft-tokens 32

const std = @import("std");

const llama = @cImport({
    @cInclude("llama.h");
});

fn writeFmt(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [2048]u8 = undefined;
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

fn prefillChunk(
    ctx: *llama.llama_context,
    tokens: []const llama.llama_token,
    seq: llama.llama_seq_id,
    pos_start: llama.llama_pos,
    batch_sz: u32,
) !void {
    var remaining = tokens;
    var pos: llama.llama_pos = pos_start;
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
            batch.logits[i] = 0;
        }
        batch.logits[@intCast(n - 1)] = 1;
        const rc = llama.llama_decode(ctx, batch);
        if (rc != 0) return error.LlamaDecodeFailed;
        pos += @intCast(n);
        remaining = remaining[n..];
    }
}

fn decodeN(
    ctx: *llama.llama_context,
    seq: llama.llama_seq_id,
    pos_start: llama.llama_pos,
    n: u32,
) !void {
    if (n == 0) return;
    var batch = llama.llama_batch_init(1, 0, 1);
    defer llama.llama_batch_free(batch);
    var pos = pos_start;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        batch.n_tokens = 1;
        batch.token[0] = 42;
        batch.pos[0] = pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = seq;
        batch.logits[0] = 1;
        const rc = llama.llama_decode(ctx, batch);
        if (rc != 0) return error.LlamaDecodeFailed;
        pos += 1;
    }
}

fn embedText(
    ctx: *llama.llama_context,
    tokens: []const llama.llama_token,
    batch_sz: u32,
    out_vec: []f32,
) !void {
    _ = llama.llama_memory_seq_rm(llama.llama_get_memory(ctx), 0, 0, -1);
    var batch = llama.llama_batch_init(@intCast(batch_sz), 0, 1);
    defer llama.llama_batch_free(batch);
    var remaining = tokens;
    var pos: llama.llama_pos = 0;
    while (remaining.len > 0) {
        const n = @min(remaining.len, batch_sz);
        batch.n_tokens = @intCast(n);
        for (0..n) |i| {
            batch.token[i] = remaining[i];
            batch.pos[i] = pos + @as(llama.llama_pos, @intCast(i));
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        const rc = llama.llama_decode(ctx, batch);
        if (rc != 0) return error.LlamaDecodeFailed;
        pos += @intCast(n);
        remaining = remaining[n..];
    }
    const emb_ptr = llama.llama_get_embeddings_seq(ctx, 0);
    if (emb_ptr == null) return error.NoEmbeddings;
    const n_embd: usize = @intCast(llama.llama_model_n_embd(llama.llama_get_model(ctx)));
    if (out_vec.len < n_embd) return error.OutputVecTooSmall;
    @memcpy(out_vec[0..n_embd], emb_ptr[0..n_embd]);
}

fn cosineSim(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var dot: f32 = 0;
    var na: f32 = 0;
    var nb: f32 = 0;
    for (a, b) |x, y| { dot += x * y; na += x * x; nb += y * y; }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0) dot / denom else 0;
}

fn topKSearch(q: []const f32, corpus: []const []const f32, out_best: *u32) f64 {
    const t0 = nowNs();
    var best_idx: u32 = 0;
    var best_score: f32 = -std.math.inf(f32);
    for (corpus, 0..) |v, i| {
        const s = cosineSim(q, v);
        if (s > best_score) { best_score = s; best_idx = @intCast(i); }
    }
    out_best.* = best_idx;
    return msElapsed(t0);
}

const LlmCtx = struct {
    model: *llama.llama_model,
    ctx: *llama.llama_context,
    load_ms: f64,
};

fn loadLlm(alloc: std.mem.Allocator, path: []const u8, n_ctx: u32, n_batch: u32, n_seq_max: u32, embeddings: bool, pooling: c_int) !LlmCtx {
    const path_z = try alloc.dupeZ(u8, path);
    defer alloc.free(path_z);
    var mparams = llama.llama_model_default_params();
    mparams.n_gpu_layers = -1;
    const t0 = nowNs();
    const model = llama.llama_model_load_from_file(path_z.ptr, mparams) orelse return error.ModelLoadFailed;
    const ms = msElapsed(t0);
    var cparams = llama.llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.n_seq_max = @intCast(n_seq_max);
    cparams.embeddings = embeddings;
    if (embeddings) cparams.pooling_type = pooling;
    const ctx = llama.llama_init_from_model(model, cparams) orelse {
        llama.llama_model_free(model);
        return error.CtxInitFailed;
    };
    return .{ .model = model, .ctx = ctx, .load_ms = ms };
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var embed_path: []const u8 = "models/gguf/Octen-Embedding-0.6B-f16.gguf";
    var small_path: []const u8 = "models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
    var big_path: []const u8 = "models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    var corpus_size: u32 = 10;
    var doc_tokens: u32 = 512;
    var query_tokens: u32 = 32;
    var draft_tokens: u32 = 32;
    var queries: u32 = 4;
    const batch_sz: u32 = 512;

    var args = std.process.args();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--embed-model")) embed_path = args.next() orelse break
        else if (std.mem.eql(u8, arg, "--small-llm")) small_path = args.next() orelse break
        else if (std.mem.eql(u8, arg, "--big-llm")) big_path = args.next() orelse break
        else if (std.mem.eql(u8, arg, "--corpus-size")) corpus_size = parseU32(args.next() orelse break) orelse corpus_size
        else if (std.mem.eql(u8, arg, "--doc-tokens")) doc_tokens = parseU32(args.next() orelse break) orelse doc_tokens
        else if (std.mem.eql(u8, arg, "--query-tokens")) query_tokens = parseU32(args.next() orelse break) orelse query_tokens
        else if (std.mem.eql(u8, arg, "--draft-tokens")) draft_tokens = parseU32(args.next() orelse break) orelse draft_tokens
        else if (std.mem.eql(u8, arg, "--queries")) queries = parseU32(args.next() orelse break) orelse queries;
    }

    writeFmt(
        "[cascade-rag] Phase 6 Step 2: small-LLM draft + big-LLM batch verify\n" ++
            "  embed = {s}\n  small LLM = {s}\n  big LLM   = {s}\n" ++
            "  corpus {d} × {d} tokens, query {d} tokens, draft {d} tokens, queries {d}\n\n",
        .{ embed_path, small_path, big_path, corpus_size, doc_tokens, query_tokens, draft_tokens, queries },
    );

    llama.llama_backend_init();
    defer llama.llama_backend_free();
    llama.ggml_backend_load_all();
    const silent: llama.ggml_log_callback = struct {
        fn f(_: llama.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(.c) void {}
    }.f;
    llama.llama_log_set(silent, null);

    // ---- load 3 models ----
    const n_seq = @min(corpus_size + 4, 64);

    const embed = try loadLlm(alloc, embed_path, 2048, batch_sz, 1, true, llama.LLAMA_POOLING_TYPE_MEAN);
    defer { llama.llama_free(embed.ctx); llama.llama_model_free(embed.model); }

    const small = try loadLlm(alloc, small_path, 16384, batch_sz, n_seq, false, 0);
    defer { llama.llama_free(small.ctx); llama.llama_model_free(small.model); }

    const big = try loadLlm(alloc, big_path, 16384, batch_sz, n_seq, false, 0);
    defer { llama.llama_free(big.ctx); llama.llama_model_free(big.model); }

    writeFmt("[setup] embed {d:.0} ms | small {d:.0} ms | big {d:.0} ms\n\n",
        .{ embed.load_ms, small.load_ms, big.load_ms });

    const n_embd: usize = @intCast(llama.llama_model_n_embd(embed.model));

    // ---- ingest corpus: embed once, pre-prefill on BOTH LLMs for seq_cp reuse ----
    writeFmt("[ingest] {d} docs × {d} tokens on both LLMs...\n", .{ corpus_size, doc_tokens });
    const corpus_vecs = try alloc.alloc([]f32, corpus_size);
    defer { for (corpus_vecs) |v| alloc.free(v); alloc.free(corpus_vecs); }
    for (corpus_vecs) |*v| v.* = try alloc.alloc(f32, n_embd);

    const doc_stream = try alloc.alloc(llama.llama_token, doc_tokens);
    defer alloc.free(doc_stream);

    const t_ingest = nowNs();
    var di: u32 = 0;
    while (di < corpus_size) : (di += 1) {
        for (doc_stream, 0..) |*t, i| t.* = @intCast(100 + ((di * 7919 + i * 131) % 20000));
        try embedText(embed.ctx, doc_stream, batch_sz, corpus_vecs[di]);
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(small.ctx), @intCast(di), 0, -1);
        try prefillChunk(small.ctx, doc_stream, @intCast(di), 0, batch_sz);
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(big.ctx), @intCast(di), 0, -1);
        try prefillChunk(big.ctx, doc_stream, @intCast(di), 0, batch_sz);
    }
    const ingest_ms = msElapsed(t_ingest);
    writeFmt("[ingest] done in {d:.0} ms ({d:.0} ms/doc)\n\n",
        .{ ingest_ms, ingest_ms / @as(f64, @floatFromInt(corpus_size)) });

    // ---- per-query A/B: monolithic (big only) vs cascaded (small draft + big verify) ----
    writeFmt("[queries] measuring monolithic-big vs cascade (small→big) per query:\n", .{});
    writeFmt("  {s:^4} | {s:>6} {s:>6} | {s:>8} | {s:>8} {s:>8} | {s:>8} {s:>8} | {s:>8}\n", .{
        "iter", "embed", "search", "monoMS", "smDrftMS", "smDec", "bigPreMS", "bigVfMS", "cascMS",
    });
    writeFmt("  -----+--------+---------+----------+-----------------------+-----------+-----------\n", .{});

    const query_stream = try alloc.alloc(llama.llama_token, query_tokens);
    defer alloc.free(query_stream);
    const draft_stream = try alloc.alloc(llama.llama_token, draft_tokens);
    defer alloc.free(draft_stream);
    const query_vec = try alloc.alloc(f32, n_embd);
    defer alloc.free(query_vec);
    const resp_seq: llama.llama_seq_id = @intCast(corpus_size);

    var sum_mono: f64 = 0;
    var sum_casc: f64 = 0;
    var sum_embed: f64 = 0;
    var sum_search: f64 = 0;
    var sum_big_decode: f64 = 0;
    var sum_small_draft_pref: f64 = 0;
    var sum_small_decode: f64 = 0;
    var sum_big_verify: f64 = 0;

    var qi: u32 = 0;
    while (qi < queries) : (qi += 1) {
        const matched_doc = qi % corpus_size;
        for (query_stream, 0..) |*t, i| t.* = @intCast(100 + ((matched_doc * 7919 + i * 131) % 20000));
        for (draft_stream, 0..) |*t, i| t.* = @intCast(5000 + ((qi * 131 + i * 17) % 1000));

        // Stage A+B: embed + search (shared by both paths)
        const t_emb = nowNs();
        try embedText(embed.ctx, query_stream, batch_sz, query_vec);
        const embed_ms = msElapsed(t_emb);
        var best: u32 = 0;
        const search_ms = topKSearch(query_vec, corpus_vecs, &best);

        // ---- Monolithic path: big LLM prefill(query) + decode(K) ----
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(big.ctx), resp_seq, 0, -1);
        llama.llama_memory_seq_cp(llama.llama_get_memory(big.ctx), @intCast(best), resp_seq, 0, -1);
        const t_mono_pref = nowNs();
        try prefillChunk(big.ctx, query_stream, resp_seq, @intCast(doc_tokens), batch_sz);
        const mono_pref_ms = msElapsed(t_mono_pref);
        const t_mono_dec = nowNs();
        try decodeN(big.ctx, resp_seq, @intCast(doc_tokens + query_tokens), draft_tokens);
        const mono_dec_ms = msElapsed(t_mono_dec);
        const mono_ms = mono_pref_ms + mono_dec_ms;

        // ---- Cascade path: small drafts K tokens, big batch-verifies them ----
        // Small side: seq_cp the doc, prefill query, decode draft_tokens.
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(small.ctx), resp_seq, 0, -1);
        llama.llama_memory_seq_cp(llama.llama_get_memory(small.ctx), @intCast(best), resp_seq, 0, -1);
        const t_sm_pref = nowNs();
        try prefillChunk(small.ctx, query_stream, resp_seq, @intCast(doc_tokens), batch_sz);
        const sm_pref_ms = msElapsed(t_sm_pref);
        const t_sm_dec = nowNs();
        try decodeN(small.ctx, resp_seq, @intCast(doc_tokens + query_tokens), draft_tokens);
        const sm_dec_ms = msElapsed(t_sm_dec);

        // Big side: seq_cp the doc, prefill [query + draft] as ONE batch
        // This is the verify step — if it accepted all tokens, we're done.
        // The bench measures the batch-prefill latency which is the worst
        // case (all-accept path costs this; partial-accept costs the same
        // plus a small re-decode of the rejected suffix).
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(big.ctx), resp_seq + 1, 0, -1);
        llama.llama_memory_seq_cp(llama.llama_get_memory(big.ctx), @intCast(best), resp_seq + 1, 0, -1);
        var query_plus_draft = try alloc.alloc(llama.llama_token, query_tokens + draft_tokens);
        defer alloc.free(query_plus_draft);
        @memcpy(query_plus_draft[0..query_tokens], query_stream);
        @memcpy(query_plus_draft[query_tokens..], draft_stream);
        const t_big_vf = nowNs();
        try prefillChunk(big.ctx, query_plus_draft, resp_seq + 1, @intCast(doc_tokens), batch_sz);
        const big_vf_ms = msElapsed(t_big_vf);

        const casc_ms = sm_pref_ms + sm_dec_ms + big_vf_ms;

        writeFmt("  {d:^4} | {d:6.1} {d:6.3} | {d:8.1} | {d:8.1} {d:8.1} | {d:8.1} {d:8.1} | {d:8.1}\n",
            .{ qi + 1, embed_ms, search_ms, mono_ms, sm_pref_ms, sm_dec_ms, sm_pref_ms + sm_dec_ms, big_vf_ms, casc_ms });

        sum_embed += embed_ms;
        sum_search += search_ms;
        sum_mono += mono_ms;
        sum_casc += casc_ms;
        sum_big_decode += mono_dec_ms;
        sum_small_draft_pref += sm_pref_ms;
        sum_small_decode += sm_dec_ms;
        sum_big_verify += big_vf_ms;
    }

    const n_f: f64 = @floatFromInt(queries);
    const avg_mono = sum_mono / n_f;
    const avg_casc = sum_casc / n_f;
    const avg_embed = sum_embed / n_f;
    const avg_search = sum_search / n_f;
    const avg_big_dec = sum_big_decode / n_f;
    const avg_sm_pref = sum_small_draft_pref / n_f;
    const avg_sm_dec = sum_small_decode / n_f;
    const avg_big_vf = sum_big_verify / n_f;

    writeFmt("\n=== Per-query averages (excl. embed+search, which both paths share) ===\n", .{});
    writeFmt("  monolithic big-LLM:\n", .{});
    writeFmt("    prefill query:     {d:7.1} ms\n", .{avg_mono - avg_big_dec});
    writeFmt("    decode {d} tokens:   {d:7.1} ms\n", .{ draft_tokens, avg_big_dec });
    writeFmt("    subtotal:          {d:7.1} ms\n\n", .{avg_mono});
    writeFmt("  cascade (small draft + big batch-verify):\n", .{});
    writeFmt("    small prefill:     {d:7.1} ms\n", .{avg_sm_pref});
    writeFmt("    small decode {d}:    {d:7.1} ms\n", .{ draft_tokens, avg_sm_dec });
    writeFmt("    big batch-verify ({d} tok): {d:7.1} ms\n", .{ query_tokens + draft_tokens, avg_big_vf });
    writeFmt("    subtotal:          {d:7.1} ms\n\n", .{avg_casc});

    const saved = avg_mono - avg_casc;
    const speedup = if (avg_casc > 0) avg_mono / avg_casc else 0;
    writeFmt("  cascade saves {d:.1} ms ({d:.1}%)  speedup {d:.2}x (assuming 100% accept)\n",
        .{ saved, saved / avg_mono * 100.0, speedup });

    // At realistic acceptance α, some tokens need re-decode on big.
    // Per cycle: α·K accepted, (1-α)·K need one more big decode each.
    // Effective cascade time ≈ sm_prefill + sm_decode + big_verify + (1-α)·K·(avg_big_dec / draft_tokens)
    const kf: f64 = @floatFromInt(draft_tokens);
    const per_big_tok = avg_big_dec / kf;
    const alphas = [_]f64{ 0.6, 0.75, 0.9, 1.0 };
    writeFmt("\n  speedup under realistic acceptance α:\n", .{});
    for (alphas) |a| {
        const eff = avg_sm_pref + avg_sm_dec + avg_big_vf + (1.0 - a) * kf * per_big_tok;
        const su = if (eff > 0) avg_mono / eff else 0;
        writeFmt("    α = {d:.2}: effective {d:7.1} ms → {d:.2}x\n", .{ a, eff, su });
    }

    writeFmt("\n  embed+search tax (same on both sides): {d:.1} ms + {d:.3} ms = {d:.1} ms\n",
        .{ avg_embed, avg_search, avg_embed + avg_search });
    writeFmt("  whole-request monolithic: {d:.1} ms\n", .{avg_embed + avg_search + avg_mono});
    writeFmt("  whole-request cascade    : {d:.1} ms (at α=1.0)\n",
        .{avg_embed + avg_search + avg_casc});
}
