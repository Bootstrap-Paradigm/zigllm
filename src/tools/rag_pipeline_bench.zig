// rag_pipeline_bench.zig — Phase 6 Step 1: end-to-end RAG pipeline measurement.
//
// Answers the concrete question: for a production RAG request, where is
// wall-clock spent, and what would pipelining N+1 embed ‖ N decode save?
//
// Stages measured:
//   A. embed query     (Octen 0.6B fp16)
//   B. cosine top-K    (CPU linear scan over pre-embedded corpus)
//   C. prefill         (Qwen Q4, with seq_cp prefix cache if doc known)
//   D. decode          (Qwen Q4, K tokens)
//
// Corpus is synthetic: N random-ish "doc" strings, pre-embedded on startup.
// This is NOT a retrieval quality benchmark — token identity doesn't matter
// for latency. What matters is that every forward pass costs what it would
// in production.
//
// Build: zig build rag-pipeline-bench
// Run:   ./zig-out/bin/rag-pipeline-bench \
//           --embed-model models/gguf/Octen-Embedding-0.6B-f16.gguf \
//           --llm-model models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
//           --corpus-size 50 --doc-tokens 512 --queries 6 --decode-tokens 64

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

// ---- llama.cpp helpers ----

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

// ---- Embedding helpers ----
//
// Octen is a Qwen3-family embed model. llama.cpp treats it like any encoder:
// call llama_decode on all tokens, then read llama_get_embeddings_ith(-1)
// (mean-pooled output or last-token hidden, depending on model).
//
// We allocate a new llama_context with pooling_type=MEAN so the output is a
// single 1024-dim vector regardless of input length. The ctx stays alive
// across queries so the model stays warm.

fn embedText(
    ctx: *llama.llama_context,
    tokens: []const llama.llama_token,
    batch_sz: u32,
    out_vec: []f32,
) !void {
    // Clear any prior seq state — embed contexts don't need continuity.
    _ = llama.llama_memory_seq_rm(llama.llama_get_memory(ctx), 0, 0, -1);

    var batch = llama.llama_batch_init(@intCast(batch_sz), 0, 1);
    defer llama.llama_batch_free(batch);

    // Chunked prefill with logits on all tokens (some models only pool over
    // requested output tokens).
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

    // Read the pooled sequence embedding.
    const emb_ptr = llama.llama_get_embeddings_seq(ctx, 0);
    if (emb_ptr == null) return error.NoEmbeddings;
    const n_embd_signed = llama.llama_model_n_embd(llama.llama_get_model(ctx));
    const n_embd: usize = @intCast(n_embd_signed);
    if (out_vec.len < n_embd) return error.OutputVecTooSmall;
    const src_bytes = emb_ptr[0..n_embd];
    @memcpy(out_vec[0..n_embd], src_bytes);
}

fn cosineSimilarity(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var dot: f32 = 0;
    var na: f32 = 0;
    var nb: f32 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0) dot / denom else 0;
}

/// Find the index of the corpus vector with highest cosine similarity to
/// the query. Linear scan — O(N·D). For N≤10k, D=1024 this is sub-ms on CPU.
fn topKSearch(
    query_vec: []const f32,
    corpus: []const []const f32,
    out_best: *u32,
) f64 {
    const t0 = nowNs();
    var best_idx: u32 = 0;
    var best_score: f32 = -std.math.inf(f32);
    for (corpus, 0..) |vec, i| {
        const s = cosineSimilarity(query_vec, vec);
        if (s > best_score) {
            best_score = s;
            best_idx = @intCast(i);
        }
    }
    out_best.* = best_idx;
    return msElapsed(t0);
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    // --- args ---
    var embed_path: []const u8 = "models/gguf/Octen-Embedding-0.6B-f16.gguf";
    var llm_path: []const u8 = "models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    var corpus_size: u32 = 50;
    var doc_tokens: u32 = 512;
    var query_tokens: u32 = 32;
    var queries: u32 = 6;
    var decode_tokens: u32 = 64;
    const batch_sz: u32 = 512;

    var args = std.process.args();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--embed-model")) {
            embed_path = args.next() orelse break;
        } else if (std.mem.eql(u8, arg, "--llm-model")) {
            llm_path = args.next() orelse break;
        } else if (std.mem.eql(u8, arg, "--corpus-size")) {
            corpus_size = parseU32(args.next() orelse break) orelse corpus_size;
        } else if (std.mem.eql(u8, arg, "--doc-tokens")) {
            doc_tokens = parseU32(args.next() orelse break) orelse doc_tokens;
        } else if (std.mem.eql(u8, arg, "--query-tokens")) {
            query_tokens = parseU32(args.next() orelse break) orelse query_tokens;
        } else if (std.mem.eql(u8, arg, "--queries")) {
            queries = parseU32(args.next() orelse break) orelse queries;
        } else if (std.mem.eql(u8, arg, "--decode-tokens")) {
            decode_tokens = parseU32(args.next() orelse break) orelse decode_tokens;
        }
    }

    writeFmt("[rag-pipeline-bench] Phase 6: end-to-end RAG stage measurement\n" ++
        "  embed model: {s}\n" ++
        "  llm model  : {s}\n" ++
        "  corpus     : {d} docs × {d} tokens\n" ++
        "  per query  : {d} query tokens, {d} decode tokens\n" ++
        "  queries    : {d}\n\n", .{ embed_path, llm_path, corpus_size, doc_tokens, query_tokens, decode_tokens, queries });

    llama.llama_backend_init();
    defer llama.llama_backend_free();
    llama.ggml_backend_load_all();
    const silent_log: llama.ggml_log_callback = struct {
        fn f(_: llama.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(.c) void {}
    }.f;
    llama.llama_log_set(silent_log, null);

    // ---- Stage A setup: embedding model ----
    writeFmt("[setup] loading embedding model...\n", .{});
    const embed_path_z = try alloc.dupeZ(u8, embed_path);
    defer alloc.free(embed_path_z);
    var embed_mparams = llama.llama_model_default_params();
    embed_mparams.n_gpu_layers = -1;
    const t_em_load = nowNs();
    const embed_model = llama.llama_model_load_from_file(embed_path_z.ptr, embed_mparams) orelse {
        writeFmt("FATAL: embed model load failed\n", .{});
        return;
    };
    defer llama.llama_model_free(embed_model);
    const em_load_ms = msElapsed(t_em_load);

    var embed_cparams = llama.llama_context_default_params();
    embed_cparams.n_ctx = 2048;
    embed_cparams.n_batch = batch_sz;
    embed_cparams.n_ubatch = batch_sz;
    embed_cparams.embeddings = true;
    embed_cparams.pooling_type = llama.LLAMA_POOLING_TYPE_MEAN;
    const embed_ctx = llama.llama_init_from_model(embed_model, embed_cparams) orelse return;
    defer llama.llama_free(embed_ctx);
    const n_embd: usize = @intCast(llama.llama_model_n_embd(embed_model));
    writeFmt("[setup] embed model loaded in {d:.0} ms, n_embd = {d}\n", .{ em_load_ms, n_embd });

    // ---- Stage C/D setup: LLM ----
    writeFmt("[setup] loading LLM...\n", .{});
    const llm_path_z = try alloc.dupeZ(u8, llm_path);
    defer alloc.free(llm_path_z);
    var llm_mparams = llama.llama_model_default_params();
    llm_mparams.n_gpu_layers = -1;
    const t_llm_load = nowNs();
    const llm_model = llama.llama_model_load_from_file(llm_path_z.ptr, llm_mparams) orelse {
        writeFmt("FATAL: llm model load failed\n", .{});
        return;
    };
    defer llama.llama_model_free(llm_model);
    const llm_load_ms = msElapsed(t_llm_load);

    var llm_cparams = llama.llama_context_default_params();
    llm_cparams.n_ctx = 16384;
    llm_cparams.n_batch = batch_sz;
    llm_cparams.n_ubatch = batch_sz;
    llm_cparams.n_seq_max = @intCast(@min(corpus_size + 2, 64));
    const llm_ctx = llama.llama_init_from_model(llm_model, llm_cparams) orelse return;
    defer llama.llama_free(llm_ctx);
    writeFmt("[setup] LLM loaded in {d:.0} ms\n\n", .{llm_load_ms});

    // ---- Corpus ingestion: embed + pre-prefill each doc on its own seq ----
    writeFmt("[ingest] building corpus of {d} synthetic docs...\n", .{corpus_size});
    const corpus_vecs = try alloc.alloc([]f32, corpus_size);
    defer {
        for (corpus_vecs) |v| alloc.free(v);
        alloc.free(corpus_vecs);
    }
    for (corpus_vecs) |*v| v.* = try alloc.alloc(f32, n_embd);

    // Each doc's text is just a distinct deterministic token stream.
    const doc_stream = try alloc.alloc(llama.llama_token, doc_tokens);
    defer alloc.free(doc_stream);

    var total_embed_ingest_ms: f64 = 0;
    var total_prefill_ingest_ms: f64 = 0;
    var di: u32 = 0;
    while (di < corpus_size) : (di += 1) {
        // Generate doc tokens deterministically from index so each doc is distinct.
        for (doc_stream, 0..) |*t, i| t.* = @intCast(100 + ((di * 7919 + i * 131) % 20000));

        // Stage A' (ingest): embed the doc → store vector.
        const t0 = nowNs();
        try embedText(embed_ctx, doc_stream, batch_sz, corpus_vecs[di]);
        total_embed_ingest_ms += msElapsed(t0);

        // Stage C' (ingest): prefill the doc on seq=di so we can seq_cp later.
        const t1 = nowNs();
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(llm_ctx), @intCast(di), 0, -1);
        try prefillChunk(llm_ctx, doc_stream, @intCast(di), 0, batch_sz);
        total_prefill_ingest_ms += msElapsed(t1);
    }
    const avg_embed_ingest = total_embed_ingest_ms / @as(f64, @floatFromInt(corpus_size));
    const avg_prefill_ingest = total_prefill_ingest_ms / @as(f64, @floatFromInt(corpus_size));
    writeFmt(
        "[ingest] done: {d} docs\n" ++
        "  avg embed/doc:   {d:6.1} ms\n" ++
        "  avg prefill/doc: {d:6.1} ms (staged on seq=doc_idx for seq_cp reuse)\n" ++
        "  total ingest:    {d:6.1} ms\n\n",
        .{ corpus_size, avg_embed_ingest, avg_prefill_ingest, total_embed_ingest_ms + total_prefill_ingest_ms },
    );

    // ---- Query loop: embed + search + prefix-cache prefill + decode ----
    writeFmt("[queries] running {d} queries, per-stage timings:\n", .{queries});
    writeFmt("  {s:^4} | {s:>7} | {s:>7} | {s:>7} | {s:>8} | {s:>8}\n", .{ "iter", "embedMS", "searchMS", "prefillMS", "decodeMS", "totalMS" });
    writeFmt("  -----+---------+----------+-----------+----------+----------\n", .{});

    const query_stream = try alloc.alloc(llama.llama_token, query_tokens);
    defer alloc.free(query_stream);
    const query_vec = try alloc.alloc(f32, n_embd);
    defer alloc.free(query_vec);

    // Total accumulators
    var total_embed_ms: f64 = 0;
    var total_search_ms: f64 = 0;
    var total_prefill_ms: f64 = 0;
    var total_decode_ms: f64 = 0;

    // Response seq id is picked fresh per query (outside corpus range).
    const response_seq: llama.llama_seq_id = @intCast(corpus_size);

    var qi: u32 = 0;
    while (qi < queries) : (qi += 1) {
        // Build a query: deterministic stream bias-matched to corpus doc (qi % corpus_size)
        // so the embed-similarity returns a predictable "doc hit".
        const matched_doc = qi % corpus_size;
        for (query_stream, 0..) |*t, i| t.* = @intCast(100 + ((matched_doc * 7919 + i * 131) % 20000));

        // Stage A: embed query
        const t_embed = nowNs();
        try embedText(embed_ctx, query_stream, batch_sz, query_vec);
        const embed_ms = msElapsed(t_embed);

        // Stage B: top-K search
        var best: u32 = 0;
        const search_ms = topKSearch(query_vec, corpus_vecs, &best);

        // Stage C: prefill via seq_cp from matched doc + prefill query suffix
        const t_prefill = nowNs();
        _ = llama.llama_memory_seq_rm(llama.llama_get_memory(llm_ctx), response_seq, 0, -1);
        llama.llama_memory_seq_cp(llama.llama_get_memory(llm_ctx), @intCast(best), response_seq, 0, -1);
        try prefillChunk(llm_ctx, query_stream, response_seq, @intCast(doc_tokens), batch_sz);
        const prefill_ms = msElapsed(t_prefill);

        // Stage D: decode
        const t_decode = nowNs();
        try decodeN(llm_ctx, response_seq, @intCast(doc_tokens + query_tokens), decode_tokens);
        const decode_ms = msElapsed(t_decode);

        const total_ms = embed_ms + search_ms + prefill_ms + decode_ms;
        writeFmt("  {d:^4} | {d:7.1} | {d:8.3} | {d:9.1} | {d:8.1} | {d:8.1}\n",
            .{ qi + 1, embed_ms, search_ms, prefill_ms, decode_ms, total_ms });

        total_embed_ms += embed_ms;
        total_search_ms += search_ms;
        total_prefill_ms += prefill_ms;
        total_decode_ms += decode_ms;
    }

    const n_f: f64 = @floatFromInt(queries);
    const avg_embed = total_embed_ms / n_f;
    const avg_search = total_search_ms / n_f;
    const avg_prefill = total_prefill_ms / n_f;
    const avg_decode = total_decode_ms / n_f;
    const avg_total = avg_embed + avg_search + avg_prefill + avg_decode;

    writeFmt("\n=== Per-query averages ===\n", .{});
    writeFmt("  A. embed query:   {d:7.1} ms  ({d:5.1}%)\n", .{ avg_embed, avg_embed / avg_total * 100 });
    writeFmt("  B. cosine search: {d:7.3} ms  ({d:5.1}%)\n", .{ avg_search, avg_search / avg_total * 100 });
    writeFmt("  C. prefill:       {d:7.1} ms  ({d:5.1}%)\n", .{ avg_prefill, avg_prefill / avg_total * 100 });
    writeFmt("  D. decode:        {d:7.1} ms  ({d:5.1}%)\n", .{ avg_decode, avg_decode / avg_total * 100 });
    writeFmt("  ---\n", .{});
    writeFmt("  total:            {d:7.1} ms\n\n", .{avg_total});

    // ---- Pipeline overlap analysis ----
    //
    // Serial pipeline: per-query time = A + B + C + D.
    // Two-stage pipelined: N's D overlaps with (N+1)'s A+B+C.
    //
    //   query 1: [AAAA][B][CCC][DDDDDDDDDDDDD]
    //   query 2:                 [AAAA][B][CCC][DDDDDDDDDDDDD]
    //
    // Per-query effective latency in steady state:
    //   max(A+B+C, D) per request — the pipeline's slowest stage wins.
    // Throughput (req/s) = 1 / max(A+B+C, D).
    //
    // Overlap is only real if A+B+C and D use different resources (GPU vs
    // CPU, or different GPU queues with different bottlenecks). On M1 Max:
    //   A runs on GPU (embed model forward) → contends with D for SIMD.
    //   B runs on CPU (pure f32 dot products, AMX-assisted).  Independent.
    //   C runs on GPU prefill → contends with D.
    //
    // Realistic overlap: only B can truly hide behind D. A and C compete
    // with D for GPU SIMD units (exp 33 showed 6.5% overlap for
    // GPU-compute ‖ GPU-compute). So the pipelining gain is modest unless
    // A moves to ANE or CPU.

    const stage_ABC = avg_embed + avg_search + avg_prefill;
    const pipelined_serial_slow = if (stage_ABC > avg_decode) stage_ABC else avg_decode;
    const naive_speedup = if (pipelined_serial_slow > 0) avg_total / pipelined_serial_slow else 0;
    const throughput_req_per_s = if (pipelined_serial_slow > 0) 1000.0 / pipelined_serial_slow else 0;

    // Realistic pipelining: only B overlaps with D. A+C still serial to D because
    // they share GPU SIMD.
    const realistic_per_query = avg_embed + avg_prefill + avg_decode + @max(0.0, avg_search - 0.5);
    const realistic_speedup = if (realistic_per_query > 0) avg_total / realistic_per_query else 0;

    writeFmt("=== Pipeline overlap analysis ===\n", .{});
    writeFmt("  Naive 2-stage pipeline (ABC ‖ D, assume perfect overlap):\n", .{});
    writeFmt("    steady-state per-req latency: {d:7.1} ms\n", .{pipelined_serial_slow});
    writeFmt("    throughput:                   {d:5.1} req/s\n", .{throughput_req_per_s});
    writeFmt("    naive speedup vs serial:      {d:5.2}x\n\n", .{naive_speedup});

    writeFmt("  Realistic pipeline (only B hides; A and C share GPU SIMD with D):\n", .{});
    writeFmt("    effective per-req latency:    {d:7.1} ms\n", .{realistic_per_query});
    writeFmt("    realistic speedup vs serial:  {d:5.2}x\n\n", .{realistic_speedup});

    writeFmt("=== Where pipelining would actually help ===\n", .{});
    if (avg_embed > 5.0) {
        writeFmt("  * Embed stage ({d:.1} ms) is non-trivial. Running embed on ANE while\n", .{avg_embed});
        writeFmt("    target decode runs on GPU would fully hide A behind D.\n", .{});
        writeFmt("    Requires Octen → CoreML MLProgram conversion.\n", .{});
    }
    if (avg_prefill > 20.0) {
        writeFmt("  * Prefill ({d:.1} ms) means the prefix cache is missing for these queries.\n", .{avg_prefill});
        writeFmt("    Enlarging cache coverage or warming it during quiet periods would help.\n", .{});
    }
    writeFmt("  * Batch N concurrent requests: their decodes can share one forward\n", .{});
    writeFmt("    pass via continuous batching → reduces D by ~1/N for same-doc queries.\n", .{});
    writeFmt("  * Precompute + persist: corpus embed ({d:.0} ms one-time) + per-doc prefill\n", .{total_embed_ingest_ms});
    writeFmt("    ({d:.0} ms one-time) amortize over all future queries.\n", .{total_prefill_ingest_ms});
}
