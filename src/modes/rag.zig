// rag.zig — RAG CLI orchestrator.
//
// Subcommands:
//   rag ingest  -c NAME -m MODEL.gguf [-f FILE | --text STR] [--doc-id ID]
//               [--chunk-bytes N] [--overlap-bytes N] [--root DIR]
//   rag search  -c NAME -m MODEL.gguf  -q QUERY  [-k N] [--root DIR]
//   rag stats   -c NAME  [--root DIR]
//   rag delete  -c NAME --doc-id ID   [--root DIR]
//
// Shared load-policy flags for ingest/search/tui:
//   --auto-fit
//   --gpu-layers N
//   --flash-attn auto|on|off
//
// Defaults:
//   --root DIR         -> ./zigllm_rag
//   --chunk-bytes N    -> 2048 (~512 tokens for English)
//   --overlap-bytes N  -> 256
//   -k N               -> 5
//
// The model_id recorded in config.json is the basename of MODEL.gguf.
// Opening a collection with a different model is rejected.

const std = @import("std");
const build_config = @import("config");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const Engine = engine_mod.Engine;
const embed_provider_factory = @import("embed_provider_factory.zig");
const retrieval = @import("retrieval");

pub const RagError = error{
    InvalidSubcommand,
    InvalidFlashAttn,
    InvalidGpuLayers,
    MissingRequiredArg,
    NoInputSource,
    MissingQuery,
    MissingCollection,
    MissingModel,
};

pub const Subcommand = enum { ingest, search, stats, delete, tui };

pub const Mode = enum { dense, hybrid };

/// Output format for `rag search`.
///   text — human-readable multi-line, default; unstable.
///   tsv  — one hit per line: `score\tdoc_id\tchunk_idx\tid\ttext`. Stable.
///   json — one JSON object per line (JSONL). Stable, jq-friendly.
/// tsv and json are the fzf/rg/jq composition surface.
pub const Format = enum { text, tsv, json };

pub const Args = struct {
    sub: Subcommand,
    collection: []const u8 = "",
    root: []const u8 = "./zigllm_rag",
    /// Direct model path. If set, overrides --profile.
    model_path: []const u8 = "",
    /// Named profile ("fast" / "balanced" / "quality" / "nomic_8k"). The
    /// compiler routes to a concrete model via
    /// retrieval.embedders.lookup(). Defaults to quality (Octen 0.6B) —
    /// backward-compatible.
    profile: ?retrieval.embedders.Profile = null,
    file: []const u8 = "",
    inline_text: []const u8 = "",
    doc_id: []const u8 = "",
    query: []const u8 = "",
    k: u32 = 5,
    chunk_bytes: u32 = 2048,
    overlap_bytes: u32 = 256,
    mode: Mode = .hybrid,
    explain: bool = false,
    format: Format = .text,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
};

pub fn parseArgs(argv: [][]const u8) !Args {
    if (argv.len == 0) return error.InvalidSubcommand;
    const sub = std.meta.stringToEnum(Subcommand, argv[0]) orelse return error.InvalidSubcommand;

    var a: Args = .{ .sub = sub };
    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        const next = if (i + 1 < argv.len) argv[i + 1] else "";
        if (std.mem.eql(u8, arg, "-c") or std.mem.eql(u8, arg, "--collection")) {
            a.collection = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) {
            a.model_path = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "-f") or std.mem.eql(u8, arg, "--file")) {
            a.file = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--text")) {
            a.inline_text = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--doc-id")) {
            a.doc_id = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "-q") or std.mem.eql(u8, arg, "--query")) {
            a.query = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "-k")) {
            a.k = std.fmt.parseInt(u32, next, 10) catch 5;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--chunk-bytes")) {
            a.chunk_bytes = std.fmt.parseInt(u32, next, 10) catch 2048;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--overlap-bytes")) {
            a.overlap_bytes = std.fmt.parseInt(u32, next, 10) catch 256;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--root")) {
            a.root = next;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--mode")) {
            a.mode = std.meta.stringToEnum(Mode, next) orelse .hybrid;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--explain")) {
            a.explain = true;
        } else if (std.mem.eql(u8, arg, "--format")) {
            a.format = std.meta.stringToEnum(Format, next) orelse .text;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--auto-fit")) {
            a.auto_fit = true;
        } else if (std.mem.eql(u8, arg, "--gpu-layers")) {
            const parsed = std.fmt.parseInt(i32, next, 10) catch return error.InvalidGpuLayers;
            if (parsed < -1) return error.InvalidGpuLayers;
            a.gpu_layers_override = parsed;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--flash-attn")) {
            a.flash_attn = engine_mod.FlashAttentionMode.parse(next) orelse return error.InvalidFlashAttn;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            a.profile = retrieval.embedders.parseProfile(next);
            i += 1;
        }
    }
    return a;
}

/// Resolve `(args.model_path, args.profile)` into a concrete model path.
/// Explicit --model wins; otherwise resolve --profile via registry;
/// otherwise error. Caller owns the returned slice.
fn resolveModel(alloc: std.mem.Allocator, args: Args) !struct { path: []u8, spec: ?*const retrieval.embedders.Spec } {
    if (args.model_path.len > 0) {
        return .{ .path = try alloc.dupe(u8, args.model_path), .spec = null };
    }
    if (args.profile) |p| {
        const spec = retrieval.embedders.lookup(p);
        const path = try retrieval.embedders.modelPath(alloc, build_config.models_root, spec);
        return .{ .path = path, .spec = spec };
    }
    return error.MissingModel;
}

pub fn run(alloc: std.mem.Allocator, argv: [][]const u8) !void {
    var args = try parseArgs(argv);
    if (args.collection.len == 0) return error.MissingCollection;

    // If the user passed --profile but not --model, resolve now so
    // downstream code sees a fully-populated args.model_path.
    var resolved_path: ?[]u8 = null;
    defer if (resolved_path) |p| alloc.free(p);
    if (args.model_path.len == 0 and args.profile != null) {
        const r = try resolveModel(alloc, args);
        resolved_path = r.path;
        args.model_path = r.path;
        if (r.spec) |spec| {
            const stderr = std.fs.File{ .handle = std.posix.STDERR_FILENO };
            var wbuf: [512]u8 = undefined;
            var fbs = std.io.fixedBufferStream(&wbuf);
            retrieval.embedders.witnessLine(fbs.writer(), spec) catch {};
            _ = stderr.write(fbs.getWritten()) catch 0;
        }
    }

    switch (args.sub) {
        .ingest => try runIngest(alloc, args),
        .search => try runSearch(alloc, args),
        .stats => try runStats(alloc, args),
        .delete => try runDelete(alloc, args),
        .tui => try runTui(alloc, args),
    }
}

fn runTui(alloc: std.mem.Allocator, args: Args) !void {
    if (args.model_path.len == 0) return error.MissingModel;
    const model_z = try alloc.dupeZ(u8, args.model_path);
    defer alloc.free(model_z);

    const tui = @import("rag_tui.zig");
    try tui.run(alloc, .{
        .collection = args.collection,
        .model_path = model_z,
        .rag_root = args.root,
        .k = args.k,
        .auto_fit = args.auto_fit,
        .gpu_layers_override = args.gpu_layers_override,
        .flash_attn = args.flash_attn,
    });
}

// ============================================================================
// ingest
// ============================================================================

fn runIngest(alloc: std.mem.Allocator, args: Args) !void {
    if (args.model_path.len == 0) return error.MissingModel;
    if (args.file.len == 0 and args.inline_text.len == 0) return error.NoInputSource;

    const text = if (args.file.len > 0)
        try readFileAll(alloc, args.file)
    else
        try alloc.dupe(u8, args.inline_text);
    defer alloc.free(text);

    const chunks = try retrieval.chunker.chunk(alloc, text, .{
        .target_bytes = args.chunk_bytes,
        .overlap_bytes = args.overlap_bytes,
    });
    defer alloc.free(chunks);

    std.debug.print("[rag.ingest] {d} chunks from {d} bytes\n", .{ chunks.len, text.len });

    // Load embedding engine.
    const model_z = try alloc.dupeZ(u8, args.model_path);
    defer alloc.free(model_z);

    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    // Batch size for batched embedding. Must fit within n_seq_max and,
    // with chunks of `target_bytes/4` tokens each, within n_ctx too.
    // Keep this a round number that divides common chunk counts nicely.
    const INGEST_BATCH: u32 = 16;

    // n_ctx has to cover `INGEST_BATCH * max_chunk_tokens` for batched
    // decode. With chunk_bytes=2048 (~512 tokens), we need ~8192 at B=16.
    const needed_ctx: u32 = @max(4096, INGEST_BATCH * (args.chunk_bytes / 3 + 128));
    const gpu_layers = resolveLoadPolicy("rag.ingest", model_z, needed_ctx, args.auto_fit, args.gpu_layers_override, args.flash_attn);

    var eng = try Engine.init(alloc, .{
        .model_path = model_z,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = INGEST_BATCH,
        .flash_attn = args.flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    });
    defer eng.deinit();

    const n_dim = eng.nEmbd();
    const model_id = std.fs.path.basename(args.model_path);
    var provider_impl = try embed_provider_factory.init(alloc, model_id, &eng, INGEST_BATCH);
    defer provider_impl.deinit();

    const cache = try openEmbedCache(alloc, args.root, model_id, n_dim);
    defer if (cache) |cc| cc.close();

    const dir_path = try std.fs.path.join(alloc, &.{ args.root, args.collection });
    defer alloc.free(dir_path);

    var store = try retrieval.VectorStore.open(alloc, dir_path, .{
        .n_dim = n_dim,
        .model_id = model_id,
    });
    defer store.close();

    var scheduler = retrieval.Scheduler.init(.{
        .provider = provider_impl.provider(),
        .cache = cache,
    });

    const stats_before = scheduler.stats;
    var vec_arena = std.heap.ArenaAllocator.init(alloc);
    defer vec_arena.deinit();
    const vec_alloc = vec_arena.allocator();
    const batch_texts = try vec_alloc.alloc([]const u8, chunks.len);
    const vec_storage = try vec_alloc.alloc(f32, chunks.len * n_dim);
    const batch_out_vecs = try vec_alloc.alloc([]f32, chunks.len);
    const inputs_buf = try vec_alloc.alloc(retrieval.AddInput, chunks.len);
    for (batch_out_vecs, 0..) |*v, i| {
        v.* = vec_storage[i * n_dim .. (i + 1) * n_dim];
        const slice = chunks[i].slice(text);
        batch_texts[i] = slice;
        inputs_buf[i] = .{
            .text = slice,
            .doc_id = if (args.doc_id.len > 0) args.doc_id else args.file,
            .chunk_idx = @intCast(i),
        };
    }

    const t_embed_start = std.time.nanoTimestamp();
    try embedBatchWithScheduler(alloc, &scheduler, batch_texts, batch_out_vecs);
    const embed_ms = @as(u64, @intCast(@divFloor(std.time.nanoTimestamp() - t_embed_start, 1_000_000)));

    const res = try store.add(inputs_buf, batch_out_vecs, alloc);
    defer {
        for (res.ids) |id| alloc.free(id);
        alloc.free(res.ids);
    }

    const stats_after = scheduler.stats;
    const n_hits = stats_after.cache_hits - stats_before.cache_hits;
    const n_miss = stats_after.cache_misses - stats_before.cache_misses;
    std.debug.print(
        "[rag.ingest] chunks={d}  cache=({d} hit, {d} miss)  embed={d} ms ({d:.1} ms/miss, B={d})  added={d}  skipped={d}  total_active={d}\n",
        .{
            chunks.len,           n_hits,              n_miss, embed_ms, if (n_miss > 0) @as(f64, @floatFromInt(embed_ms)) / @as(f64, @floatFromInt(n_miss)) else 0.0, INGEST_BATCH, res.added,
            res.skipped_existing, store.countActive(),
        },
    );
}

// ============================================================================
// search
// ============================================================================

fn runSearch(alloc: std.mem.Allocator, args: Args) !void {
    if (args.model_path.len == 0) return error.MissingModel;
    if (args.query.len == 0) return error.MissingQuery;

    const model_z = try alloc.dupeZ(u8, args.model_path);
    defer alloc.free(model_z);

    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    const needed_ctx: u32 = 4096;
    const gpu_layers = resolveLoadPolicy("rag.search", model_z, needed_ctx, args.auto_fit, args.gpu_layers_override, args.flash_attn);

    var eng = try Engine.init(alloc, .{
        .model_path = model_z,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = args.flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    });
    defer eng.deinit();

    const n_dim = eng.nEmbd();
    const model_id = std.fs.path.basename(args.model_path);
    var provider_impl = try embed_provider_factory.init(alloc, model_id, &eng, 1);
    defer provider_impl.deinit();

    const cache = try openEmbedCache(alloc, args.root, model_id, n_dim);
    defer if (cache) |cc| cc.close();

    const dir_path = try std.fs.path.join(alloc, &.{ args.root, args.collection });
    defer alloc.free(dir_path);

    var store = try retrieval.VectorStore.open(alloc, dir_path, .{
        .n_dim = n_dim,
        .model_id = model_id,
        .create = false,
    });
    defer store.close();

    var scheduler = retrieval.Scheduler.init(.{
        .provider = provider_impl.provider(),
        .cache = cache,
    });
    const q_vec = try alloc.alloc(f32, n_dim);
    defer alloc.free(q_vec);
    try embedQueryWithScheduler(alloc, &scheduler, args.query, q_vec);

    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var obuf: [16 * 1024]u8 = undefined;

    if (args.explain) {
        const hits = try store.queryExplain(q_vec, args.query, args.k, alloc);
        defer alloc.free(hits);
        try writeExplainHits(stdout, &obuf, args, hits);
        return;
    }

    const hits = switch (args.mode) {
        .dense => try store.query(q_vec, args.k, null, alloc),
        .hybrid => try store.queryHybrid(q_vec, args.query, args.k, alloc),
    };
    defer alloc.free(hits);

    try writeSearchHits(stdout, &obuf, args, hits);
}

/// Writer that honors `args.format`. `text` is the existing pretty form;
/// tsv and json are stable contracts intended for downstream tools.
fn writeSearchHits(
    stdout: std.fs.File,
    obuf: []u8,
    args: Args,
    hits: []retrieval.Hit,
) !void {
    switch (args.format) {
        .text => {
            const kind = switch (args.mode) {
                .dense => "dense",
                .hybrid => "hybrid",
            };
            const header = std.fmt.bufPrint(obuf, "[rag.search:{s}] query=\"{s}\" hits={d}\n", .{ kind, args.query, hits.len }) catch "[rag.search]\n";
            _ = stdout.write(header) catch 0;
            for (hits, 0..) |h, i| {
                var pbuf: [200]u8 = undefined;
                const preview = trimPreview(&pbuf, h.text);
                const line = std.fmt.bufPrint(
                    obuf,
                    "  {d:2}. score={d:6.4}  doc={s}  chunk={d}\n      {s}\n",
                    .{ i + 1, h.score, h.doc_id, h.chunk_idx, preview },
                ) catch continue;
                _ = stdout.write(line) catch 0;
            }
        },
        .tsv => {
            // Columns (stable): score  doc_id  chunk_idx  id  text_single_line
            for (hits) |h| {
                const single = collapseWhitespace(h.text, obuf);
                const line = std.fmt.bufPrint(
                    obuf[single.len..],
                    "{d:.6}\t{s}\t{d}\t{s}\t{s}\n",
                    .{ h.score, h.doc_id, h.chunk_idx, h.id, single },
                ) catch continue;
                _ = stdout.write(line) catch 0;
            }
        },
        .json => {
            // JSONL — one object per hit.
            for (hits) |h| {
                var line_buf: [8192]u8 = undefined;
                var fbs = std.io.fixedBufferStream(&line_buf);
                const w = fbs.writer();
                w.writeByte('{') catch continue;
                w.print("\"score\":{d:.6},\"doc_id\":\"", .{h.score}) catch continue;
                writeJsonEscaped(w, h.doc_id) catch continue;
                w.print("\",\"chunk_idx\":{d},\"id\":\"", .{h.chunk_idx}) catch continue;
                writeJsonEscaped(w, h.id) catch continue;
                w.writeAll("\",\"text\":\"") catch continue;
                writeJsonEscaped(w, h.text) catch continue;
                w.writeAll("\"}\n") catch continue;
                _ = stdout.write(fbs.getWritten()) catch 0;
            }
        },
    }
}

fn writeExplainHits(
    stdout: std.fs.File,
    obuf: []u8,
    args: Args,
    hits: []retrieval.VectorStore.ExplainHit,
) !void {
    switch (args.format) {
        .text => {
            const hdr = std.fmt.bufPrint(obuf, "[rag.explain] query=\"{s}\" hits={d} (dense + bm25, rrf)\n", .{ args.query, hits.len }) catch "[rag.explain]\n";
            _ = stdout.write(hdr) catch 0;
            for (hits, 0..) |h, i| {
                var pbuf: [200]u8 = undefined;
                const preview = trimPreview(&pbuf, h.text);
                const dr = if (h.dense_rank) |r| @as(i32, @intCast(r)) else -1;
                const sr = if (h.sparse_rank) |r| @as(i32, @intCast(r)) else -1;
                const ds = h.dense_score orelse 0;
                const ss = h.sparse_score orelse 0;
                const line = std.fmt.bufPrint(
                    obuf,
                    "  {d:2}. rrf={d:7.4}  dense(r={d:3},s={d:6.3})  bm25(r={d:3},s={d:7.3})  doc={s}\n      {s}\n",
                    .{ i + 1, h.fused_score, dr, ds, sr, ss, h.doc_id, preview },
                ) catch continue;
                _ = stdout.write(line) catch 0;
            }
        },
        .tsv => {
            // Columns: fused  dense_rank  dense_score  sparse_rank  sparse_score  doc_id  chunk_idx  id  text
            for (hits) |h| {
                const dr = if (h.dense_rank) |r| @as(i32, @intCast(r)) else -1;
                const sr = if (h.sparse_rank) |r| @as(i32, @intCast(r)) else -1;
                const ds = h.dense_score orelse 0;
                const ss = h.sparse_score orelse 0;
                const single = collapseWhitespace(h.text, obuf);
                const line = std.fmt.bufPrint(
                    obuf[single.len..],
                    "{d:.6}\t{d}\t{d:.6}\t{d}\t{d:.6}\t{s}\t{d}\t{s}\t{s}\n",
                    .{ h.fused_score, dr, ds, sr, ss, h.doc_id, h.chunk_idx, h.id, single },
                ) catch continue;
                _ = stdout.write(line) catch 0;
            }
        },
        .json => {
            for (hits) |h| {
                var line_buf: [8192]u8 = undefined;
                var fbs = std.io.fixedBufferStream(&line_buf);
                const w = fbs.writer();
                w.writeByte('{') catch continue;
                w.print("\"fused_score\":{d:.6},", .{h.fused_score}) catch continue;
                if (h.dense_rank) |r| w.print("\"dense_rank\":{d},\"dense_score\":{d:.6},", .{ r, h.dense_score.? }) catch continue else w.writeAll("\"dense_rank\":null,\"dense_score\":null,") catch continue;
                if (h.sparse_rank) |r| w.print("\"sparse_rank\":{d},\"sparse_score\":{d:.6},", .{ r, h.sparse_score.? }) catch continue else w.writeAll("\"sparse_rank\":null,\"sparse_score\":null,") catch continue;
                w.writeAll("\"doc_id\":\"") catch continue;
                writeJsonEscaped(w, h.doc_id) catch continue;
                w.print("\",\"chunk_idx\":{d},\"id\":\"", .{h.chunk_idx}) catch continue;
                writeJsonEscaped(w, h.id) catch continue;
                w.writeAll("\",\"text\":\"") catch continue;
                writeJsonEscaped(w, h.text) catch continue;
                w.writeAll("\"}\n") catch continue;
                _ = stdout.write(fbs.getWritten()) catch 0;
            }
        },
    }
}

/// Collapse whitespace (newlines/tabs/carriage returns) to single space so
/// TSV rows stay on one line. Writes into `buf` and returns the filled
/// slice.
fn collapseWhitespace(text: []const u8, buf: []u8) []const u8 {
    const n = @min(text.len, buf.len);
    for (text[0..n], 0..) |c_byte, i| {
        buf[i] = if (c_byte == '\n' or c_byte == '\r' or c_byte == '\t') ' ' else c_byte;
    }
    return buf[0..n];
}

/// Minimal JSON string escaper. Covers the control characters JSON
/// requires plus backslash/double-quote.
fn writeJsonEscaped(w: anytype, s: []const u8) !void {
    for (s) |b| switch (b) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
            var tmp: [8]u8 = undefined;
            const ed = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{b}) catch unreachable;
            try w.writeAll(ed);
        },
        else => try w.writeByte(b),
    };
}

/// Copy `text` (up to pbuf.len bytes) into pbuf, collapsing newlines/tabs to
/// spaces and appending "..." if truncated. Returns a slice of pbuf.
fn trimPreview(pbuf: []u8, text: []const u8) []const u8 {
    const raw_n = @min(text.len, pbuf.len - 3);
    for (text[0..raw_n], 0..) |c_byte, i| {
        pbuf[i] = if (c_byte == '\n' or c_byte == '\r' or c_byte == '\t') ' ' else c_byte;
    }
    if (text.len > raw_n) {
        pbuf[raw_n] = '.';
        pbuf[raw_n + 1] = '.';
        pbuf[raw_n + 2] = '.';
        return pbuf[0 .. raw_n + 3];
    }
    return pbuf[0..raw_n];
}

// ============================================================================
// stats / delete
// ============================================================================

fn runStats(alloc: std.mem.Allocator, args: Args) !void {
    const dir_path = try std.fs.path.join(alloc, &.{ args.root, args.collection });
    defer alloc.free(dir_path);

    // We must know n_dim; read config.json manually so we don't need the model.
    var dir = try std.fs.cwd().openDir(dir_path, .{});
    defer dir.close();
    var f = try dir.openFile("config.json", .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);

    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    _ = stdout.write("[rag.stats] config: ") catch 0;
    _ = stdout.write(buf[0..n]) catch 0;
    _ = stdout.write("\n") catch 0;
}

fn runDelete(alloc: std.mem.Allocator, args: Args) !void {
    if (args.doc_id.len == 0) return error.MissingRequiredArg;

    const dir_path = try std.fs.path.join(alloc, &.{ args.root, args.collection });
    defer alloc.free(dir_path);

    // Read config to discover n_dim and model_id (needed to open the store).
    const cfg = try readCollectionConfig(alloc, dir_path);
    defer {
        alloc.free(cfg.model_id);
    }

    var store = try retrieval.VectorStore.open(alloc, dir_path, .{
        .n_dim = cfg.n_dim,
        .model_id = cfg.model_id,
        .create = false,
    });
    defer store.close();

    // Collect all ids whose doc_id matches.
    var ids_to_del = std.ArrayList([]const u8){};
    defer ids_to_del.deinit(alloc);
    for (store.records.items) |*rec| {
        if (rec.deleted) continue;
        if (std.mem.eql(u8, rec.doc_id, args.doc_id)) {
            try ids_to_del.append(alloc, rec.id);
        }
    }

    const n = try store.deleteIds(ids_to_del.items);
    std.debug.print("[rag.delete] deleted {d} records for doc_id={s}\n", .{ n, args.doc_id });
}

// ============================================================================
// Helpers
// ============================================================================

const SmallCfg = struct { n_dim: u32, model_id: []const u8 };

fn readCollectionConfig(alloc: std.mem.Allocator, dir_path: []const u8) !SmallCfg {
    var dir = try std.fs.cwd().openDir(dir_path, .{});
    defer dir.close();
    var f = try dir.openFile("config.json", .{});
    defer f.close();
    const data = try f.readToEndAlloc(alloc, 4096);
    defer alloc.free(data);

    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, data, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const n_dim_v = obj.get("n_dim") orelse return error.CorruptConfig;
    const model_id_v = obj.get("model_id") orelse return error.CorruptConfig;
    return .{
        .n_dim = @intCast(n_dim_v.integer),
        .model_id = try alloc.dupe(u8, model_id_v.string),
    };
}

fn readFileAll(alloc: std.mem.Allocator, path: []const u8) ![]u8 {
    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    return try f.readToEndAlloc(alloc, 1 << 28); // 256 MB cap
}

fn silentLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}

fn resolveLoadPolicy(
    scope: []const u8,
    model_path: [:0]const u8,
    n_ctx: u32,
    auto_fit: bool,
    gpu_layers_override: ?i32,
    flash_attn: engine_mod.FlashAttentionMode,
) gpu_layer_policy.GpuLayerSelection {
    const selection = gpu_layer_policy.resolveFromLegacyFlags(
        model_path,
        n_ctx,
        auto_fit,
        gpu_layers_override,
    );
    gpu_layer_policy.printResolution(scope, flash_attn.label(), selection);
    return selection;
}

fn embedQueryWithScheduler(
    alloc: std.mem.Allocator,
    scheduler: *retrieval.Scheduler,
    query: []const u8,
    out_vec: []f32,
) !void {
    const prepared = try retrieval.dense_text.prepare(alloc, query);
    defer prepared.deinit(alloc);

    var requests = [_]retrieval.EmbedRequest{retrieval.EmbedRequest.of(prepared.text)};
    var results = [_]retrieval.EmbedResult{.{ .vec = out_vec }};
    try scheduler.embed(alloc, &requests, &results);
}

fn embedBatchWithScheduler(
    alloc: std.mem.Allocator,
    scheduler: *retrieval.Scheduler,
    texts: []const []const u8,
    out_vecs: []const []f32,
) !void {
    if (texts.len != out_vecs.len) return error.LengthMismatch;
    if (texts.len == 0) return;

    const prepared = try alloc.alloc(retrieval.DenseTextPrepared, texts.len);
    for (prepared) |*item| item.* = .{ .text = "" };
    defer {
        retrieval.dense_text.deinitBatch(alloc, prepared);
        alloc.free(prepared);
    }
    try retrieval.dense_text.prepareBatch(alloc, texts, prepared);

    const requests = try alloc.alloc(retrieval.EmbedRequest, texts.len);
    defer alloc.free(requests);
    const results = try alloc.alloc(retrieval.EmbedResult, texts.len);
    defer alloc.free(results);
    for (prepared, 0..) |item, i| {
        requests[i] = retrieval.EmbedRequest.of(item.text);
        results[i] = .{ .vec = out_vecs[i] };
    }
    try scheduler.embed(alloc, requests, results);
}

fn openEmbedCache(
    alloc: std.mem.Allocator,
    rag_root: []const u8,
    model_id: []const u8,
    n_embd: u32,
) !?*retrieval.EmbedCache {
    const cache_filename = try std.fmt.allocPrint(alloc, "embed_{s}.bin", .{model_id});
    defer alloc.free(cache_filename);
    const cache_path = try std.fs.path.join(alloc, &.{ rag_root, "cache", cache_filename });
    defer alloc.free(cache_path);
    return retrieval.embed_cache.EmbedCache.open(alloc, cache_path, n_embd, model_id) catch |e| switch (e) {
        error.ModelMismatch, error.NDimMismatch, error.WrongMagic, error.WrongVersion => blk: {
            std.fs.cwd().deleteFile(cache_path) catch {};
            break :blk try retrieval.embed_cache.EmbedCache.open(alloc, cache_path, n_embd, model_id);
        },
        else => null,
    };
}
