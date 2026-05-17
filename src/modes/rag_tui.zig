// rag_tui.zig — ripgrep-speed interactive RAG search.
//
// Raw-mode TTY. Each keystroke fires a BM25 search (microseconds) and
// repaints immediately so the user always sees *something* matching the
// current prefix. After 150 ms of idle (no new keystroke) we fire the
// dense embed + hybrid RRF to refine quality. Latency breakdown sits in
// the status line.
//
// Startup cost is the embedding model load (~1-2 s). After that, every
// query round-trip stays sub-30 ms: BM25 <1 ms, dense ~20 ms, fuse <1 ms.
//
// Keys:
//   printable ASCII (0x20..0x7E)  — append to query
//   backspace (0x7F or ^H 0x08)   — pop last byte
//   Enter (0x0A)                  — force dense refinement now
//   ^U (0x15)                     — clear query
//   ESC (0x1B) or ^C (0x03)       — quit

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const embed_provider_factory = @import("embed_provider_factory.zig");
const Engine = engine_mod.Engine;
const retrieval = @import("retrieval");

pub const TuiConfig = struct {
    collection: []const u8,
    model_path: [:0]const u8,
    rag_root: []const u8 = "./zigllm_rag",
    k: u32 = 8,
    debounce_ms: u32 = 150,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
};

pub fn run(alloc: std.mem.Allocator, cfg: TuiConfig) !void {
    // ---- Open store (doesn't need the model) ----
    const dir_path = try std.fs.path.join(alloc, &.{ cfg.rag_root, cfg.collection });
    defer alloc.free(dir_path);

    // Read config.json for n_dim + model_id — match or error out.
    const cfg_meta = try readCfgMeta(alloc, dir_path);
    defer alloc.free(cfg_meta.model_id);

    const model_basename = std.fs.path.basename(std.mem.sliceTo(cfg.model_path, 0));
    if (!std.mem.eql(u8, model_basename, cfg_meta.model_id)) {
        std.debug.print("ERROR: collection was built with model {s} but you passed {s}\n", .{ cfg_meta.model_id, model_basename });
        return;
    }

    // ---- Load embedding engine ----
    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    const needed_ctx: u32 = 4096;
    const gpu_layers = resolveLoadPolicy("rag.tui", cfg.model_path, needed_ctx, cfg.auto_fit, cfg.gpu_layers_override, cfg.flash_attn);

    const t_load = std.time.nanoTimestamp();
    var eng = try Engine.init(alloc, .{
        .model_path = cfg.model_path,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = 2,
        .flash_attn = cfg.flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    });
    defer eng.deinit();
    const load_ms = msSince(t_load);

    const n_dim = eng.nEmbd();
    if (n_dim != cfg_meta.n_dim) {
        std.debug.print("ERROR: model n_embd={d} != collection n_dim={d}\n", .{ n_dim, cfg_meta.n_dim });
        return;
    }

    var provider_impl = try embed_provider_factory.init(alloc, model_basename, &eng, 1);
    defer provider_impl.deinit();
    const cache = try openEmbedCache(alloc, cfg.rag_root, model_basename, n_dim);
    defer if (cache) |cc| cc.close();
    var scheduler = retrieval.Scheduler.init(.{
        .provider = provider_impl.provider(),
        .cache = cache,
    });

    var store = try retrieval.VectorStore.open(alloc, dir_path, .{
        .n_dim = n_dim,
        .model_id = model_basename,
        .create = false,
    });
    defer store.close();

    // Prime BM25 so the first keystroke is instant.
    const t_bm25_build = std.time.nanoTimestamp();
    try store.ensureBm25();
    const bm25_build_ms = msSince(t_bm25_build);

    // Scratches reused per query.
    const emb_scratch = try alloc.alloc(f32, n_dim);
    defer alloc.free(emb_scratch);

    // ---- Enter raw mode ----
    const stdin_fd = std.posix.STDIN_FILENO;
    const stdout_fd = std.posix.STDOUT_FILENO;
    if (!std.posix.isatty(stdin_fd)) {
        std.debug.print("ERROR: rag tui requires a TTY. Pipe not supported.\n", .{});
        return;
    }
    const original_termios = try std.posix.tcgetattr(stdin_fd);
    defer _ = std.posix.tcsetattr(stdin_fd, .FLUSH, original_termios) catch {};
    var raw = original_termios;
    // Disable canonical mode, echo, and signal generation (we handle ^C).
    raw.lflag.ECHO = false;
    raw.lflag.ICANON = false;
    raw.lflag.ISIG = false;
    raw.lflag.IEXTEN = false;
    raw.iflag.IXON = false;
    raw.iflag.ICRNL = false;
    raw.iflag.BRKINT = false;
    raw.iflag.INPCK = false;
    raw.iflag.ISTRIP = false;
    raw.oflag.OPOST = false;
    raw.cflag.CSIZE = .CS8;
    // Blocking read of at least 1 byte, no timeout (we use poll() for
    // timeouts).
    raw.cc[@intFromEnum(std.posix.V.MIN)] = 1;
    raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
    try std.posix.tcsetattr(stdin_fd, .FLUSH, raw);

    // Ensure cursor reshows on exit.
    var stdout = std.fs.File{ .handle = stdout_fd };
    _ = stdout.write("\x1b[?25l") catch 0; // hide cursor
    defer _ = stdout.write("\x1b[?25h\x1b[0m\n") catch 0;

    // ---- State ----
    var query = std.ArrayList(u8){};
    defer query.deinit(alloc);

    var state: RenderState = .{
        .alloc = alloc,
        .stdout = &stdout,
        .k = cfg.k,
        .collection = cfg.collection,
        .model_basename = model_basename,
        .n_records = store.countActive(),
        .n_total = store.countTotal(),
        .model_load_ms = load_ms,
        .bm25_build_ms = bm25_build_ms,
        .bm25_ms = 0,
        .dense_ms = 0,
        .fuse_ms = 0,
        .hits = null,
        .last_hybrid_query = "",
    };
    defer state.clearHits();

    // Initial paint.
    try state.paint(query.items, "ready. type to search.");

    var last_query_change_ns: i128 = 0;
    var hybrid_pending = false;

    // ---- Event loop ----
    while (true) {
        const now = std.time.nanoTimestamp();
        // Compute poll timeout: if we have a pending hybrid refinement,
        // wait just until debounce elapses; otherwise wait a long time.
        var timeout_ms: i32 = -1;
        if (hybrid_pending) {
            const elapsed_ms = @as(i128, @divFloor(now - last_query_change_ns, 1_000_000));
            const remaining = @as(i32, @intCast(cfg.debounce_ms)) - @as(i32, @intCast(elapsed_ms));
            timeout_ms = if (remaining > 0) remaining else 0;
        }

        var pfd = [_]std.posix.pollfd{.{ .fd = stdin_fd, .events = std.posix.POLL.IN, .revents = 0 }};
        const ready = std.posix.poll(&pfd, timeout_ms) catch 0;

        if (ready == 0 and hybrid_pending) {
            // Debounce elapsed: run hybrid refinement.
            const t_embed = std.time.nanoTimestamp();
            embedQueryWithScheduler(alloc, &scheduler, query.items, emb_scratch) catch |e| {
                try state.paint(query.items, try std.fmt.allocPrint(alloc, "embed error: {s}", .{@errorName(e)}));
                hybrid_pending = false;
                continue;
            };
            state.dense_ms = msSince(t_embed);

            const t_hybrid = std.time.nanoTimestamp();
            state.clearHits();
            state.hits = store.queryHybrid(emb_scratch, query.items, cfg.k, alloc) catch null;
            state.hits_kind = .hybrid;
            state.fuse_ms = msSince(t_hybrid);
            state.last_hybrid_query = query.items;
            try state.paint(query.items, "hybrid (dense+bm25, rrf)");
            hybrid_pending = false;
            continue;
        }

        if (ready > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0) {
            var buf: [16]u8 = undefined;
            const n = std.posix.read(stdin_fd, &buf) catch 0;
            if (n == 0) continue;

            var i: usize = 0;
            var changed = false;
            while (i < n) : (i += 1) {
                const ch = buf[i];
                switch (ch) {
                    0x03, 0x1B => return, // ^C or ESC
                    0x0A, 0x0D => {
                        // Enter: force hybrid right now.
                        last_query_change_ns = 0;
                        hybrid_pending = true;
                        continue;
                    },
                    0x15 => {
                        // ^U: clear query
                        query.clearRetainingCapacity();
                        changed = true;
                    },
                    0x08, 0x7F => {
                        // backspace: pop last UTF-8 codepoint if possible;
                        // otherwise just pop the last byte.
                        if (query.items.len > 0) {
                            var cut: usize = query.items.len - 1;
                            while (cut > 0 and (query.items[cut] & 0xC0) == 0x80) cut -= 1;
                            query.shrinkRetainingCapacity(cut);
                            changed = true;
                        }
                    },
                    else => {
                        if (ch >= 0x20) {
                            try query.append(alloc, ch);
                            changed = true;
                        }
                    },
                }
            }

            if (changed) {
                // Run BM25 immediately for instant feedback.
                const t_bm25 = std.time.nanoTimestamp();
                state.clearHits();
                if (query.items.len > 0) {
                    // Build an active-bitmap view over records.
                    const active = try alloc.alloc(bool, store.records.items.len);
                    defer alloc.free(active);
                    for (store.records.items, 0..) |*r, ri| active[ri] = !r.deleted;
                    const scored = try store.bm25.search(query.items, cfg.k, active, alloc);
                    defer alloc.free(scored);
                    const hits = try alloc.alloc(retrieval.Hit, scored.len);
                    for (scored, 0..) |s, si| {
                        const rec = &store.records.items[s.doc_idx];
                        hits[si] = .{
                            .record_index = s.doc_idx,
                            .score = s.score,
                            .id = rec.id,
                            .doc_id = rec.doc_id,
                            .chunk_idx = rec.chunk_idx,
                            .text = rec.text,
                        };
                    }
                    state.hits = hits;
                    state.hits_kind = .sparse;
                }
                state.bm25_ms = msSince(t_bm25);
                state.dense_ms = 0;
                state.fuse_ms = 0;

                last_query_change_ns = std.time.nanoTimestamp();
                hybrid_pending = query.items.len >= 2; // skip dense for tiny queries
                try state.paint(query.items, if (query.items.len == 0) "type to search" else "bm25 (live)");
            }
        }
    }
}

// ============================================================================
// Rendering
// ============================================================================

const HitsKind = enum { none, sparse, hybrid };

const RenderState = struct {
    alloc: std.mem.Allocator,
    stdout: *std.fs.File,
    k: u32,
    collection: []const u8,
    model_basename: []const u8,
    n_records: usize,
    n_total: usize,
    model_load_ms: u64,
    bm25_build_ms: u64,
    bm25_ms: u64,
    dense_ms: u64,
    fuse_ms: u64,
    hits: ?[]retrieval.Hit,
    hits_kind: HitsKind = .none,
    last_hybrid_query: []const u8,

    fn clearHits(self: *RenderState) void {
        if (self.hits) |h| self.alloc.free(h);
        self.hits = null;
        self.hits_kind = .none;
    }

    fn paint(self: *RenderState, query: []const u8, status: []const u8) !void {
        var buf = std.ArrayList(u8){};
        defer buf.deinit(self.alloc);
        const w = buf.writer(self.alloc);

        // Clear + home.
        try w.writeAll("\x1b[2J\x1b[H");

        // Header (bold).
        try w.print("\x1b[1;36mzigllm rag tui\x1b[0m  ", .{});
        try w.print("collection=\x1b[1m{s}\x1b[0m  model={s}  active={d}/{d}  ", .{ self.collection, self.model_basename, self.n_records, self.n_total });
        try w.print("(load {d} ms, bm25 {d} ms)\r\n\r\n", .{ self.model_load_ms, self.bm25_build_ms });

        // Query line.
        try w.print("\x1b[1m▸ {s}\x1b[0m\x1b[7m \x1b[0m\r\n\r\n", .{query});

        // Results.
        if (self.hits) |hits| {
            if (hits.len == 0) {
                try w.writeAll("  (no matches)\r\n");
            } else {
                for (hits, 0..) |h, i| {
                    const preview = try previewLine(self.alloc, h.text, 100);
                    defer self.alloc.free(preview);
                    const color = if (i == 0) "\x1b[1;32m" else "\x1b[0m";
                    try w.print("  {s}{d:2}. {d:7.4}\x1b[0m  \x1b[90mdoc={s}\x1b[0m  {s}\r\n", .{ color, i + 1, h.score, h.doc_id, preview });
                }
            }
        } else {
            try w.writeAll("  (empty)\r\n");
        }

        try w.writeAll("\r\n");

        // Status line.
        try w.print(
            "\x1b[90mstatus: {s}  |  bm25 {d} ms  dense {d} ms  fuse {d} ms  |  kind={s}  |  q_len={d}\x1b[0m\r\n",
            .{ status, self.bm25_ms, self.dense_ms, self.fuse_ms, @tagName(self.hits_kind), query.len },
        );
        try w.writeAll("\x1b[90m(type to search  |  Enter = force hybrid  |  ^U = clear  |  ESC/^C = quit)\x1b[0m\r\n");

        _ = try self.stdout.write(buf.items);
    }
};

fn previewLine(alloc: std.mem.Allocator, text: []const u8, max_bytes: usize) ![]u8 {
    const n = @min(text.len, max_bytes);
    var out = try alloc.alloc(u8, n + (if (text.len > max_bytes) @as(usize, 3) else 0));
    var j: usize = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const c_byte = text[i];
        out[j] = if (c_byte == '\n' or c_byte == '\r' or c_byte == '\t') ' ' else c_byte;
        j += 1;
    }
    if (text.len > max_bytes) {
        out[j] = '.';
        out[j + 1] = '.';
        out[j + 2] = '.';
        j += 3;
    }
    return out[0..j];
}

fn msSince(t0: i128) u64 {
    const dt: i128 = std.time.nanoTimestamp() - t0;
    if (dt < 0) return 0;
    return @intCast(@divFloor(dt, 1_000_000));
}

const SmallCfg = struct { n_dim: u32, model_id: []u8 };

fn readCfgMeta(alloc: std.mem.Allocator, dir_path: []const u8) !SmallCfg {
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
