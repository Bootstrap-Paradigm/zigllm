// embed_throughput_bench.zig — batch-sweep throughput bench for embedding lanes.
//
// Truthful question:
//   does larger batch size really improve embeddings throughput, and if so
//   does the native algebra leaf buy more than the borrowed engine leaf?
//
// Usage:
//   zig build embed-throughput-bench -- --model EMBED.gguf \
//     [--n-texts 128] [--tokens-per-text 128] \
//     [--batches 1,4,16,32,64] [--n-ctx 16384]
//
// Under -Dbackend=algebra the tool runs two lanes when possible:
//   - borrowed `Engine.embedBatch`
//   - `EmbeddingRuntime.native`

const std = @import("std");
const build_config = @import("config");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const gpu_layer_policy = @import("gpu_layer_policy");
const algebra_backend = if (build_config.backend == .algebra) @import("backend_algebra") else void;
const NativeRuntime = if (build_config.backend == .algebra) algebra_backend.EmbeddingRuntime else struct {};

const LaneKind = enum {
    engine,
    native,
};

const BatchPoint = struct {
    batch: u32,
    total_ms: f64,
    ms_per_text: f64,
    tok_per_sec: f64,
    tokens_per_batch: usize,
    skipped_reason: ?[]const u8 = null,
};

const LaneReport = struct {
    label: []const u8,
    points: []BatchPoint,
};

fn silentLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}

fn printHelp() void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    _ = stdout.write(
        "embed-throughput-bench - batch-sweep embedding throughput witness\n" ++
            "\n" ++
            "Usage:\n" ++
            "  embed-throughput-bench --model EMBED.gguf [--n-texts N] [--tokens-per-text T]\n" ++
            "                         [--batches 1,4,16,32,64] [--n-ctx N]\n" ++
            "                         [--auto-fit] [--flash-attn auto|on|off]\n" ++
            "                         [--min-runtime-ms N]\n" ++
            "\n" ++
            "Truth:\n" ++
            "  - always measures warm single-process embedding throughput\n" ++
            "  - under -Dbackend=algebra, also measures native algebra lane when available\n" ++
            "  - does not measure scheduler/cache/HTTP/retrieval/process-cold/disk-cold\n" ++
            "\n" ++
            "Example:\n" ++
            "  zig build embed-throughput-bench -- --model /path/to/Octen-Embedding-0.6B-f16.gguf \\\n" ++
            "    --n-texts 64 --tokens-per-text 192 --batches 1,4,8,16 --n-ctx 8192 --auto-fit\n",
    ) catch {};
}

fn parseBatches(alloc: std.mem.Allocator, s: []const u8) ![]u32 {
    var out = std.ArrayList(u32){};
    defer out.deinit(alloc);
    var it = std.mem.splitScalar(u8, s, ',');
    while (it.next()) |tok| {
        const v = std.fmt.parseInt(u32, std.mem.trim(u8, tok, " "), 10) catch continue;
        if (v != 0) try out.append(alloc, v);
    }
    return out.toOwnedSlice(alloc);
}

fn genText(alloc: std.mem.Allocator, target_tokens: u32, seed: u32) ![]const u8 {
    const words = [_][]const u8{
        "machine",        "learning",  "transformer", "attention",  "memory",     "bandwidth",
        "quantized",      "weights",   "model",       "inference",  "embedding",  "vector",
        "batched",        "decode",    "causal",      "non-causal", "tiling",     "softmax",
        "kernel",         "metal",     "compute",     "graph",      "token",      "context",
        "pool",           "mean",      "sequential",  "parallel",   "throughput", "latency",
        "apple",          "silicon",   "cache",       "framework",  "device",     "matrix",
        "multiplication", "fused",     "layer",       "residual",   "stream",     "gated",
        "delta",          "retrieval", "corpus",      "document",   "chunk",      "semantic",
        "similarity",     "cosine",    "product",     "norm",       "score",      "hybrid",
        "sparse",         "dense",     "rerank",      "fusion",     "reciprocal", "rank",
        "elastic",        "default",   "sentence",
    };

    var buf = std.ArrayList(u8){};
    defer buf.deinit(alloc);
    var i: u32 = 0;
    while (buf.items.len < target_tokens * 5) : (i += 1) {
        const idx = (seed * 131 + i * 17) % words.len;
        try buf.appendSlice(alloc, words[idx]);
        try buf.append(alloc, ' ');
    }
    return buf.toOwnedSlice(alloc);
}

fn nsNow() i128 {
    return std.time.nanoTimestamp();
}

fn msSince(t0: i128) f64 {
    return @as(f64, @floatFromInt(nsNow() - t0)) / 1_000_000.0;
}

fn allocVecSlices(alloc: std.mem.Allocator, max_batch: usize, n_embd: usize) !struct {
    storage: []f32,
    slices: [][]f32,
} {
    const storage = try alloc.alloc(f32, max_batch * n_embd);
    errdefer alloc.free(storage);
    const slices = try alloc.alloc([]f32, max_batch);
    errdefer alloc.free(slices);
    for (0..max_batch) |i| {
        const start = i * n_embd;
        slices[i] = storage[start .. start + n_embd];
    }
    return .{
        .storage = storage,
        .slices = slices,
    };
}

fn exactTokenCounts(
    eng: *Engine,
    texts: []const []const u8,
    tok_scratch: []c.llama_token,
    counts: []usize,
) !void {
    for (texts, 0..) |text, i| {
        const toks = try eng.tokenizeInto(text, tok_scratch, true);
        counts[i] = toks.len;
    }
}

fn runLaneBatch(
    lane: LaneKind,
    eng: *Engine,
    native_runtime: ?*NativeRuntime,
    texts: []const []const u8,
    tok_scratch: []c.llama_token,
    out_vecs: [][]f32,
    token_counts: []usize,
) !void {
    switch (lane) {
        .engine => try eng.embedBatch(texts, tok_scratch, out_vecs, token_counts),
        .native => {
            if (build_config.backend == .algebra) {
                try native_runtime.?.embedBatch(texts, out_vecs, token_counts);
            } else {
                return error.NativeLaneUnavailable;
            }
        },
    }
}

fn benchLane(
    alloc: std.mem.Allocator,
    label: []const u8,
    lane: LaneKind,
    eng: *Engine,
    native_runtime: ?*NativeRuntime,
    texts: []const []const u8,
    exact_counts: []const usize,
    batches: []const u32,
    tok_scratch: []c.llama_token,
    out_vecs: [][]f32,
    token_counts: []usize,
    min_runtime_ms: f64,
    n_ctx: u32,
) !LaneReport {
    const points = try alloc.alloc(BatchPoint, batches.len);

    for (batches, 0..) |b, idx| {
        if (b > texts.len) {
            points[idx] = .{
                .batch = b,
                .total_ms = 0,
                .ms_per_text = 0,
                .tok_per_sec = 0,
                .tokens_per_batch = 0,
                .skipped_reason = "batch_exceeds_corpus",
            };
            continue;
        }

        const take: usize = @intCast(b);
        const batch_texts = texts[0..take];
        const batch_vecs = out_vecs[0..take];
        var tokens_per_batch: usize = 0;
        for (exact_counts[0..take]) |count| tokens_per_batch += count;
        if (tokens_per_batch > n_ctx) {
            points[idx] = .{
                .batch = b,
                .total_ms = 0,
                .ms_per_text = 0,
                .tok_per_sec = 0,
                .tokens_per_batch = tokens_per_batch,
                .skipped_reason = "token_cap_exceeded",
            };
            continue;
        }

        try runLaneBatch(lane, eng, native_runtime, batch_texts, tok_scratch, batch_vecs, token_counts[0..take]);

        var loops: u32 = 0;
        var total_texts: u32 = 0;
        var total_tokens: usize = 0;
        const t0 = nsNow();
        while (true) {
            try runLaneBatch(lane, eng, native_runtime, batch_texts, tok_scratch, batch_vecs, token_counts[0..take]);
            loops += 1;
            total_texts += b;
            total_tokens += tokens_per_batch;

            const elapsed_ms = msSince(t0);
            if (loops >= 3 and elapsed_ms >= min_runtime_ms) break;
            if (elapsed_ms >= min_runtime_ms * 10.0) break;
        }

        const total_ms = msSince(t0);
        const ms_per_text = total_ms / @as(f64, @floatFromInt(total_texts));
        points[idx] = .{
            .batch = b,
            .total_ms = total_ms,
            .ms_per_text = ms_per_text,
            .tok_per_sec = @as(f64, @floatFromInt(total_tokens)) / (total_ms / 1000.0),
            .tokens_per_batch = tokens_per_batch,
        };
    }

    return .{
        .label = label,
        .points = points,
    };
}

fn printLane(stdout: std.fs.File, report: LaneReport) !void {
    var buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&buf, "\n[lane.{s}]\n", .{report.label});
    _ = try stdout.write(hdr);
    _ = try stdout.write("    B     tok/batch    total(ms)      ms/text         tok/s    speedup\n");
    _ = try stdout.write("-----  ------------  -----------  -----------  ------------  ---------\n");

    var baseline_ms_per_text: ?f64 = null;
    for (report.points) |point| {
        if (point.skipped_reason) |reason| {
            const skip = try std.fmt.bufPrint(
                &buf,
                "{d:>5}  {d:>12}  {s:>11}  {s:>11}  {s:>12}  {s}\n",
                .{ point.batch, point.tokens_per_batch, "-", "-", "-", reason },
            );
            _ = try stdout.write(skip);
            continue;
        }

        if (baseline_ms_per_text == null) baseline_ms_per_text = point.ms_per_text;
        const speedup = baseline_ms_per_text.? / point.ms_per_text;
        const row = try std.fmt.bufPrint(
            &buf,
            "{d:>5}  {d:>12}  {d:>11.1}  {d:>11.3}  {d:>12.0}  {d:>7.2}x\n",
            .{ point.batch, point.tokens_per_batch, point.total_ms, point.ms_per_text, point.tok_per_sec, speedup },
        );
        _ = try stdout.write(row);
    }
}

fn printLaneComparison(stdout: std.fs.File, engine_report: LaneReport, native_report: LaneReport) !void {
    var buf: [512]u8 = undefined;
    _ = stdout.write("\n[compare.native_over_engine]\n") catch {};
    for (engine_report.points, native_report.points) |eng_point, native_point| {
        if (eng_point.skipped_reason != null or native_point.skipped_reason != null) continue;
        const line = std.fmt.bufPrint(
            &buf,
            "B={d} engine_ms_per_text={d:.3} native_ms_per_text={d:.3} native_over_engine={d:.2}x\n",
            .{
                eng_point.batch,
                eng_point.ms_per_text,
                native_point.ms_per_text,
                if (native_point.ms_per_text > 0) eng_point.ms_per_text / native_point.ms_per_text else 0.0,
            },
        ) catch continue;
        _ = stdout.write(line) catch {};
    }
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var args = std.process.args();
    _ = args.next();

    var model_path: ?[]const u8 = null;
    var n_texts: u32 = 128;
    var tokens_per_text: u32 = 128;
    var batches_str: []const u8 = "1,4,16,32,64";
    var n_ctx: u32 = 16384;
    var auto_fit = false;
    var flash_attn: engine_mod.FlashAttentionMode = .auto;
    var min_runtime_ms: f64 = 500.0;

    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            printHelp();
            return;
        }
        if (std.mem.eql(u8, a, "--model")) model_path = args.next();
        if (std.mem.eql(u8, a, "--n-texts")) n_texts = std.fmt.parseInt(u32, args.next() orelse "128", 10) catch 128;
        if (std.mem.eql(u8, a, "--tokens-per-text")) tokens_per_text = std.fmt.parseInt(u32, args.next() orelse "128", 10) catch 128;
        if (std.mem.eql(u8, a, "--batches")) batches_str = args.next() orelse "1,4,16,32,64";
        if (std.mem.eql(u8, a, "--n-ctx")) n_ctx = std.fmt.parseInt(u32, args.next() orelse "16384", 10) catch 16384;
        if (std.mem.eql(u8, a, "--auto-fit")) auto_fit = true;
        if (std.mem.eql(u8, a, "--min-runtime-ms")) {
            min_runtime_ms = std.fmt.parseFloat(f64, args.next() orelse "500") catch 500.0;
        }
        if (std.mem.eql(u8, a, "--flash-attn")) {
            const mode = args.next() orelse {
                std.debug.print("ERROR: --flash-attn requires auto|on|off\n", .{});
                return;
            };
            flash_attn = engine_mod.FlashAttentionMode.parse(mode) orelse {
                std.debug.print("ERROR: --flash-attn must be auto|on|off\n", .{});
                return;
            };
        }
    }

    const mp = model_path orelse {
        printHelp();
        return;
    };

    const mp_z = try alloc.dupeZ(u8, mp);
    defer alloc.free(mp_z);

    const batches = try parseBatches(alloc, batches_str);
    defer alloc.free(batches);
    if (batches.len == 0) return error.InvalidArgument;

    var max_batch: u32 = 1;
    for (batches) |b| {
        if (b > max_batch) max_batch = b;
    }
    const corpus_len: usize = @intCast(@max(n_texts, max_batch));

    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    const gpu_layers = if (auto_fit)
        gpu_layer_policy.autoFit(mp_z, n_ctx)
    else
        gpu_layer_policy.defaultSelection(n_ctx);

    const cfg: engine_mod.EngineConfig = .{
        .model_path = mp_z,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = max_batch,
        .flash_attn = flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    };

    const t_engine_load = nsNow();
    var eng = try Engine.init(alloc, cfg);
    defer eng.deinit();
    const engine_load_ms = msSince(t_engine_load);

    const n_embd = eng.nEmbd();
    const texts = try alloc.alloc([]const u8, corpus_len);
    defer {
        for (texts) |text| alloc.free(text);
        alloc.free(texts);
    }
    for (texts, 0..) |*text, i| text.* = try genText(alloc, tokens_per_text, @intCast(i));

    const tok_scratch = try alloc.alloc(c.llama_token, cfg.n_ctx);
    defer alloc.free(tok_scratch);
    const exact_counts_buf = try alloc.alloc(usize, corpus_len);
    defer alloc.free(exact_counts_buf);
    try exactTokenCounts(&eng, texts, tok_scratch, exact_counts_buf);

    const vecs = try allocVecSlices(alloc, max_batch, n_embd);
    defer alloc.free(vecs.slices);
    defer alloc.free(vecs.storage);
    const token_counts = try alloc.alloc(usize, max_batch);
    defer alloc.free(token_counts);

    var native_runtime: ?NativeRuntime = null;
    var native_load_ms: ?f64 = null;
    if (build_config.backend == .algebra) {
        const t_native_load = nsNow();
        native_runtime = algebra_backend.EmbeddingRuntime.initNativeDenseFromConfig(alloc, cfg, max_batch) catch |err| blk: {
            std.debug.print("[embed-throughput] native lane unavailable: {s}\n", .{@errorName(err)});
            break :blk null;
        };
        if (native_runtime != null) native_load_ms = msSince(t_native_load);
    }
    defer if (native_runtime) |*runtime| {
        if (build_config.backend == .algebra) runtime.deinit();
    };

    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [1024]u8 = undefined;
    var native_suffix_buf: [64]u8 = undefined;
    const native_suffix = if (native_load_ms) |value|
        try std.fmt.bufPrint(&native_suffix_buf, " native_load_ms={d:.0}", .{value})
    else
        "";
    const header = try std.fmt.bufPrint(
        &buf,
        "[embed-throughput] backend={s} model={s} n_embd={d} corpus={d} target_tokens/text={d} n_ctx={d} engine_load_ms={d:.0}{s}\n",
        .{
            @tagName(build_config.backend),
            std.fs.path.basename(mp),
            n_embd,
            corpus_len,
            tokens_per_text,
            cfg.n_ctx,
            engine_load_ms,
            native_suffix,
        },
    );
    _ = try stdout.write(header);

    const engine_report = try benchLane(
        alloc,
        "engine",
        .engine,
        &eng,
        null,
        texts,
        exact_counts_buf,
        batches,
        tok_scratch,
        vecs.slices,
        token_counts,
        min_runtime_ms,
        cfg.n_ctx,
    );
    defer alloc.free(engine_report.points);
    try printLane(stdout, engine_report);

    if (native_runtime) |*runtime| {
        const native_report = try benchLane(
            alloc,
            "native",
            .native,
            &eng,
            runtime,
            texts,
            exact_counts_buf,
            batches,
            tok_scratch,
            vecs.slices,
            token_counts,
            min_runtime_ms,
            cfg.n_ctx,
        );
        defer alloc.free(native_report.points);
        try printLane(stdout, native_report);
        try printLaneComparison(stdout, engine_report, native_report);
    }
}
