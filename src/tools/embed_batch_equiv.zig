// embed_batch_equiv.zig — direct equivalence + wall-time check for embedding lanes.
//
// Runs the same fixed texts three ways when available:
//   1. `Engine.embedInto` one text at a time
//   2. `Engine.embedBatch`
//   3. `EmbeddingRuntime.native` batched leaf (under -Dbackend=algebra)
//
// The goal is to answer two questions truthfully:
//   - does batching change the vectors?
//   - does the native algebra leaf stay equivalent to the borrowed engine leaf?
//
// Usage:
//   zig build embed-batch-equiv -- --model <gguf> [--batch N] [--n-ctx CTX]
//   zig build -Dbackend=algebra embed-batch-equiv -- --model <gguf> [--batch N]
//
// Optional reference vectors:
//   --ref-dir .zig-cache/bench/embed-batch-equiv/ref
// looks for `ref_seq_<i>.bin` files inside that directory.

const std = @import("std");
const build_config = @import("config");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const gpu_layer_policy = @import("gpu_layer_policy");
const algebra_backend = if (build_config.backend == .algebra) @import("backend_algebra") else void;
const Texts = [_][]const u8{
    "The Apple M1 Max has 400 GB/s memory bandwidth.",
    "Flash Attention uses tiling and online softmax to save memory.",
    "GGUF stores quantized model weights Q4, Q5, Q8.",
    "Cosine similarity is the dot product of unit vectors.",
    "BM25 scores keyword overlap with length normalization.",
    "Metal is Apple's low-level GPU framework.",
    "Zig is a low-level programming language with comptime.",
    "Batched decode amortizes per-call overhead across sequences.",
    "Reciprocal Rank Fusion with k=60 is the Elastic default.",
    "XLM-RoBERTa is the backbone of BGE-M3.",
    "Paged KV cache enables efficient request packing.",
    "Token embeddings are averaged to form sentence embeddings.",
    "FP16 halves memory at a tiny cosine recall cost.",
    "Hybrid retrieval combines dense and sparse rankings.",
    "Speculative decoding uses a draft model to accelerate generation.",
    "EAGLE targets the hidden-state distribution for draft tokens.",
};

const CompareStats = struct {
    label: []const u8,
    min_cos: f32 = 1.0,
    max_drift: f32 = 0.0,
    max_abs: f32 = 0.0,
    bad_cos: u32 = 0,
    bad_abs: u32 = 0,
    first_bad_index: ?usize = null,

    fn failed(self: CompareStats) bool {
        return self.bad_cos != 0 or self.bad_abs != 0;
    }
};

const cosine_floor: f32 = 0.995;
const abs_diff_tolerance: f32 = 2e-3;

const TimingStats = struct {
    total_ms: f64,
    ms_per_text: f64,
};

fn silentLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}

fn nsNow() i128 {
    return std.time.nanoTimestamp();
}

fn msSince(t0: i128) f64 {
    return @as(f64, @floatFromInt(nsNow() - t0)) / 1_000_000.0;
}

fn allocVecSlices(alloc: std.mem.Allocator, n_texts: usize, n_embd: usize) !struct {
    storage: []f32,
    slices: [][]f32,
} {
    const storage = try alloc.alloc(f32, n_texts * n_embd);
    errdefer alloc.free(storage);
    const slices = try alloc.alloc([]f32, n_texts);
    errdefer alloc.free(slices);
    for (0..n_texts) |i| {
        const start = i * n_embd;
        slices[i] = storage[start .. start + n_embd];
    }
    return .{
        .storage = storage,
        .slices = slices,
    };
}

fn runSequential(
    eng: *Engine,
    texts: []const []const u8,
    tok_scratch: []c.llama_token,
    out_storage: []f32,
    n_embd: usize,
) !TimingStats {
    const t0 = nsNow();
    for (texts, 0..) |text, i| {
        const out = out_storage[i * n_embd .. (i + 1) * n_embd];
        _ = try eng.embedInto(text, 0, tok_scratch, out);
    }
    const total_ms = msSince(t0);
    return .{
        .total_ms = total_ms,
        .ms_per_text = total_ms / @as(f64, @floatFromInt(texts.len)),
    };
}

fn runEngineBatch(
    eng: *Engine,
    texts: []const []const u8,
    tok_scratch: []c.llama_token,
    out_vecs: [][]f32,
) !TimingStats {
    const t0 = nsNow();
    try eng.embedBatch(texts, tok_scratch, out_vecs, null);
    const total_ms = msSince(t0);
    return .{
        .total_ms = total_ms,
        .ms_per_text = total_ms / @as(f64, @floatFromInt(texts.len)),
    };
}

fn runNativeBatch(
    runtime: anytype,
    texts: []const []const u8,
    out_vecs: [][]f32,
) !TimingStats {
    const t0 = nsNow();
    try runtime.embedBatch(texts, out_vecs, null);
    const total_ms = msSince(t0);
    return .{
        .total_ms = total_ms,
        .ms_per_text = total_ms / @as(f64, @floatFromInt(texts.len)),
    };
}

fn compareVecSets(
    label: []const u8,
    reference: []const f32,
    candidate: []const f32,
    n_texts: usize,
    n_embd: usize,
) CompareStats {
    var stats = CompareStats{ .label = label };
    for (0..n_texts) |i| {
        const a = reference[i * n_embd .. (i + 1) * n_embd];
        const b = candidate[i * n_embd .. (i + 1) * n_embd];
        const cos = cosine(a, b);
        const drift = 1.0 - cos;
        var local_max_abs: f32 = 0.0;
        for (a, b) |x, y| {
            local_max_abs = @max(local_max_abs, @abs(x - y));
        }
        stats.min_cos = @min(stats.min_cos, cos);
        stats.max_drift = @max(stats.max_drift, drift);
        stats.max_abs = @max(stats.max_abs, local_max_abs);
        if (cos <= cosine_floor) {
            stats.bad_cos += 1;
            if (stats.first_bad_index == null) stats.first_bad_index = i;
        }
        if (local_max_abs > abs_diff_tolerance) {
            stats.bad_abs += 1;
            if (stats.first_bad_index == null) stats.first_bad_index = i;
        }
    }
    return stats;
}

fn maybeCompareRefDir(
    alloc: std.mem.Allocator,
    ref_dir: ?[]const u8,
    label: []const u8,
    storage: []const f32,
    n_texts: usize,
    n_embd: usize,
) !?CompareStats {
    const dir = ref_dir orelse return null;

    const ref_storage = try alloc.alloc(f32, n_texts * n_embd);
    defer alloc.free(ref_storage);
    var found_any = false;

    for (0..n_texts) |i| {
        var file_name_buf: [64]u8 = undefined;
        const file_name = try std.fmt.bufPrint(&file_name_buf, "ref_seq_{d}.bin", .{i});
        const path = try std.fs.path.join(alloc, &.{ dir, file_name });
        defer alloc.free(path);

        const ref_file = std.fs.cwd().openFile(path, .{}) catch continue;
        defer ref_file.close();
        const ref_bytes = ref_file.readToEndAlloc(alloc, n_embd * @sizeOf(f32) + 16) catch |err| switch (err) {
            error.FileTooBig => continue,
            else => return err,
        };
        defer alloc.free(ref_bytes);
        if (ref_bytes.len < n_embd * @sizeOf(f32)) continue;

        const ref: []const f32 = std.mem.bytesAsSlice(
            f32,
            @as([]align(@alignOf(f32)) const u8, @alignCast(ref_bytes[0 .. n_embd * @sizeOf(f32)])),
        );
        @memcpy(ref_storage[i * n_embd .. (i + 1) * n_embd], ref);
        found_any = true;
    }

    if (!found_any) return null;
    return compareVecSets(label, ref_storage, storage, n_texts, n_embd);
}

fn printCompare(stdout: std.fs.File, stats: CompareStats) !void {
    var buf: [512]u8 = undefined;
    const line = try std.fmt.bufPrint(
        &buf,
        "[equiv.{s}] min_cos={d:.6} max_drift={d:.6} max_abs={d:.6} bad_cos={d} bad_abs={d}\n",
        .{
            stats.label,
            stats.min_cos,
            stats.max_drift,
            stats.max_abs,
            stats.bad_cos,
            stats.bad_abs,
        },
    );
    _ = try stdout.write(line);

    if (stats.first_bad_index) |idx| {
        const diag = try std.fmt.bufPrint(
            &buf,
            "[equiv.{s}.diag] first_bad_index={d} text=\"{s}\"\n",
            .{ stats.label, idx, Texts[idx] },
        );
        _ = try stdout.write(diag);
    }
}

fn cosine(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var dot: f32 = 0;
    var na: f32 = 0;
    var nb: f32 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 0 or nb <= 0) return 0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var args = std.process.args();
    _ = args.next();
    var model_path: ?[]const u8 = null;
    var batch_size: u32 = 16;
    var n_ctx: u32 = 8192;
    var auto_fit = false;
    var flash_attn: engine_mod.FlashAttentionMode = .auto;
    var ref_dir: ?[]const u8 = null;
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--model")) model_path = args.next();
        if (std.mem.eql(u8, a, "--batch")) batch_size = std.fmt.parseInt(u32, args.next() orelse "16", 10) catch 16;
        if (std.mem.eql(u8, a, "--n-ctx")) n_ctx = std.fmt.parseInt(u32, args.next() orelse "8192", 10) catch 8192;
        if (std.mem.eql(u8, a, "--auto-fit")) auto_fit = true;
        if (std.mem.eql(u8, a, "--ref-dir")) ref_dir = args.next();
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
        std.debug.print(
            "usage: embed-batch-equiv --model <gguf> [--batch N] [--n-ctx CTX] [--auto-fit] [--flash-attn auto|on|off] [--ref-dir DIR]\n",
            .{},
        );
        return;
    };

    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    const mp_z = try alloc.dupeZ(u8, mp);
    defer alloc.free(mp_z);

    const gpu_layers = if (auto_fit)
        gpu_layer_policy.autoFit(mp_z, n_ctx)
    else
        gpu_layer_policy.defaultSelection(n_ctx);

    const cfg: engine_mod.EngineConfig = .{
        .model_path = mp_z,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = batch_size,
        .flash_attn = flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
        .swa_full = false,
        .kv_unified = true,
    };

    var eng = try Engine.init(alloc, cfg);
    defer eng.deinit();

    const n_embd = eng.nEmbd();
    const n_texts = @min(Texts.len, batch_size);
    const texts = Texts[0..n_texts];
    const tok_scratch = try alloc.alloc(c.llama_token, cfg.n_ctx);
    defer alloc.free(tok_scratch);

    const seq = try allocVecSlices(alloc, n_texts, n_embd);
    defer alloc.free(seq.slices);
    defer alloc.free(seq.storage);
    const engine_batch = try allocVecSlices(alloc, n_texts, n_embd);
    defer alloc.free(engine_batch.slices);
    defer alloc.free(engine_batch.storage);

    _ = try eng.embedInto(texts[0], 0, tok_scratch, seq.slices[0]);
    try eng.embedBatch(texts, tok_scratch, engine_batch.slices, null);

    const seq_timing = try runSequential(&eng, texts, tok_scratch, seq.storage, n_embd);
    const engine_batch_timing = try runEngineBatch(&eng, texts, tok_scratch, engine_batch.slices);

    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [1024]u8 = undefined;
    const header = try std.fmt.bufPrint(
        &buf,
        "[equiv] backend={s} texts={d} n_embd={d} batch={d} n_ctx={d}\n",
        .{ @tagName(build_config.backend), n_texts, n_embd, batch_size, cfg.n_ctx },
    );
    _ = try stdout.write(header);
    const timing = try std.fmt.bufPrint(
        &buf,
        "[timing.engine] sequential_ms={d:.2} sequential_ms_per_text={d:.2} batch_ms={d:.2} batch_ms_per_text={d:.2} batch_speedup={d:.2}x\n",
        .{
            seq_timing.total_ms,
            seq_timing.ms_per_text,
            engine_batch_timing.total_ms,
            engine_batch_timing.ms_per_text,
            if (engine_batch_timing.ms_per_text > 0) seq_timing.ms_per_text / engine_batch_timing.ms_per_text else 0.0,
        },
    );
    _ = try stdout.write(timing);

    var any_fail = false;
    const engine_vs_seq = compareVecSets("engine_batch_vs_seq", seq.storage, engine_batch.storage, n_texts, n_embd);
    try printCompare(stdout, engine_vs_seq);
    any_fail = any_fail or engine_vs_seq.failed();

    if (try maybeCompareRefDir(alloc, ref_dir, "ref_vs_seq", seq.storage, n_texts, n_embd)) |stats| {
        try printCompare(stdout, stats);
        any_fail = any_fail or stats.failed();
    }
    if (try maybeCompareRefDir(alloc, ref_dir, "ref_vs_engine_batch", engine_batch.storage, n_texts, n_embd)) |stats| {
        try printCompare(stdout, stats);
        any_fail = any_fail or stats.failed();
    }

    if (build_config.backend == .algebra) {
        var native_runtime = algebra_backend.EmbeddingRuntime.initNativeDenseFromConfig(alloc, cfg, batch_size) catch |err| {
            const unavailable = try std.fmt.bufPrint(
                &buf,
                "[timing.native] unavailable={s}\n",
                .{@errorName(err)},
            );
            _ = try stdout.write(unavailable);
            if (any_fail) std.process.exit(1);
            return;
        };
        defer native_runtime.deinit();

        const native_batch = try allocVecSlices(alloc, n_texts, n_embd);
        defer alloc.free(native_batch.slices);
        defer alloc.free(native_batch.storage);

        try native_runtime.embedBatch(texts, native_batch.slices, null);
        const native_timing = try runNativeBatch(&native_runtime, texts, native_batch.slices);
        const native_line = try std.fmt.bufPrint(
            &buf,
            "[timing.native] batch_ms={d:.2} batch_ms_per_text={d:.2} native_over_engine={d:.2}x\n",
            .{
                native_timing.total_ms,
                native_timing.ms_per_text,
                if (native_timing.ms_per_text > 0) engine_batch_timing.ms_per_text / native_timing.ms_per_text else 0.0,
            },
        );
        _ = try stdout.write(native_line);

        const native_vs_seq = compareVecSets("native_vs_seq", seq.storage, native_batch.storage, n_texts, n_embd);
        const native_vs_engine = compareVecSets("native_vs_engine_batch", engine_batch.storage, native_batch.storage, n_texts, n_embd);
        try printCompare(stdout, native_vs_seq);
        try printCompare(stdout, native_vs_engine);
        any_fail = any_fail or native_vs_seq.failed() or native_vs_engine.failed();

        if (try maybeCompareRefDir(alloc, ref_dir, "ref_vs_native_batch", native_batch.storage, n_texts, n_embd)) |stats| {
            try printCompare(stdout, stats);
            any_fail = any_fail or stats.failed();
        }
    }

    if (any_fail) std.process.exit(1);
}
