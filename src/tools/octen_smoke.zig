const std = @import("std");
const build_config = @import("config");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const gpu_layer_policy = @import("gpu_layer_policy");

const VectorStats = struct {
    min: f32,
    max: f32,
    sum: f64,
    l2: f64,
};

fn silentLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}

fn stdoutWrite(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [2048]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(line) catch {};
}

fn printHelp() void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    _ = stdout.write(
        "octen-smoke - concise live Octen embedding witness\n" ++
            "\n" ++
            "Usage:\n" ++
            "  octen-smoke --model /path/to/Octen-Embedding-0.6B-f16.gguf [options] [text]\n" ++
            "\n" ++
            "Options:\n" ++
            "  --model PATH       GGUF embedding model path\n" ++
            "  --n-ctx N          Context size (default 4096)\n" ++
            "  --auto-fit         Use GPU auto-fit policy\n" ++
            "  --flash-attn MODE  auto|on|off (default auto)\n" ++
            "  -h, --help         Show this help\n" ++
            "\n" ++
            "Output:\n" ++
            "  Prints token count, embedding dimensionality, load/embed latency,\n" ++
            "  vector L2 norm, min/max, and the first 8 coordinates.\n",
    ) catch {};
}

fn computeStats(vec: []const f32) VectorStats {
    std.debug.assert(vec.len > 0);
    var min_v = vec[0];
    var max_v = vec[0];
    var sum: f64 = 0;
    var sq_sum: f64 = 0;
    for (vec) |value| {
        if (value < min_v) min_v = value;
        if (value > max_v) max_v = value;
        sum += value;
        const vf = @as(f64, value);
        sq_sum += vf * vf;
    }
    return .{
        .min = min_v,
        .max = max_v,
        .sum = sum,
        .l2 = @sqrt(sq_sum),
    };
}

fn printHead(vec: []const f32, head_len: usize) void {
    const take = @min(vec.len, head_len);
    stdoutWrite("[octen-smoke.head{d}] ", .{take});
    for (vec[0..take], 0..) |value, i| {
        if (i != 0) stdoutWrite(",", .{});
        stdoutWrite("{d:.6}", .{value});
    }
    stdoutWrite("\n", .{});
}

fn nsNow() i128 {
    return std.time.nanoTimestamp();
}

fn msSince(t0: i128) f64 {
    return @as(f64, @floatFromInt(nsNow() - t0)) / 1_000_000.0;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var args = std.process.args();
    _ = args.next();

    var model_path: ?[]const u8 = null;
    var input_text: []const u8 = "octen smoke retrieval quality";
    var n_ctx: u32 = 4096;
    var auto_fit = false;
    var flash_attn: engine_mod.FlashAttentionMode = .auto;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printHelp();
            return;
        }
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = args.next();
            continue;
        }
        if (std.mem.eql(u8, arg, "--n-ctx")) {
            n_ctx = std.fmt.parseInt(u32, args.next() orelse "4096", 10) catch 4096;
            continue;
        }
        if (std.mem.eql(u8, arg, "--auto-fit")) {
            auto_fit = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--flash-attn")) {
            const mode = args.next() orelse {
                std.debug.print("ERROR: --flash-attn requires auto|on|off\n", .{});
                return;
            };
            flash_attn = engine_mod.FlashAttentionMode.parse(mode) orelse {
                std.debug.print("ERROR: --flash-attn must be auto|on|off\n", .{});
                return;
            };
            continue;
        }
        input_text = arg;
    }

    const model = model_path orelse {
        printHelp();
        return;
    };
    const mp_z = try alloc.dupeZ(u8, model);
    defer alloc.free(mp_z);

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
        .n_seq_max = 1,
        .flash_attn = flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    };

    const t_load = nsNow();
    var eng = try Engine.init(alloc, cfg);
    defer eng.deinit();
    const load_ms = msSince(t_load);

    const n_embd = eng.nEmbd();
    const tok_scratch = try alloc.alloc(c.llama_token, cfg.n_ctx);
    defer alloc.free(tok_scratch);
    const out_buf = try alloc.alloc(f32, n_embd);
    defer alloc.free(out_buf);

    var out_slices = [_][]f32{out_buf};
    var token_counts = [_]usize{0};
    const texts = [_][]const u8{input_text};

    const t_embed = nsNow();
    try eng.embedBatch(texts[0..], tok_scratch, out_slices[0..], token_counts[0..]);
    const embed_ms = msSince(t_embed);

    const stats = computeStats(out_buf);
    stdoutWrite(
        "[octen-smoke] backend={s} model={s} text_bytes={d} tokens={d} dims={d} n_ctx={d} load_ms={d:.2} embed_ms={d:.2} l2={d:.6} min={d:.6} max={d:.6} sum={d:.6}\n",
        .{
            @tagName(build_config.backend),
            std.fs.path.basename(model),
            input_text.len,
            token_counts[0],
            n_embd,
            cfg.n_ctx,
            load_ms,
            embed_ms,
            stats.l2,
            stats.min,
            stats.max,
            stats.sum,
        },
    );
    printHead(out_buf, 8);
}

test "computeStats reports min max and l2" {
    const vec = [_]f32{ -3.0, 4.0, 0.0 };
    const stats = computeStats(&vec);
    try std.testing.expectEqual(@as(f32, -3.0), stats.min);
    try std.testing.expectEqual(@as(f32, 4.0), stats.max);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), stats.sum, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), stats.l2, 1e-9);
}
