// mfa_selftest.zig — Phase 1/2 harness for the algebra backend's kernel vtable.
//
// Modes:
//   default / --kernel gemm    → MFA fp16 GEMM bench
//   --kernel attention         → MFA FlashAttention bench
//   --kernel rms_norm          → MFA RMSNorm bench (reports GB/s)
//   --kernel-plan <model>      → sweep all kernels at model-relevant shapes,
//                                print a per-op table. Model tags:
//                                qwen-0.5b / qwen-1.5b / qwen-7b.
//
// Build: `zig build algebra-selftest`

const std = @import("std");
const vt = @import("kernel_vtable");
const mfa_gemm_bench = @import("mfa_gemm_bench");
const mfa_attention_bench = @import("mfa_attention_bench");
const mfa_rms_norm_bench = @import("mfa_rms_norm_bench");

fn parseU32(arg: []const u8) ?u32 {
    return std.fmt.parseInt(u32, arg, 10) catch null;
}

fn writeFmt(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(s) catch {};
}

const ModelShape = struct {
    name: []const u8,
    H: u32,
    I: u32,
    NH: u32,
    NKV: u32,
    HD: u32,
    L: u32,
};

const MODEL_TABLE = [_]ModelShape{
    .{ .name = "qwen-0.5b", .H = 896, .I = 4864, .NH = 14, .NKV = 2, .HD = 64, .L = 24 },
    .{ .name = "qwen-1.5b", .H = 1536, .I = 8960, .NH = 12, .NKV = 2, .HD = 128, .L = 28 },
    .{ .name = "qwen-7b", .H = 3584, .I = 18944, .NH = 28, .NKV = 4, .HD = 128, .L = 28 },
    // --- Diffusion transformer shapes (no GQA: NKV == NH) ---
    // DiT-XL/2 (image gen, 256²+): 28 blocks, H=1152, NH=16, HD=72.
    // Input seq = 256 latent tokens (conditioned on class), intermediate 4×H.
    .{ .name = "dit-xl", .H = 1152, .I = 4608, .NH = 16, .NKV = 16, .HD = 72, .L = 28 },
    // PixArt-XL (T2I): larger sequence for text-conditioned gen.
    .{ .name = "pixart-xl", .H = 1152, .I = 4608, .NH = 16, .NKV = 16, .HD = 72, .L = 28 },
    // SDXL UNet-style transformer (used in diffusion blocks inside UNet):
    // H=2048, NH=10, HD=64. Approx block shape, seq depends on resolution.
    .{ .name = "sdxl-dit", .H = 2048, .I = 8192, .NH = 10, .NKV = 10, .HD = 64, .L = 10 },
};

fn findModel(name: []const u8) ?ModelShape {
    for (MODEL_TABLE) |m| {
        if (std.mem.eql(u8, m.name, name)) return m;
    }
    return null;
}

fn runGemm(M: u32, N: u32, K: u32, iters: u32) f32 {
    var registry = vt.Registry.init(std.heap.page_allocator);
    defer registry.deinit();
    registry.register(mfa_gemm_bench.kernel) catch return -1;
    const k = registry.findByName("mfa_gemm_bench") orelse return -1;
    var tflops: f32 = 0;
    var kctx: vt.KernelCtx = .{ .op_data = .{ .gemm_bench = .{
        .m = M, .n = N, .k = K, .iters = iters, .tflops_out = &tflops,
    } } };
    _ = k.run(&kctx);
    return tflops;
}

fn runAttention(R: u32, C: u32, Hq: u32, Hk: u32, D: u32, iters: u32) f32 {
    var registry = vt.Registry.init(std.heap.page_allocator);
    defer registry.deinit();
    registry.register(mfa_attention_bench.kernel) catch return -1;
    const k = registry.findByName("mfa_attention_bench") orelse return -1;
    var tflops: f32 = 0;
    var kctx: vt.KernelCtx = .{ .op_data = .{ .attention_bench = .{
        .R = R, .C = C, .Hq = Hq, .Hk = Hk, .D = D, .iters = iters, .tflops_out = &tflops,
    } } };
    _ = k.run(&kctx);
    return tflops;
}

fn runRmsNorm(channels: u32, sequence: u32, iters: u32) f32 {
    var registry = vt.Registry.init(std.heap.page_allocator);
    defer registry.deinit();
    registry.register(mfa_rms_norm_bench.kernel) catch return -1;
    const k = registry.findByName("mfa_rms_norm_bench") orelse return -1;
    var gbps: f32 = 0;
    var kctx: vt.KernelCtx = .{ .op_data = .{ .rms_norm_bench = .{
        .channels = channels, .sequence = sequence, .iters = iters, .gb_per_s_out = &gbps,
    } } };
    _ = k.run(&kctx);
    return gbps;
}

fn kernelPlan(model: ModelShape) void {
    writeFmt(
        "\n[algebra-selftest] Kernel plan for {s}: H={d} I={d} NH={d} NKV={d} HD={d} L={d}\n" ++
            "{s}\n",
        .{ model.name, model.H, model.I, model.NH, model.NKV, model.HD, model.L,
           "-----------------------------------------------------------------" },
    );

    writeFmt("{s:<30} {s:>12} {s:>12}\n", .{ "op", "shape", "metric" });
    writeFmt("{s}\n", .{"-----------------------------------------------------------------"});

    // --- GEMM shapes: decode (M=1, BW-bound), verify (M=6 for k=5 spec), prefill (M=512, compute-bound) ---
    const qkv_n = (model.NH + 2 * model.NKV) * model.HD;
    const gemm_shapes = .{
        .{ "gemm qkv_proj (decode M=1)", @as(u32, 1), qkv_n, model.H, @as(u32, 200) },
        .{ "gemm o_proj   (decode M=1)", @as(u32, 1), model.H, model.NH * model.HD, @as(u32, 200) },
        .{ "gemm gate_up  (decode M=1)", @as(u32, 1), 2 * model.I, model.H, @as(u32, 200) },
        .{ "gemm down     (decode M=1)", @as(u32, 1), model.H, model.I, @as(u32, 200) },
        .{ "gemm qkv_proj (verify  M=6)", @as(u32, 6), qkv_n, model.H, @as(u32, 100) },
        .{ "gemm o_proj   (verify  M=6)", @as(u32, 6), model.H, model.NH * model.HD, @as(u32, 100) },
        .{ "gemm gate_up  (verify  M=6)", @as(u32, 6), 2 * model.I, model.H, @as(u32, 100) },
        .{ "gemm down     (verify  M=6)", @as(u32, 6), model.H, model.I, @as(u32, 100) },
        // Batched-verify regime: B×(k+1) for continuous-batching serving.
        // Crossover hunt — does MFA catch ggml Q4 anywhere here?
        .{ "gemm qkv_proj (batch  M=17)", @as(u32, 17), qkv_n, model.H, @as(u32, 50) },
        .{ "gemm gate_up  (batch  M=17)", @as(u32, 17), 2 * model.I, model.H, @as(u32, 50) },
        .{ "gemm qkv_proj (batch  M=32)", @as(u32, 32), qkv_n, model.H, @as(u32, 40) },
        .{ "gemm gate_up  (batch  M=32)", @as(u32, 32), 2 * model.I, model.H, @as(u32, 40) },
        .{ "gemm qkv_proj (batch  M=64)", @as(u32, 64), qkv_n, model.H, @as(u32, 30) },
        .{ "gemm gate_up  (batch  M=64)", @as(u32, 64), 2 * model.I, model.H, @as(u32, 30) },
        .{ "gemm qkv_proj (batch M=128)", @as(u32, 128), qkv_n, model.H, @as(u32, 30) },
        .{ "gemm gate_up  (batch M=128)", @as(u32, 128), 2 * model.I, model.H, @as(u32, 30) },
        .{ "gemm qkv_proj (prefill M=512)", @as(u32, 512), qkv_n, model.H, @as(u32, 30) },
        .{ "gemm o_proj   (prefill M=512)", @as(u32, 512), model.H, model.NH * model.HD, @as(u32, 30) },
        .{ "gemm gate_up  (prefill M=512)", @as(u32, 512), 2 * model.I, model.H, @as(u32, 30) },
        .{ "gemm down     (prefill M=512)", @as(u32, 512), model.H, model.I, @as(u32, 30) },
    };
    inline for (gemm_shapes) |s| {
        const tflops = runGemm(s[1], s[2], s[3], s[4]);
        var shape_buf: [64]u8 = undefined;
        const shape_str = std.fmt.bufPrint(&shape_buf, "{d}x{d}x{d}", .{ s[1], s[2], s[3] }) catch "?";
        writeFmt("{s:<30} {s:>12} {d:>8.2} TFLOPS\n", .{ s[0], shape_str, tflops });
    }

    // --- Attention ---
    writeFmt("{s}\n", .{""});
    // decode attention: R=1, C=2048 (typical context), GQA Hq/Hk
    const attn_decode_tflops = runAttention(1, 2048, model.NH, model.NKV, model.HD, 100);
    writeFmt("{s:<30} R=1 C=2048 {d:>8.2} TFLOPS\n", .{ "attn decode", attn_decode_tflops });
    const attn_verify_tflops = runAttention(6, 2048, model.NH, model.NKV, model.HD, 100);
    writeFmt("{s:<30} R=6 C=2048 {d:>8.2} TFLOPS\n", .{ "attn verify (k=5)", attn_verify_tflops });
    const attn_prefill_tflops = runAttention(512, 512, model.NH, model.NKV, model.HD, 30);
    writeFmt("{s:<30} R=C=512   {d:>8.2} TFLOPS\n", .{ "attn prefill", attn_prefill_tflops });

    // --- RMSNorm ---
    writeFmt("{s}\n", .{""});
    const rms_decode_gbps = runRmsNorm(model.H, 1, 2000);
    writeFmt("{s:<30} C={d:<4} S=1   {d:>8.1} GB/s\n", .{ "rms_norm decode", model.H, rms_decode_gbps });
    const rms_prefill_gbps = runRmsNorm(model.H, 512, 200);
    writeFmt("{s:<30} C={d:<4} S=512 {d:>8.1} GB/s\n", .{ "rms_norm prefill", model.H, rms_prefill_gbps });

    writeFmt("\n[algebra-selftest] Reference peaks on M1 Max:\n", .{});
    writeFmt("  GEMM fp16 large M     : 9.18 TFLOPS\n", .{});
    writeFmt("  FlashAttention prefill: 8.06 TFLOPS (83% ALU)\n", .{});
    writeFmt("  LPDDR5 peak bandwidth : 400 GB/s (realized 40-90 GB/s decode)\n", .{});
}

pub fn main() !void {
    var mode: enum { gemm, attention, rms_norm, plan } = .gemm;
    var plan_model: ?ModelShape = null;

    var M: u32 = 2048;
    var N: u32 = 2048;
    var K: u32 = 2048;
    var gemm_iters: u32 = 20;

    var R: u32 = 512;
    var C: u32 = 512;
    var Hq: u32 = 14;
    var Hk: u32 = 2;
    var D: u32 = 64;
    var attn_iters: u32 = 30;

    var channels: u32 = 896;
    var seq: u32 = 1;
    var rms_iters: u32 = 1000;

    var args_iter = std.process.args();
    _ = args_iter.next();
    while (args_iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--kernel")) {
            const v = args_iter.next() orelse break;
            if (std.mem.eql(u8, v, "gemm")) mode = .gemm
            else if (std.mem.eql(u8, v, "attention")) mode = .attention
            else if (std.mem.eql(u8, v, "rms_norm")) mode = .rms_norm;
        } else if (std.mem.eql(u8, arg, "--kernel-plan")) {
            const v = args_iter.next() orelse break;
            plan_model = findModel(v);
            if (plan_model == null) {
                writeFmt("[algebra-selftest] unknown model '{s}'; known: qwen-0.5b, qwen-1.5b, qwen-7b, dit-xl, pixart-xl, sdxl-dit\n", .{v});
                return;
            }
            mode = .plan;
        } else if (std.mem.eql(u8, arg, "--m")) { const v = args_iter.next() orelse break; M = parseU32(v) orelse M; }
        else if (std.mem.eql(u8, arg, "--n")) { const v = args_iter.next() orelse break; N = parseU32(v) orelse N; }
        else if (std.mem.eql(u8, arg, "--k")) { const v = args_iter.next() orelse break; K = parseU32(v) orelse K; }
        else if (std.mem.eql(u8, arg, "--iters")) {
            const v = args_iter.next() orelse break;
            const iv = parseU32(v) orelse gemm_iters;
            gemm_iters = iv; attn_iters = iv; rms_iters = iv;
        }
        else if (std.mem.eql(u8, arg, "--r")) { const v = args_iter.next() orelse break; R = parseU32(v) orelse R; }
        else if (std.mem.eql(u8, arg, "--c")) { const v = args_iter.next() orelse break; C = parseU32(v) orelse C; }
        else if (std.mem.eql(u8, arg, "--hq")) { const v = args_iter.next() orelse break; Hq = parseU32(v) orelse Hq; }
        else if (std.mem.eql(u8, arg, "--hk")) { const v = args_iter.next() orelse break; Hk = parseU32(v) orelse Hk; }
        else if (std.mem.eql(u8, arg, "--d")) { const v = args_iter.next() orelse break; D = parseU32(v) orelse D; }
        else if (std.mem.eql(u8, arg, "--channels")) { const v = args_iter.next() orelse break; channels = parseU32(v) orelse channels; }
        else if (std.mem.eql(u8, arg, "--seq")) { const v = args_iter.next() orelse break; seq = parseU32(v) orelse seq; }
    }

    switch (mode) {
        .plan => kernelPlan(plan_model.?),
        .gemm => {
            writeFmt(
                "[algebra-selftest] Phase 1 vtable → MFA fp16 GEMM\n" ++
                    "[algebra-selftest] M={d} N={d} K={d} iters={d}\n",
                .{ M, N, K, gemm_iters });
            const tflops = runGemm(M, N, K, gemm_iters);
            writeFmt("[algebra-selftest] RESULT: {d:.2} TFLOPS\n", .{tflops});
        },
        .attention => {
            writeFmt(
                "[algebra-selftest] MFA FlashAttention\n" ++
                    "[algebra-selftest] R={d} C={d} Hq={d} Hk={d} D={d} iters={d}\n",
                .{ R, C, Hq, Hk, D, attn_iters });
            const tflops = runAttention(R, C, Hq, Hk, D, attn_iters);
            writeFmt("[algebra-selftest] RESULT: {d:.2} TFLOPS\n", .{tflops});
        },
        .rms_norm => {
            writeFmt(
                "[algebra-selftest] MFA RMSNorm\n" ++
                    "[algebra-selftest] C={d} S={d} iters={d}\n",
                .{ channels, seq, rms_iters });
            const gbps = runRmsNorm(channels, seq, rms_iters);
            writeFmt("[algebra-selftest] RESULT: {d:.1} GB/s\n", .{gbps});
        },
    }
}
