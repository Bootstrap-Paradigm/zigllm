// bench_concurrent.zig — two-queue overlap bench, migrated to the
// zigllm-bench subcommand shape. Measures whether two MTLCommandQueues
// on the same M1 Max GPU actually run concurrently for compute-bound
// GEMM workloads.
//
// CLI (after `zigllm-bench concurrent`):
//   --m / --n / --k            big-GEMM shape (default 2048)
//   --sm / --sn / --sk         small-GEMM shape for asymmetric mode
//                              (default: same as big → symmetric)
//   --iters N                  iterations per queue (default 50)
//
// Same math as the original `concurrent-bench` standalone but ~30% less
// code because Metal/MFA setup + arg parsing come from bench_common.

const std = @import("std");
const common = @import("bench_common");
const mfa = @cImport({ @cInclude("mfa.h"); });

fn encodeGemm(
    ctx: *anyopaque,
    queue: *anyopaque,
    params: mfa.ccv_nnc_mfa_gemm_params_t,
    buf_a: *anyopaque,
    buf_b: *anyopaque,
    buf_c: *anyopaque,
) void {
    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return;
    var tensors = [_:null]?*anyopaque{ buf_a, buf_b, buf_c };
    var offsets = [_]usize{ 0, 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_gemm(ctx, params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

fn buildParams(M: u32, N: u32, K: u32) mfa.ccv_nnc_mfa_gemm_params_t {
    return .{
        .data_type = 16, .M = M, .N = N, .K = K,
        .A_trans = 0, .B_trans = 0, .D_trans = 0,
        .fused_bias = 0, .register_float = 0, .use_neural_accelerators = 0,
        .batch_dimension = 1,
        .batch_stride_a = 0, .batch_stride_b = 0, .batch_stride_c = 0, .batch_stride_d = 0,
    };
}

pub fn run(args: []const []const u8) !void {
    const M = common.flagU32(args, "--m", 2048);
    const N = common.flagU32(args, "--n", 2048);
    const K = common.flagU32(args, "--k", 2048);
    const sM_default: u32 = 0;
    const sM = common.flagU32(args, "--sm", sM_default);
    const sN = common.flagU32(args, "--sn", sM_default);
    const sK = common.flagU32(args, "--sk", sM_default);
    const iters = common.flagU32(args, "--iters", 50);

    const asymmetric = sM > 0 and sN > 0 and sK > 0;
    const qB_M = if (asymmetric) sM else M;
    const qB_N = if (asymmetric) sN else N;
    const qB_K = if (asymmetric) sK else K;

    if (asymmetric) {
        common.writeFmt(
            "[bench concurrent] asymmetric: queue A {d}x{d}x{d}, queue B {d}x{d}x{d}, iters {d}\n\n",
            .{ M, N, K, qB_M, qB_N, qB_K, iters },
        );
    } else {
        common.writeFmt(
            "[bench concurrent] symmetric: both queues {d}x{d}x{d}, iters {d}\n\n",
            .{ M, N, K, iters },
        );
    }

    const device = common.getMetalDevice() orelse {
        common.writeFmt("FATAL: no Metal device\n", .{});
        return;
    };
    const queue_a = common.makeQueue(device) orelse return;
    const queue_b = common.makeQueue(device) orelse return;

    // Two MFA contexts: Phase 3 found that single-context two-queue
    // dispatch hits scratch-state races even for same-op same-queue.
    const ctx_a = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse return;
    defer mfa.ccv_nnc_deinit_mfa_context(ctx_a);
    const ctx_b = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse return;
    defer mfa.ccv_nnc_deinit_mfa_context(ctx_b);

    // Per-queue buffers + params
    const params_a = buildParams(M, N, K);
    const params_b = buildParams(qB_M, qB_N, qB_K);
    const bytes_a_buf: usize = @as(usize, M) * @as(usize, K) * 2;
    const bytes_b_buf: usize = @as(usize, K) * @as(usize, N) * 2;
    const bytes_c_buf: usize = @as(usize, M) * @as(usize, N) * 2;
    const bytes_a_buf2: usize = @as(usize, qB_M) * @as(usize, qB_K) * 2;
    const bytes_b_buf2: usize = @as(usize, qB_K) * @as(usize, qB_N) * 2;
    const bytes_c_buf2: usize = @as(usize, qB_M) * @as(usize, qB_N) * 2;

    const buf_a_a = common.makeSharedBuffer(device, bytes_a_buf) orelse return;
    const buf_a_b = common.makeSharedBuffer(device, bytes_b_buf) orelse return;
    const buf_a_c = common.makeSharedBuffer(device, bytes_c_buf) orelse return;
    const buf_b_a = common.makeSharedBuffer(device, bytes_a_buf2) orelse return;
    const buf_b_b = common.makeSharedBuffer(device, bytes_b_buf2) orelse return;
    const buf_b_c = common.makeSharedBuffer(device, bytes_c_buf2) orelse return;

    mfa.ccv_nnc_mfa_prepare_gemm(ctx_a, params_a);
    mfa.ccv_nnc_mfa_prepare_gemm(ctx_b, params_b);

    // Warmup
    encodeGemm(ctx_a, queue_a, params_a, buf_a_a, buf_a_b, buf_a_c);
    common.metal_sync_gpu(queue_a);
    encodeGemm(ctx_b, queue_b, params_b, buf_b_a, buf_b_b, buf_b_c);
    common.metal_sync_gpu(queue_b);

    // Solo A
    var t0 = common.nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) encodeGemm(ctx_a, queue_a, params_a, buf_a_a, buf_a_b, buf_a_c);
    common.metal_sync_gpu(queue_a);
    const ms_a = common.msElapsed(t0);

    // Solo B
    t0 = common.nowNs();
    i = 0;
    while (i < iters) : (i += 1) encodeGemm(ctx_b, queue_b, params_b, buf_b_a, buf_b_b, buf_b_c);
    common.metal_sync_gpu(queue_b);
    const ms_b = common.msElapsed(t0);

    // Parallel
    t0 = common.nowNs();
    i = 0;
    while (i < iters) : (i += 1) {
        encodeGemm(ctx_a, queue_a, params_a, buf_a_a, buf_a_b, buf_a_c);
        encodeGemm(ctx_b, queue_b, params_b, buf_b_a, buf_b_b, buf_b_c);
    }
    common.metal_sync_gpu(queue_a);
    common.metal_sync_gpu(queue_b);
    const ms_par = common.msElapsed(t0);

    const serial_sum = ms_a + ms_b;
    const min_solo = if (ms_a < ms_b) ms_a else ms_b;
    const overlap_pct = if (min_solo > 0) (serial_sum - ms_par) / min_solo * 100.0 else 0.0;
    const speedup = if (ms_par > 0) serial_sum / ms_par else 0.0;

    common.writeFmt(
        "Result:\n" ++
            "  queue A solo ({d}x{d}x{d}): {d:7.2} ms ({d:.3} ms/iter)\n" ++
            "  queue B solo ({d}x{d}x{d}): {d:7.2} ms ({d:.3} ms/iter)\n" ++
            "  serial sum:                  {d:7.2} ms\n" ++
            "  parallel (AB):               {d:7.2} ms\n" ++
            "  overlap (of smaller):        {d:6.1}%% hidden\n" ++
            "  speedup vs serial:           {d:6.2}x\n",
        .{
            M, N, K, ms_a, ms_a / @as(f64, @floatFromInt(iters)),
            qB_M, qB_N, qB_K, ms_b, ms_b / @as(f64, @floatFromInt(iters)),
            serial_sum, ms_par, overlap_pct, speedup,
        },
    );
}
