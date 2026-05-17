// concurrent_bench.zig — Honest measurement of "three-way parallel" on M1 Max.
//
// Phase 3 deliverable. Answers the real question:
//   Do two MTLCommandQueues on the same device actually run in parallel,
//   or do they share the same SIMD compute units and serialize?
//
// Design (after debugging MFA constraints):
//   MFA's lazy JIT / kernel cache is per-context and NOT safe for
//   concurrent-dispatch-before-sync across two queues, even with
//   separate contexts. So this bench uses TWO MFA contexts each
//   running the SAME op (GEMM) on its own queue — that exercises the
//   two-queue pipeline path without triggering MFA's cross-op state
//   bug. Overlap we measure here is a *lower bound* for what a
//   purpose-built multi-queue runtime could achieve.
//
// Measurements:
//   t_a_solo  = only queue A, N iters, synced.
//   t_b_solo  = only queue B, N iters, synced.
//   t_both    = both queues dispatching concurrently — we submit A[i] to
//               queue A then B[i] to queue B on every iter, then sync both.
//
// Metrics:
//   serial_sum    = t_a_solo + t_b_solo        (no overlap baseline)
//   parallel      = t_both                      (measured)
//   overlap_pct   = (serial_sum - parallel) / min(t_a, t_b) * 100
//                   0%  = GPU fully serializes across queues
//                   100% = one queue fully hidden behind the other
//   speedup_vs_serial = serial_sum / parallel
//
// Honest prediction: on M1 Max both workloads compete for SIMD ALUs, so
// we expect LOW overlap (~10-30%). True parallelism requires workloads
// with different bottlenecks (e.g. GPU compute ‖ ANE compute) or
// different resource usage (GPU compute ‖ memory prefetch via DMA).

const std = @import("std");
const mfa = @cImport({
    @cInclude("mfa.h");
});
const objc = @cImport({
    @cInclude("objc/runtime.h");
});

extern fn MTLCopyAllDevices() ?*anyopaque;
extern fn objc_msgSend(obj: *anyopaque, sel: ?*anyopaque, ...) callconv(.c) *anyopaque;
extern fn metal_sync_gpu(queue_ptr: *anyopaque) void;

const MsgSendIdx = *const fn (obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) callconv(.c) *anyopaque;
const MsgSendBuf = *const fn (obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) callconv(.c) *anyopaque;

fn msgSendIdx(obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) *anyopaque {
    const f: MsgSendIdx = @ptrCast(&objc_msgSend);
    return f(obj, sel, idx);
}
fn msgSendBuf(obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) *anyopaque {
    const f: MsgSendBuf = @ptrCast(&objc_msgSend);
    return f(obj, sel, length, options);
}

fn getMetalDevice() ?*anyopaque {
    const devices = MTLCopyAllDevices() orelse return null;
    const sel_count = objc.sel_registerName("count");
    const sel_obj = objc.sel_registerName("objectAtIndex:");
    const count: usize = @intFromPtr(objc_msgSend(devices, sel_count));
    if (count == 0) return null;
    return msgSendIdx(devices, sel_obj, 0);
}

fn makeQueue(device: *anyopaque) ?*anyopaque {
    const sel = objc.sel_registerName("newCommandQueue");
    return objc_msgSend(device, sel);
}

fn makeSharedBuffer(device: *anyopaque, bytes: usize) ?*anyopaque {
    const sel = objc.sel_registerName("newBufferWithLength:options:");
    return msgSendBuf(device, sel, @intCast(bytes), 0);
}

fn writeFmt(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(s) catch {};
}

fn parseU32(arg: []const u8) ?u32 {
    return std.fmt.parseInt(u32, arg, 10) catch null;
}

const GemmSetup = struct {
    params: mfa.ccv_nnc_mfa_gemm_params_t,
    buf_a: *anyopaque,
    buf_b: *anyopaque,
    buf_c: *anyopaque,
};

const AttnSetup = struct {
    params: mfa.ccv_nnc_mfa_attention_params_t,
    buf_q: *anyopaque,
    buf_k: *anyopaque,
    buf_v: *anyopaque,
    buf_o: *anyopaque,
};

fn setupGemm(device: *anyopaque, mfa_ctx: *anyopaque, M: u32, N: u32, K: u32) !GemmSetup {
    const bytes_a: usize = @as(usize, M) * @as(usize, K) * 2;
    const bytes_b: usize = @as(usize, K) * @as(usize, N) * 2;
    const bytes_c: usize = @as(usize, M) * @as(usize, N) * 2;
    const buf_a = makeSharedBuffer(device, bytes_a) orelse return error.MetalAlloc;
    const buf_b = makeSharedBuffer(device, bytes_b) orelse return error.MetalAlloc;
    const buf_c = makeSharedBuffer(device, bytes_c) orelse return error.MetalAlloc;

    const params: mfa.ccv_nnc_mfa_gemm_params_t = .{
        .data_type = 16, .M = M, .N = N, .K = K,
        .A_trans = 0, .B_trans = 0, .D_trans = 0,
        .fused_bias = 0, .register_float = 0, .use_neural_accelerators = 0,
        .batch_dimension = 1,
        .batch_stride_a = 0, .batch_stride_b = 0, .batch_stride_c = 0, .batch_stride_d = 0,
    };
    mfa.ccv_nnc_mfa_prepare_gemm(mfa_ctx, params);
    return .{ .params = params, .buf_a = buf_a, .buf_b = buf_b, .buf_c = buf_c };
}

fn setupAttn(device: *anyopaque, mfa_ctx: *anyopaque, R: u32, C: u32, Hq: u32, Hk: u32, D: u32) !AttnSetup {
    const bq: usize = @as(usize, R) * @as(usize, Hq) * @as(usize, D) * 2;
    const bk: usize = @as(usize, C) * @as(usize, Hk) * @as(usize, D) * 2;
    const bv = bk;
    const bo = bq;
    const buf_q = makeSharedBuffer(device, bq) orelse return error.MetalAlloc;
    const buf_k = makeSharedBuffer(device, bk) orelse return error.MetalAlloc;
    const buf_v = makeSharedBuffer(device, bv) orelse return error.MetalAlloc;
    const buf_o = makeSharedBuffer(device, bo) orelse return error.MetalAlloc;

    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_attention_params_t);
    params.R = R; params.C = C; params.Hq = Hq; params.Hk = Hk; params.D = D;
    params.alpha = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(D)));
    params.data_type = 16; params.type = 0;
    params.batched = 1; params.batch_dims_q[0] = 1;
    mfa.ccv_nnc_mfa_prepare_attention(mfa_ctx, params);
    return .{ .params = params, .buf_q = buf_q, .buf_k = buf_k, .buf_v = buf_v, .buf_o = buf_o };
}

fn encodeGemm(mfa_ctx: *anyopaque, queue: *anyopaque, g: GemmSetup) void {
    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return;
    var tensors = [_:null]?*anyopaque{ g.buf_a, g.buf_b, g.buf_c };
    var offsets = [_]usize{ 0, 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_gemm(mfa_ctx, g.params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

fn encodeAttn(mfa_ctx: *anyopaque, queue: *anyopaque, a: AttnSetup) void {
    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return;
    var tensors = [_:null]?*anyopaque{ a.buf_q, a.buf_k, a.buf_v, a.buf_o };
    var offsets = [_]usize{ 0, 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_attention(mfa_ctx, a.params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

pub fn main() !void {
    // Config. Big GEMM on queue A, optional small GEMM on queue B.
    // If --sm / --sn / --sk not passed, queue B runs the same shape as A
    // (symmetric test). If passed, queue B runs a smaller GEMM and we
    // report a hide_ratio: how much of the small workload is masked by
    // the big one. This is the regime where exp 33's 83% hiding lives.
    var M: u32 = 2048;
    var N: u32 = 2048;
    var K: u32 = 2048;
    var sM: u32 = 0;
    var sN: u32 = 0;
    var sK: u32 = 0;
    var iters: u32 = 50;

    var args_iter = std.process.args();
    _ = args_iter.next();
    while (args_iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--m")) { const v = args_iter.next() orelse break; M = parseU32(v) orelse M; }
        else if (std.mem.eql(u8, arg, "--n")) { const v = args_iter.next() orelse break; N = parseU32(v) orelse N; }
        else if (std.mem.eql(u8, arg, "--k")) { const v = args_iter.next() orelse break; K = parseU32(v) orelse K; }
        else if (std.mem.eql(u8, arg, "--sm")) { const v = args_iter.next() orelse break; sM = parseU32(v) orelse sM; }
        else if (std.mem.eql(u8, arg, "--sn")) { const v = args_iter.next() orelse break; sN = parseU32(v) orelse sN; }
        else if (std.mem.eql(u8, arg, "--sk")) { const v = args_iter.next() orelse break; sK = parseU32(v) orelse sK; }
        else if (std.mem.eql(u8, arg, "--iters")) { const v = args_iter.next() orelse break; iters = parseU32(v) orelse iters; }
    }

    const asymmetric = sM > 0 and sN > 0 and sK > 0;
    const qB_M = if (asymmetric) sM else M;
    const qB_N = if (asymmetric) sN else N;
    const qB_K = if (asymmetric) sK else K;
    if (asymmetric) {
        writeFmt(
            "[concurrent-bench] Asymmetric mode: big GEMM on queue A, small GEMM on queue B\n" ++
                "[concurrent-bench] Queue A: MFA GEMM M={d} N={d} K={d}\n" ++
                "[concurrent-bench] Queue B: MFA GEMM M={d} N={d} K={d}\n" ++
                "[concurrent-bench] Iters per queue: {d}\n" ++
                "[concurrent-bench] (reproducing exp 33 asymmetric 83%% hide regime)\n\n",
            .{ M, N, K, qB_M, qB_N, qB_K, iters },
        );
    } else {
        writeFmt(
            "[concurrent-bench] Symmetric mode: both queues run identical GEMM\n" ++
                "[concurrent-bench] Queue A == Queue B: MFA GEMM M={d} N={d} K={d}\n" ++
                "[concurrent-bench] Iters per queue: {d}\n\n",
            .{ M, N, K, iters },
        );
    }

    const device = getMetalDevice() orelse {
        writeFmt("FATAL: no Metal device\n", .{});
        return;
    };
    const queue_a = makeQueue(device) orelse return;
    const queue_b = makeQueue(device) orelse return;

    // Two independent MFA contexts — required because MFA's per-context
    // scratch state is not safe for in-flight cross-queue dispatch.
    const mfa_ctx_a = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse return;
    defer mfa.ccv_nnc_deinit_mfa_context(mfa_ctx_a);
    const mfa_ctx_b = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse return;
    defer mfa.ccv_nnc_deinit_mfa_context(mfa_ctx_b);

    // Same op (GEMM) on both contexts/queues — MFA's cross-op state bug
    // rules out GEMM‖attention; same-op still tests queue parallelism.
    // Shapes may differ (asymmetric mode) to test big ‖ small hide ratio.
    const gemm_a = setupGemm(device, mfa_ctx_a, M, N, K) catch return;
    const gemm_b = setupGemm(device, mfa_ctx_b, qB_M, qB_N, qB_K) catch return;

    // Warmup — let each context finish its lazy JIT on its own queue
    // before we try concurrent dispatch.
    encodeGemm(mfa_ctx_a, queue_a, gemm_a);
    metal_sync_gpu(queue_a);
    encodeGemm(mfa_ctx_b, queue_b, gemm_b);
    metal_sync_gpu(queue_b);
    var w: u32 = 0;
    while (w < 2) : (w += 1) {
        encodeGemm(mfa_ctx_a, queue_a, gemm_a);
        encodeGemm(mfa_ctx_b, queue_b, gemm_b);
    }
    metal_sync_gpu(queue_a);
    metal_sync_gpu(queue_b);

    // ---- solo GEMM on queue A ----
    var t0 = std.time.nanoTimestamp();
    var i: u32 = 0;
    while (i < iters) : (i += 1) encodeGemm(mfa_ctx_a, queue_a, gemm_a);
    metal_sync_gpu(queue_a);
    var t1 = std.time.nanoTimestamp();
    const t_gemm_ns: u64 = @intCast(t1 - t0);

    // ---- solo GEMM on queue B ----
    t0 = std.time.nanoTimestamp();
    i = 0;
    while (i < iters) : (i += 1) encodeGemm(mfa_ctx_b, queue_b, gemm_b);
    metal_sync_gpu(queue_b);
    t1 = std.time.nanoTimestamp();
    const t_attn_ns: u64 = @intCast(t1 - t0);

    // ---- parallel: both queues dispatching GEMM at the same time ----
    t0 = std.time.nanoTimestamp();
    i = 0;
    while (i < iters) : (i += 1) {
        encodeGemm(mfa_ctx_a, queue_a, gemm_a);
        encodeGemm(mfa_ctx_b, queue_b, gemm_b);
    }
    metal_sync_gpu(queue_a);
    metal_sync_gpu(queue_b);
    t1 = std.time.nanoTimestamp();
    const t_par_ns: u64 = @intCast(t1 - t0);

    const ms_gemm = @as(f64, @floatFromInt(t_gemm_ns)) / 1e6;
    const ms_attn = @as(f64, @floatFromInt(t_attn_ns)) / 1e6;
    const ms_par = @as(f64, @floatFromInt(t_par_ns)) / 1e6;
    const ms_serial_sum = ms_gemm + ms_attn;
    const ms_min = if (ms_gemm < ms_attn) ms_gemm else ms_attn;
    const overlap_pct = if (ms_min > 0) (ms_serial_sum - ms_par) / ms_min * 100.0 else 0.0;
    const speedup = if (ms_par > 0) ms_serial_sum / ms_par else 0.0;

    writeFmt("Result:\n", .{});
    writeFmt("  big   GEMM solo (queue A, {d}x{d}x{d}): {d:8.2} ms ({d:.3} ms/iter)\n",
        .{ M, N, K, ms_gemm, ms_gemm / @as(f64, @floatFromInt(iters)) });
    writeFmt("  small GEMM solo (queue B, {d}x{d}x{d}): {d:8.2} ms ({d:.3} ms/iter)\n",
        .{ qB_M, qB_N, qB_K, ms_attn, ms_attn / @as(f64, @floatFromInt(iters)) });
    writeFmt("  serial sum          : {d:8.2} ms\n", .{ms_serial_sum});
    writeFmt("  parallel (AB)       : {d:8.2} ms\n", .{ms_par});
    writeFmt("  overlap (of smaller): {d:6.1}%% hidden\n", .{overlap_pct});
    writeFmt("  speedup vs serial   : {d:6.2}x\n\n", .{speedup});

    writeFmt("Interpretation:\n", .{});
    if (overlap_pct > 70) {
        writeFmt("  High overlap — two queues actually run in parallel for this workload pair.\n", .{});
    } else if (overlap_pct > 30) {
        writeFmt("  Partial overlap — queues share GPU SIMD units but some pipelining helps.\n", .{});
    } else if (overlap_pct > -10) {
        writeFmt("  Negligible overlap — GPU serialises the two queues on shared compute resources.\n", .{});
        writeFmt("  'Three-way parallel' on same GPU is NOT free. Need different resources\n", .{});
        writeFmt("  (e.g. GPU ‖ ANE, or GPU compute ‖ DMA prefetch) for real parallelism.\n", .{});
    } else {
        writeFmt("  Negative overlap — parallel dispatch actively hurts due to contention.\n", .{});
    }
}
