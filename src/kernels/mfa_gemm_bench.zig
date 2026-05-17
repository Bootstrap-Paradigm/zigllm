// mfa_gemm_bench.zig — Standalone MFA fp16 GEMM benchmark via the vtable.
//
// This is not part of the decode path. It exists to prove that the Phase 1
// kernel registry correctly admits a second (non-ggml) backend and that MFA
// can be driven end-to-end from Zig via the same Kernel interface the decode
// loop uses. Phase 2 will lift real per-op MFA kernels (attention, RMSNorm,
// SiLU) out of this file once the wiring is understood.
//
// Expected result on M1 Max: ~8–9 TFLOPS for fp16 GEMM at M=N=K=2048, matching
// reference_mfa_draw_things_kernels memory baseline (9.18 TFLOPS).

const std = @import("std");
const vt = @import("kernel_vtable");
const mfa = @cImport({
    @cInclude("mfa.h");
});
const objc = @cImport({
    @cInclude("objc/runtime.h");
});

extern fn MTLCopyAllDevices() ?*anyopaque;
extern fn objc_msgSend(obj: *anyopaque, sel: ?*anyopaque, ...) callconv(.c) *anyopaque;
// shims/metal_sync.m — commits an empty command buffer and waits. Needed
// because ccv_nnc_finish_command_batch does not block on GPU completion,
// so wall-clock around encode_gemm alone reports dispatch-only time.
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
    // MTLResourceStorageModeShared == 0 on Apple Silicon.
    return msgSendBuf(device, sel, @intCast(bytes), 0);
}

fn bufferContents(buf: *anyopaque) [*]u8 {
    const sel = objc.sel_registerName("contents");
    const p = objc_msgSend(buf, sel);
    return @ptrCast(p);
}

fn run(ctx: *vt.KernelCtx) u64 {
    const p = switch (ctx.op_data) {
        .gemm_bench => |x| x,
        else => return 0,
    };

    const device = getMetalDevice() orelse {
        p.tflops_out.* = -1.0;
        return 0;
    };
    const queue = makeQueue(device) orelse {
        p.tflops_out.* = -2.0;
        return 0;
    };

    const mfa_ctx = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse {
        p.tflops_out.* = -3.0;
        return 0;
    };
    defer mfa.ccv_nnc_deinit_mfa_context(mfa_ctx);

    if (mfa.ccv_nnc_mfa_context_supported(mfa_ctx) == 0) {
        p.tflops_out.* = -4.0;
        return 0;
    }

    const M: u32 = p.m;
    const N: u32 = p.n;
    const K: u32 = p.k;
    const iters: u32 = if (p.iters == 0) 10 else p.iters;

    const bytes_a: usize = @as(usize, M) * @as(usize, K) * 2;
    const bytes_b: usize = @as(usize, K) * @as(usize, N) * 2;
    const bytes_c: usize = @as(usize, M) * @as(usize, N) * 2;

    const buf_a = makeSharedBuffer(device, bytes_a) orelse {
        p.tflops_out.* = -5.0;
        return 0;
    };
    const buf_b = makeSharedBuffer(device, bytes_b) orelse {
        p.tflops_out.* = -6.0;
        return 0;
    };
    const buf_c = makeSharedBuffer(device, bytes_c) orelse {
        p.tflops_out.* = -7.0;
        return 0;
    };

    // Fill A and B with small fp16 values so compiler doesn't elide work.
    // 0x3C00 == fp16 1.0; 0x3800 == fp16 0.5. Pattern doesn't matter for perf.
    const a_data = bufferContents(buf_a);
    const b_data = bufferContents(buf_b);
    @memset(a_data[0..bytes_a], 0x3C);
    @memset(b_data[0..bytes_b], 0x38);

    const params: mfa.ccv_nnc_mfa_gemm_params_t = .{
        // MTL::DataTypeHalf = 16. Verified by mfa_extract/dit/dit_final.m:54.
        // The 0x40010 value used in mfa_extract/test_mfa.zig passes prepare_gemm
        // but fails the strict switch in ccv_nnc_mfa_encode_gemm (gemm.cpp:261).
        .data_type = 16,
        .M = M,
        .N = N,
        .K = K,
        .A_trans = 0,
        .B_trans = 0,
        .D_trans = 0,
        .fused_bias = 0,
        .register_float = 0,
        .use_neural_accelerators = 0,
        .batch_dimension = 1,
        .batch_stride_a = 0,
        .batch_stride_b = 0,
        .batch_stride_c = 0,
        .batch_stride_d = 0,
    };
    mfa.ccv_nnc_mfa_prepare_gemm(mfa_ctx, params);

    // Warmup: 2 iters to shake out shader caches and command queue priming.
    // Force GPU completion with metal_sync_gpu so the next pass starts cold.
    var warmup: u32 = 0;
    while (warmup < 2) : (warmup += 1) {
        const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return 0;
        var tensors = [_:null]?*anyopaque{ buf_a, buf_b, buf_c };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_gemm(mfa_ctx, params, batch, @ptrCast(&tensors), &offsets);
        mfa.ccv_nnc_finish_command_batch(batch);
    }
    metal_sync_gpu(queue);

    // Timed: iters encodes, each in its own command batch, then one global
    // sync so the wall-clock covers actual GPU work, not just command
    // submission. Finish_command_batch commits but does not block.
    const t0 = std.time.nanoTimestamp();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return 0;
        var tensors = [_:null]?*anyopaque{ buf_a, buf_b, buf_c };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_gemm(mfa_ctx, params, batch, @ptrCast(&tensors), &offsets);
        mfa.ccv_nnc_finish_command_batch(batch);
    }
    metal_sync_gpu(queue);
    const t1 = std.time.nanoTimestamp();

    const elapsed_ns: u64 = @intCast(t1 - t0);
    const elapsed_s: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;
    const flops_per_iter: f64 = 2.0 * @as(f64, @floatFromInt(M)) *
        @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
    const total_flops: f64 = flops_per_iter * @as(f64, @floatFromInt(iters));
    const tflops: f64 = total_flops / elapsed_s / 1e12;
    p.tflops_out.* = @floatCast(tflops);

    return elapsed_ns;
}

pub const kernel: vt.Kernel = .{
    .name = "mfa_gemm_bench",
    .backend = .mfa,
    .op = .gemm_standalone_bench,
    .run = run,
};
