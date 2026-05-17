// mfa_attention_bench.zig — MFA FlashAttention via the vtable.
//
// Shape convention matches the MFA/Draw Things API:
//   Q: [batch=1, R, Hq, D]  (R = seq_q)
//   K: [batch=1, C, Hk, D]  (C = seq_k, Hk <= Hq for GQA)
//   V: [batch=1, C, Hk, D]
//   O: [batch=1, R, Hq, D]
//
// FLOPs per call: 4·R·C·Hq·D (QK^T plus attn·V; softmax is lower-order).
//
// Expected on M1 Max (MFA docs + reference_mfa_draw_things_kernels memory):
//   ~8 TFLOPS fp16, 83% ALU utilisation for prefill-size shapes
//   (e.g. R=C=512, Hq=14, D=64). Decode shapes (R=1) are memory-bound.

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

fn run(ctx: *vt.KernelCtx) u64 {
    const p = switch (ctx.op_data) {
        .attention_bench => |x| x,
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

    const R = p.R;
    const C = p.C;
    const Hq = p.Hq;
    const Hk = p.Hk;
    const D = p.D;
    const iters: u32 = if (p.iters == 0) 20 else p.iters;

    const bytes_q: usize = @as(usize, R) * @as(usize, Hq) * @as(usize, D) * 2;
    const bytes_k: usize = @as(usize, C) * @as(usize, Hk) * @as(usize, D) * 2;
    const bytes_v: usize = @as(usize, C) * @as(usize, Hk) * @as(usize, D) * 2;
    const bytes_o: usize = @as(usize, R) * @as(usize, Hq) * @as(usize, D) * 2;

    const buf_q = makeSharedBuffer(device, bytes_q) orelse {
        p.tflops_out.* = -5.0;
        return 0;
    };
    const buf_k = makeSharedBuffer(device, bytes_k) orelse {
        p.tflops_out.* = -6.0;
        return 0;
    };
    const buf_v = makeSharedBuffer(device, bytes_v) orelse {
        p.tflops_out.* = -7.0;
        return 0;
    };
    const buf_o = makeSharedBuffer(device, bytes_o) orelse {
        p.tflops_out.* = -8.0;
        return 0;
    };

    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_attention_params_t);
    params.R = R;
    params.C = C;
    params.Hq = Hq;
    params.Hk = Hk;
    params.D = D;
    params.alpha = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(D)));
    params.data_type = 16; // MTL::DataTypeHalf
    params.type = 0;        // dense attention
    params.batched = 1;
    params.batch_dims_q[0] = 1;

    mfa.ccv_nnc_mfa_prepare_attention(mfa_ctx, params);

    // Warmup
    var w: u32 = 0;
    while (w < 2) : (w += 1) {
        const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return 0;
        var tensors = [_:null]?*anyopaque{ buf_q, buf_k, buf_v, buf_o };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_attention(mfa_ctx, params, batch, @ptrCast(&tensors), &offsets);
        mfa.ccv_nnc_finish_command_batch(batch);
    }
    metal_sync_gpu(queue);

    // Timed
    const t0 = std.time.nanoTimestamp();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return 0;
        var tensors = [_:null]?*anyopaque{ buf_q, buf_k, buf_v, buf_o };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_attention(mfa_ctx, params, batch, @ptrCast(&tensors), &offsets);
        mfa.ccv_nnc_finish_command_batch(batch);
    }
    metal_sync_gpu(queue);
    const t1 = std.time.nanoTimestamp();

    const elapsed_ns: u64 = @intCast(t1 - t0);
    const elapsed_s: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;
    const flops_per_iter: f64 = 4.0 * @as(f64, @floatFromInt(R)) *
        @as(f64, @floatFromInt(C)) *
        @as(f64, @floatFromInt(Hq)) *
        @as(f64, @floatFromInt(D));
    const tflops: f64 = flops_per_iter * @as(f64, @floatFromInt(iters)) / elapsed_s / 1e12;
    p.tflops_out.* = @floatCast(tflops);

    return elapsed_ns;
}

pub const kernel: vt.Kernel = .{
    .name = "mfa_attention_bench",
    .backend = .mfa,
    .op = .attention,
    .run = run,
};
