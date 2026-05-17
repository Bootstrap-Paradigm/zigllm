// mfa_rms_norm_bench.zig — MFA RMSNorm via the vtable.
//
// Llama-style RMSNorm: Y = X * scale / sqrt(mean(X^2) + eps).
// Per MFA convention: normalization_type=2 selects RMSNorm (LayerNorm is 0).
// We pass 3 buffers [X, Y, scale] (NULL-terminated) which triggers the
// "bare RMSNorm" path in ccv_nnc_mfa_normalization.cpp (num_tensors==3).
// elementwise_affine=1 keeps the scale load.
//
// Bandwidth metric: RMSNorm is memory-bound. Reads X (C·S·2) + scale (C·2)
// + writes Y (C·S·2). For large sequence the X+Y reads/writes dominate, so
// bytes per call ≈ 4·C·S (fp16 read + write). We report GB/s to make
// saturation vs LPDDR5 bandwidth visible.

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
        .rms_norm_bench => |x| x,
        else => return 0,
    };

    const device = getMetalDevice() orelse {
        p.gb_per_s_out.* = -1.0;
        return 0;
    };
    const queue = makeQueue(device) orelse {
        p.gb_per_s_out.* = -2.0;
        return 0;
    };
    const mfa_ctx = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse {
        p.gb_per_s_out.* = -3.0;
        return 0;
    };
    defer mfa.ccv_nnc_deinit_mfa_context(mfa_ctx);
    if (mfa.ccv_nnc_mfa_context_supported(mfa_ctx) == 0) {
        p.gb_per_s_out.* = -4.0;
        return 0;
    }

    const C = p.channels;
    const S = p.sequence;
    const iters: u32 = if (p.iters == 0) 100 else p.iters;

    const bytes_x: usize = @as(usize, C) * @as(usize, S) * 2;
    const bytes_y: usize = @as(usize, C) * @as(usize, S) * 2;
    const bytes_scale: usize = @as(usize, C) * 2;

    const buf_x = makeSharedBuffer(device, bytes_x) orelse {
        p.gb_per_s_out.* = -5.0;
        return 0;
    };
    const buf_y = makeSharedBuffer(device, bytes_y) orelse {
        p.gb_per_s_out.* = -6.0;
        return 0;
    };
    const buf_scale = makeSharedBuffer(device, bytes_scale) orelse {
        p.gb_per_s_out.* = -7.0;
        return 0;
    };

    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_normalization_params_t);
    params.data_type = 16; // MTL::DataTypeHalf
    params.channel_count = C;
    params.channel_groups = 1;
    params.sequence_count = S;
    params.epsilon = 1e-6;
    params.elementwise_affine = 1;
    params.normalization_type = 2; // RMSNorm
    params.reuse_saved_statistics = 0;
    params.src_batch_stride = C * S;
    params.dst_batch_stride = C * S;
    params.batch_dims_data[0] = 1;

    mfa.ccv_nnc_mfa_prepare_normalization(mfa_ctx, params);

    // Warmup
    var w: u32 = 0;
    while (w < 3) : (w += 1) {
        const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return 0;
        var tensors = [_:null]?*anyopaque{ buf_x, buf_y, buf_scale };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_normalization(mfa_ctx, params, batch, @ptrCast(&tensors), &offsets);
        mfa.ccv_nnc_finish_command_batch(batch);
    }
    metal_sync_gpu(queue);

    // Timed
    const t0 = std.time.nanoTimestamp();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return 0;
        var tensors = [_:null]?*anyopaque{ buf_x, buf_y, buf_scale };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_normalization(mfa_ctx, params, batch, @ptrCast(&tensors), &offsets);
        mfa.ccv_nnc_finish_command_batch(batch);
    }
    metal_sync_gpu(queue);
    const t1 = std.time.nanoTimestamp();

    const elapsed_ns: u64 = @intCast(t1 - t0);
    const elapsed_s: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;
    // Bytes touched per iter: read X + write Y + read scale (scale is
    // small and reused in threadgroup memory, so the X+Y reads/writes
    // dominate at large S).
    const bytes_per_iter: f64 = @as(f64, @floatFromInt(bytes_x + bytes_y + bytes_scale));
    const total_bytes: f64 = bytes_per_iter * @as(f64, @floatFromInt(iters));
    const gbps: f64 = total_bytes / elapsed_s / 1e9;
    p.gb_per_s_out.* = @floatCast(gbps);

    return elapsed_ns;
}

pub const kernel: vt.Kernel = .{
    .name = "mfa_rms_norm_bench",
    .backend = .mfa,
    .op = .rms_norm,
    .run = run,
};
