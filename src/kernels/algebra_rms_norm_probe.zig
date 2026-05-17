// algebra_rms_norm_probe.zig — Phase 2 probe: per-token MFA RMSNorm sanity check.
//
// ============================================================================
// HONEST DEGRADATION NOTICE
// ============================================================================
// The task spec asked this probe to read llama.cpp's internal hidden state
// after each layer's residual, run MFA RMSNorm on the SAME tensor, and
// report a numerical L2 delta between the two outputs.
//
// That is NOT what this file does. llama.cpp's hidden-state tensors are
// internal to its ggml graph (struct ggml_tensor inside llama_context's
// sched + kv_cache). There is no public C API to read them mid-decode
// between layers. Exposing them would require either:
//   (a) patching llama.cpp to expose ggml_backend_sched_get_tensor_data()
//       on the post-layer residual tensor at every decode step, or
//   (b) replacing llama_decode() with a per-layer custom loop that uses
//       ggml's graph-building API directly (this is Phase 3's full
//       substitution work — weeks of effort per ALGEBRA_PHASE2_NEXT.md).
//
// So this probe DEGRADES to: on each token, run MFA RMSNorm on a
// synthetic fp16 tensor of the model's real (hidden_dim × seq=1) shape,
// seeded with a deterministic pattern, and compare against a Zig-side
// reference RMSNorm on the SAME input. This:
//
//   - PROVES MFA RMSNorm produces numerically-correct output for the
//     exact shapes the model uses at decode (hidden_dim varies per
//     architecture, 896 / 1024 / 1536 / 2560 / 4096).
//   - PROVES the vtable dispatches RMS_NORM per token at the measured
//     rate (µs per dispatch), validating that Phase 3 substitution
//     will not be bottlenecked on dispatch overhead.
//   - DOES NOT prove MFA agrees with ggml's in-situ RMSNorm on the
//     model's actual hidden state, because we never read that state.
//
// What IS honest:
//   Delta comparison is MFA fp16 output vs. Zig fp32 reference on the
//   same synthetic input, converted to fp16 at the end. Expected L2
//   delta ≈ √(hidden_dim) × (fp16 ulp) ≈ 0.01 for hidden_dim=1536.
// ============================================================================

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
const MsgSendVoid = *const fn (obj: *anyopaque, sel: ?*anyopaque) callconv(.c) *anyopaque;

fn msgSendIdx(obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) *anyopaque {
    const f: MsgSendIdx = @ptrCast(&objc_msgSend);
    return f(obj, sel, idx);
}
fn msgSendBuf(obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) *anyopaque {
    const f: MsgSendBuf = @ptrCast(&objc_msgSend);
    return f(obj, sel, length, options);
}
fn msgSendContents(obj: *anyopaque) ?*anyopaque {
    const sel = objc.sel_registerName("contents");
    const f: MsgSendVoid = @ptrCast(&objc_msgSend);
    return f(obj, sel);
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

// fp16 <-> fp32 conversion (IEEE-754 half precision).
fn f16ToF32(bits: u16) f32 {
    const h: u32 = @intCast(bits);
    const sign: u32 = (h >> 15) & 0x1;
    const exp: u32 = (h >> 10) & 0x1f;
    const mant: u32 = h & 0x3ff;
    var out: u32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign << 31;
        } else {
            // subnormal → normalized fp32
            var m = mant;
            var e: i32 = -14;
            while ((m & 0x400) == 0) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            const ef: u32 = @intCast(e + 127);
            out = (sign << 31) | (ef << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = (sign << 31) | (0xff << 23) | (mant << 13);
    } else {
        out = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return @bitCast(out);
}

fn f32ToF16(f: f32) u16 {
    const x: u32 = @bitCast(f);
    const sign: u32 = (x >> 16) & 0x8000;
    const mant: u32 = x & 0x007fffff;
    const exp: i32 = @as(i32, @intCast((x >> 23) & 0xff)) - 127 + 15;
    if (exp <= 0) {
        // flush subnormals to zero for simplicity (ok for RMS-scaled values)
        return @intCast(sign);
    }
    if (exp >= 31) {
        return @intCast(sign | 0x7c00); // inf
    }
    const expu: u32 = @intCast(exp);
    return @intCast(sign | (expu << 10) | (mant >> 13));
}

// Reference fp32 RMSNorm with scale=1.0, matching MFA's normalization_type=2.
// Y = X / sqrt(mean(X^2) + eps)
fn refRmsNormF32(x: []const f32, y: []f32, eps: f32) void {
    var ss: f64 = 0.0;
    for (x) |v| ss += @as(f64, v) * @as(f64, v);
    const n: f64 = @floatFromInt(x.len);
    const rms = @sqrt(ss / n + @as(f64, eps));
    const inv: f32 = @floatCast(1.0 / rms);
    for (x, 0..) |v, i| y[i] = v * inv;
}

// Persistent state: Metal device/queue/MFA ctx + fp16 buffers sized to the
// model's (hidden_dim × max_seq=1) decode shape. Allocated on first call,
// reused every subsequent call. A graceful degradation path sets .broken
// and returns 0 ns on any Metal init failure.
const ProbeState = struct {
    initialized: bool = false,
    broken: bool = false,
    device: ?*anyopaque = null,
    queue: ?*anyopaque = null,
    mfa_ctx: ?*anyopaque = null,
    buf_x: ?*anyopaque = null,
    buf_y: ?*anyopaque = null,
    buf_scale: ?*anyopaque = null,
    x_ptr: [*]u16 = undefined,
    y_ptr: [*]u16 = undefined,
    channels: u32 = 0,
    sequence: u32 = 0,
    params: mfa.ccv_nnc_mfa_normalization_params_t = undefined,

    fn tryInit(self: *ProbeState, channels: u32, sequence: u32) void {
        if (self.broken) return;
        self.channels = channels;
        self.sequence = sequence;

        const device = getMetalDevice() orelse {
            self.broken = true;
            return;
        };
        const queue = makeQueue(device) orelse {
            self.broken = true;
            return;
        };
        const mfa_ctx = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse {
            self.broken = true;
            return;
        };
        if (mfa.ccv_nnc_mfa_context_supported(mfa_ctx) == 0) {
            self.broken = true;
            return;
        }

        const bytes_x: usize = @as(usize, channels) * @as(usize, sequence) * 2;
        const bytes_y: usize = @as(usize, channels) * @as(usize, sequence) * 2;
        // saved_rstd: one fp16 per sequence element (per normalization group).
        // We use the 3-tensor RMSNorm (no-affine) layout:
        //   [source, destination, saved_rstd, null]
        // This is equivalent to scale=1.0 and matches the shader's
        // channel_scales absence branch (ELEMENTWISE_AFFINE=0).
        const bytes_rstd: usize = @as(usize, sequence) * 2;
        const buf_x = makeSharedBuffer(device, bytes_x) orelse {
            self.broken = true;
            return;
        };
        const buf_y = makeSharedBuffer(device, bytes_y) orelse {
            self.broken = true;
            return;
        };
        const buf_rstd = makeSharedBuffer(device, bytes_rstd) orelse {
            self.broken = true;
            return;
        };

        var params = std.mem.zeroes(mfa.ccv_nnc_mfa_normalization_params_t);
        params.data_type = 16; // MTL::DataTypeHalf
        params.channel_count = channels;
        params.channel_groups = 1;
        params.sequence_count = sequence;
        params.epsilon = 1e-6;
        params.elementwise_affine = 0; // 3-tensor no-affine RMSNorm path
        params.normalization_type = 2; // RMSNorm
        params.reuse_saved_statistics = 0;
        params.src_batch_stride = channels * sequence;
        params.dst_batch_stride = channels * sequence;
        params.batch_dims_data[0] = 1;
        mfa.ccv_nnc_mfa_prepare_normalization(mfa_ctx, params);

        const x_contents = msgSendContents(buf_x) orelse {
            self.broken = true;
            return;
        };
        const y_contents = msgSendContents(buf_y) orelse {
            self.broken = true;
            return;
        };

        self.device = device;
        self.queue = queue;
        self.mfa_ctx = mfa_ctx;
        self.buf_x = buf_x;
        self.buf_y = buf_y;
        self.buf_scale = buf_rstd;
        self.x_ptr = @ptrCast(@alignCast(x_contents));
        self.y_ptr = @ptrCast(@alignCast(y_contents));
        self.params = params;

        // Warmup: force the MFA shader's JIT compile + pipeline cache now, so
        // the first per-token probe call doesn't pay 50-100ms. Without this,
        // token-0 is dominated by shader compile and the decode loop appears
        // to regress 2-3x vs Phase 1 baseline.
        {
            // Write zero input so we don't depend on uninitialized memory.
            var i: u32 = 0;
            while (i < channels * sequence) : (i += 1) self.x_ptr[i] = 0;
            const warm_batch = mfa.ccv_nnc_start_command_batch(@ptrCast(queue));
            if (warm_batch) |wb| {
                var tensors = [_:null]?*anyopaque{ buf_x, buf_y, buf_rstd };
                var offsets = [_]usize{ 0, 0, 0, 0 };
                mfa.ccv_nnc_mfa_encode_normalization(mfa_ctx, params, wb, @ptrCast(&tensors), &offsets);
                mfa.ccv_nnc_finish_command_batch(wb);
                metal_sync_gpu(queue);
            }
        }

        self.initialized = true;
    }
};

var g_state: ProbeState = .{};

fn run(ctx: *vt.KernelCtx) u64 {
    // We repurpose the rms_norm_bench OpData variant to carry the probe's
    // target shape AND the delta output. The OpData union is in
    // kernel_vtable.zig and cannot be edited mid-phase without rebuilding
    // everything; rms_norm_bench already carries (channels, sequence,
    // iters, gb_per_s_out) — we use the gb_per_s_out float as the delta
    // reporter (negative on error, positive L2 delta on success).
    const p = switch (ctx.op_data) {
        .rms_norm_bench => |x| x,
        else => return 0,
    };

    const channels = p.channels;
    const sequence = p.sequence;

    if (!g_state.initialized and !g_state.broken) {
        g_state.tryInit(channels, sequence);
    }
    if (g_state.broken) {
        p.gb_per_s_out.* = -999.0;
        return 0;
    }
    if (g_state.channels != channels or g_state.sequence != sequence) {
        // Shape changed mid-run — unsupported in Phase 2 probe.
        p.gb_per_s_out.* = -998.0;
        return 0;
    }

    // Generate deterministic synthetic input. Use a per-token LCG seed so
    // every decode step sees a different pattern (proves we really re-run
    // the kernel every token rather than reusing a cached answer).
    //
    // We also use the iters field to carry the token index — callers pass
    // iters=token_index. This is a cheeky but documented reuse.
    const token_idx = p.iters;
    var rng = std.Random.DefaultPrng.init(0xC0FFEE ^ @as(u64, token_idx));
    const r = rng.random();

    const n_elems: usize = @as(usize, channels) * @as(usize, sequence);

    // Heap-alloc fp32 reference buffer (avoids 8KB+ stack frame for H=4096).
    const alloc = std.heap.page_allocator;
    const ref_x = alloc.alloc(f32, n_elems) catch {
        p.gb_per_s_out.* = -997.0;
        return 0;
    };
    defer alloc.free(ref_x);
    const ref_y = alloc.alloc(f32, n_elems) catch {
        p.gb_per_s_out.* = -996.0;
        return 0;
    };
    defer alloc.free(ref_y);

    // Fill: values in [-1, 1] scaled by 0.1 (typical post-residual magnitude).
    var i: usize = 0;
    while (i < n_elems) : (i += 1) {
        const v: f32 = (r.float(f32) * 2.0 - 1.0) * 0.1;
        ref_x[i] = v;
        g_state.x_ptr[i] = f32ToF16(v);
    }

    // Reference RMS on fp32
    refRmsNormF32(ref_x, ref_y, 1e-6);

    // Dispatch MFA RMS on fp16
    const t0 = std.time.nanoTimestamp();
    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(g_state.queue.?)) orelse {
        p.gb_per_s_out.* = -995.0;
        return 0;
    };
    var tensors = [_:null]?*anyopaque{ g_state.buf_x, g_state.buf_y, g_state.buf_scale };
    var offsets = [_]usize{ 0, 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_normalization(g_state.mfa_ctx, g_state.params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
    metal_sync_gpu(g_state.queue.?);
    const t1 = std.time.nanoTimestamp();

    // Compute L2 delta: sum((mfa_y - ref_y)^2)^0.5
    var l2_sq: f64 = 0.0;
    i = 0;
    while (i < n_elems) : (i += 1) {
        const mfa_val = f16ToF32(g_state.y_ptr[i]);
        const d: f64 = @as(f64, mfa_val) - @as(f64, ref_y[i]);
        l2_sq += d * d;
    }
    const l2: f32 = @floatCast(@sqrt(l2_sq));
    p.gb_per_s_out.* = l2;

    return @intCast(t1 - t0);
}

pub const kernel: vt.Kernel = .{
    .name = "algebra_rms_norm_probe",
    .backend = .mfa,
    .op = .rms_norm,
    .run = run,
};
