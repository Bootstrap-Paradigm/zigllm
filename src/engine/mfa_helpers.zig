// mfa_helpers.zig — Slice-based helpers over mfa_ops for engine / DiT paths.
//
// mfa_ops.zig exposes MTLBuffer-level encoders (ctx, queue, *anyopaque buffers).
// Callers like dit.zig work with Zig `[]f16` slices and want a one-shot
// "apply MFA LayerNorm to this slice, give me the result" API.
//
// This module owns the plumbing:
//   CPU slice → MTLBuffer shared-storage → MFA encode → GPU sync → readback.
//
// Scope note on T2: this is the HELPER surface that makes substituting
// CPU LayerNorm (dit.layerNorm) with GPU LayerNorm (this module) a one-line
// change at the call site. Full substitution inside llama_decode requires
// the cb_eval interception path — separate work.

const std = @import("std");
const mfa_ops = @import("mfa_ops.zig");

// Metal device helpers from shims/metal_device_probe.m
extern "c" fn metal_copy_default_device() ?*anyopaque;
extern "c" fn metal_new_command_queue(device: *anyopaque) ?*anyopaque;
extern "c" fn metal_release(o: *anyopaque) void;
extern "c" fn metal_wait_for_all(queue: *anyopaque) void;
extern "c" fn metal_new_buffer_shared(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_buffer_write_u16(buffer: *anyopaque, src: [*]const u16, n: u32) c_int;
extern "c" fn metal_buffer_zero_u16(buffer: *anyopaque, n: u32) c_int;
extern "c" fn metal_buffer_read_u16(buffer: *anyopaque, dst: [*]u16, n: u32) c_int;

// MFA context
extern "c" fn ccv_nnc_init_mfa_context(device: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_deinit_mfa_context(ctx: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_context_supported(ctx: *anyopaque) u8;

pub const MetalMfaSession = struct {
    device: *anyopaque,
    queue: *anyopaque,
    ctx: *anyopaque,

    pub fn init() !MetalMfaSession {
        const device = metal_copy_default_device() orelse return error.NoMetalDevice;
        errdefer metal_release(device);
        const queue = metal_new_command_queue(device) orelse return error.NoCommandQueue;
        errdefer metal_release(queue);
        const ctx = ccv_nnc_init_mfa_context(device) orelse return error.MfaInitFailed;
        errdefer ccv_nnc_deinit_mfa_context(ctx);
        if (ccv_nnc_mfa_context_supported(ctx) == 0) return error.MfaUnsupported;
        return .{ .device = device, .queue = queue, .ctx = ctx };
    }

    pub fn deinit(self: *MetalMfaSession) void {
        ccv_nnc_deinit_mfa_context(self.ctx);
        metal_release(self.queue);
        metal_release(self.device);
    }
};

pub const LayerNormSliceArgs = struct {
    session: *const MetalMfaSession,
    input: []const u16, // f16 bits
    output: []u16, // f16 bits; must be same length as input
    /// Optional. If null + kind == .rms_norm, affine is disabled (3-tensor
    /// layout). LayerNorm always requires scale (+bias) because MFA's 4-tensor
    /// no-affine LayerNorm path still needs saved_mean+saved_inv_std slots
    /// and no scale.
    scale: ?[]const u16 = null, // [hidden_dim]
    bias: ?[]const u16 = null, // [hidden_dim] — required when scale is non-null for LayerNorm
    hidden_dim: u32,
    n_tokens: u32, // must satisfy input.len == n_tokens * hidden_dim
    epsilon: f32 = 1e-5,
    kind: mfa_ops.NormKind = .layer_norm,
};

/// One-shot LayerNorm over a CPU `[]u16` slice (fp16 bit pattern) via MFA.
/// Performs allocate → copy-in → encode → GPU sync → copy-out in one call.
/// For large tensors used in a loop, prefer the raw `mfa_ops.encodeNormalization`
/// path with cached MTLBuffers to avoid per-call allocation.
pub fn layerNormSlice(args: LayerNormSliceArgs) !void {
    const expected_len = @as(usize, args.n_tokens) * args.hidden_dim;
    if (args.input.len != expected_len or args.output.len != expected_len) {
        return error.SizeMismatch;
    }
    if (args.scale) |s| if (s.len != args.hidden_dim) return error.ScaleSizeMismatch;
    if (args.bias) |b| if (b.len != args.hidden_dim) return error.BiasSizeMismatch;

    const hidden_bytes: u64 = @as(u64, expected_len) * 2;
    const chan_bytes: u64 = @as(u64, args.hidden_dim) * 2;
    const stat_bytes: u64 = @as(u64, args.n_tokens) * 2; // one f16 per token

    const in_buf = metal_new_buffer_shared(args.session.device, hidden_bytes) orelse return error.BufferAllocFailed;
    defer metal_release(in_buf);
    const out_buf = metal_new_buffer_shared(args.session.device, hidden_bytes) orelse return error.BufferAllocFailed;
    defer metal_release(out_buf);
    const saved_mean = metal_new_buffer_shared(args.session.device, stat_bytes) orelse return error.BufferAllocFailed;
    defer metal_release(saved_mean);
    // saved_inv_std only needed for LayerNorm (4+-tensor layouts).
    const saved_rstd_opt: ?*anyopaque = if (args.kind != .rms_norm)
        (metal_new_buffer_shared(args.session.device, stat_bytes) orelse return error.BufferAllocFailed)
    else
        null;
    defer if (saved_rstd_opt) |p| metal_release(p);

    // Scale + bias are optional. RMSNorm supports 3-tensor (no affine) path;
    // LayerNorm affine path needs both.
    const scale_buf_opt: ?*anyopaque = if (args.scale != null)
        (metal_new_buffer_shared(args.session.device, chan_bytes) orelse return error.BufferAllocFailed)
    else
        null;
    defer if (scale_buf_opt) |p| metal_release(p);

    const bias_buf_opt: ?*anyopaque = if (args.scale != null and args.kind != .rms_norm)
        (metal_new_buffer_shared(args.session.device, chan_bytes) orelse return error.BufferAllocFailed)
    else
        null;
    defer if (bias_buf_opt) |p| metal_release(p);

    _ = metal_buffer_write_u16(in_buf, args.input.ptr, @intCast(expected_len));
    if (args.scale) |s| {
        _ = metal_buffer_write_u16(scale_buf_opt.?, s.ptr, args.hidden_dim);
    }
    if (bias_buf_opt) |bb| {
        if (args.bias) |b| {
            _ = metal_buffer_write_u16(bb, b.ptr, args.hidden_dim);
        } else {
            _ = metal_buffer_zero_u16(bb, args.hidden_dim);
        }
    }
    _ = metal_buffer_zero_u16(out_buf, @intCast(expected_len));
    _ = metal_buffer_zero_u16(saved_mean, args.n_tokens);
    if (saved_rstd_opt) |p| _ = metal_buffer_zero_u16(p, args.n_tokens);

    try mfa_ops.encodeNormalization(.{
        .ctx = args.session.ctx,
        .queue = args.session.queue,
        .input = in_buf,
        .output = out_buf,
        .saved_stat = saved_mean,
        .saved_inv_std = saved_rstd_opt,
        .scale = scale_buf_opt,
        .bias = bias_buf_opt,
        .channel_count = args.hidden_dim,
        .sequence_count = args.n_tokens,
        .epsilon = args.epsilon,
        .kind = args.kind,
        .data_type = .f16,
    });
    metal_wait_for_all(args.session.queue);

    _ = metal_buffer_read_u16(out_buf, args.output.ptr, @intCast(expected_len));
}

// ============================================================================
// Tests — `zig test` can't create Metal devices under Claude-Code bash (per
// reference_metal_sandbox_gotcha). Tests here are compile-shape checks; live
// GPU numerical parity is in src/tools/mfa_norm_parity.zig.
// ============================================================================

test "LayerNormSliceArgs: compile-shape sanity" {
    const args = LayerNormSliceArgs{
        .session = undefined,
        .input = &[_]u16{},
        .output = &[_]u16{},
        .scale = &[_]u16{},
        .hidden_dim = 1024,
        .n_tokens = 128,
    };
    try std.testing.expectEqual(@as(u32, 1024), args.hidden_dim);
    try std.testing.expectEqual(@as(f32, 1e-5), args.epsilon);
}
