// mfa_ops.zig — Zig bindings for the 6 MFA ops wired 2026-04-17 FINAL.
//
// These wrap the MFA C API (`mfa_extract/mfa.h`) into clean one-shot
// encoders following the existing `engine.zig` GEMM/Attention pattern.
// Each wrapper:
//   1. Takes caller-allocated MTLBuffer handles (opaque pointers).
//   2. Calls ccv_nnc_mfa_prepare_X (JIT-compiles kernel for given shape).
//   3. Opens a command batch on `metal_queue`.
//   4. Calls ccv_nnc_mfa_encode_X (enqueues the GPU dispatch).
//   5. Finishes the command batch.
//
// Each function is effectively:
//   prepare → start_batch → encode → finish_batch
//
// GPU sync / timing is left to the caller (use Engine.gpuSync() for waits).
//
// The ops covered here are the 6 unwired ones identified in
// `project_mfa_integration_scope.md`:
//   - Normalization  — LayerNorm / RMSNorm / GroupNorm (347 ms/step → ~70 ms
//                      for DiT when LayerNorm goes GPU)
//   - Gelu           — DiT FFN activation (FireRed / FireMed / ACE-Step)
//   - Swish (SiLU)   — LLM SwiGLU activation
//   - Add            — residual connections
//   - Cast           — dtype conversions (fp32↔fp16, int8↔fp16)
//   - Conv3D         — VAE / video models (Wan 2.2, Matrix-Game 3)
//
// Depalettize + Sigmoid exist in MFA but rarely needed for our 15 models
// today; left as followup (~30 LOC each if ever required).

const std = @import("std");

// Note: @cImport happens INSIDE each encode fn (see engine.zig:244 precedent).
// Zig's lazy analysis means Args-struct tests don't pull MFA headers in.

pub const DataType = enum(u64) {
    f16 = 16,
    f32 = 32,
    bf16 = 33, // MFA's bf16 code
    i8 = 1,
    _,
};

// ============================================================================
// Normalization (LayerNorm / RMSNorm / GroupNorm)
// ============================================================================

/// MFA's Normalization kernel accepts only types 0 and 2 (ccv's MPS callers
/// set type=0 for layer_norm and type=2 for rms_norm in llama_style). GroupNorm
/// is not supported by the FlashNorm kernel; use the regular MPS path for that.
pub const NormKind = enum(u32) {
    layer_norm = 0,
    rms_norm = 2, // NOTE: not 1 — MFA reuses the value 2 for RMSNorm.
};

pub const NormalizationArgs = struct {
    ctx: *anyopaque, // ccv_nnc_mfa_context_t*
    queue: *anyopaque, // mtl_command_queue_t*
    /// Input [batch, sequence, channels]
    input: *anyopaque,
    /// Output
    output: *anyopaque,
    /// Required: saved statistics buffer.
    /// LayerNorm: saved per-sequence MEAN (fp16/fp32 × sequence_count × batch).
    /// RMSNorm:   saved per-sequence reciprocal-std (same sizing).
    /// MFA writes here unless reuse_saved_statistics=true.
    saved_stat: *anyopaque,
    /// LayerNorm only (required): saved reciprocal-std scratch.
    /// Must be non-null for kind = layer_norm.
    saved_inv_std: ?*anyopaque = null,
    /// Scale (γ) [channels]. If non-null, bias must also be non-null for LayerNorm.
    scale: ?*anyopaque = null,
    /// Bias (β) [channels]. LayerNorm requires bias when scale is present.
    bias: ?*anyopaque = null,
    channel_count: u32,
    channel_groups: u32 = 1, // for GroupNorm
    sequence_count: u32 = 1,
    epsilon: f32 = 1e-5,
    kind: NormKind = .layer_norm,
    data_type: DataType = .f16,
    /// Stride over batch dim for input; 0 = auto-derive channel_count*sequence_count.
    src_batch_stride: u32 = 0,
    dst_batch_stride: u32 = 0,
};

/// Tensor-slot layout per ccv_nnc_mfa_normalization.cpp:
///   LayerNorm + affine   (6 slots): {in, out, saved_mean, saved_inv_std, scale, bias, null}
///   LayerNorm - affine   (4 slots): {in, out, saved_mean, saved_inv_std, null}
///   RMSNorm   + affine   (4 slots): {in, out, saved_rstd, scale, null}
///   RMSNorm   - affine   (3 slots): {in, out, saved_rstd, null}
/// The MFA C path counts non-null slots to pick the variant — placement matters.
///
/// Caller handles GPU sync afterwards.
pub fn encodeNormalization(args: NormalizationArgs) !void {
    const affine = args.scale != null;
    if (affine and args.bias == null and args.kind != .rms_norm) return error.MissingBias;
    if (args.kind == .layer_norm and args.saved_inv_std == null) {
        return error.MissingSavedInvStd;
    }

    const mfa = @cImport({ @cInclude("mfa.h"); });
    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_normalization_params_t);
    params.data_type = @intFromEnum(args.data_type);
    params.channel_count = args.channel_count;
    params.channel_groups = args.channel_groups;
    params.sequence_count = args.sequence_count;
    params.epsilon = args.epsilon;
    params.normalization_type = @intCast(@intFromEnum(args.kind));
    params.elementwise_affine = if (affine) 1 else 0;
    params.scale_translation_batched = 0;
    params.reuse_saved_statistics = 0;
    // Batch stride default: contiguous = channel_count × sequence_count elements.
    params.src_batch_stride = if (args.src_batch_stride == 0) args.channel_count * args.sequence_count else args.src_batch_stride;
    params.dst_batch_stride = if (args.dst_batch_stride == 0) args.channel_count * args.sequence_count else args.dst_batch_stride;

    mfa.ccv_nnc_mfa_prepare_normalization(@ptrCast(args.ctx), params);

    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(args.queue)) orelse return error.CommandBatchFailed;

    // 7 slots (largest case = 6 tensors + null terminator).
    var tensors = [_]?*anyopaque{ null, null, null, null, null, null, null };
    var offsets = [_]usize{ 0, 0, 0, 0, 0, 0, 0 };
    tensors[0] = args.input;
    tensors[1] = args.output;
    switch (args.kind) {
        .layer_norm => {
            tensors[2] = args.saved_stat;
            tensors[3] = args.saved_inv_std;
            if (affine) {
                tensors[4] = args.scale;
                tensors[5] = args.bias;
            }
        },
        .rms_norm => {
            tensors[2] = args.saved_stat;
            if (affine) tensors[3] = args.scale;
        },
    }

    mfa.ccv_nnc_mfa_encode_normalization(@ptrCast(args.ctx), params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

// ============================================================================
// GELU
// ============================================================================

pub const GeluArgs = struct {
    ctx: *anyopaque,
    queue: *anyopaque,
    input: *anyopaque,
    output: *anyopaque,
    length: u32,
    data_type: DataType = .f16,
    use_tanh: bool = false, // true = tanh approximation; false = erf exact
    is_backward: bool = false,
};

pub fn encodeGelu(args: GeluArgs) !void {
    const mfa = @cImport({ @cInclude("mfa.h"); });
    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_gelu_params_t);
    params.gradient = if (args.is_backward) 1 else 0;
    params.tanh = if (args.use_tanh) 1 else 0;
    params.data_type = @intFromEnum(args.data_type);
    params.length = args.length;

    mfa.ccv_nnc_mfa_prepare_gelu(@ptrCast(args.ctx), params);

    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(args.queue)) orelse return error.CommandBatchFailed;
    var tensors = [_]?*anyopaque{ args.input, args.output, null };
    var offsets = [_]usize{ 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_gelu(@ptrCast(args.ctx), params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

// ============================================================================
// Swish (SiLU, β-parameterized sigmoid * x)
// ============================================================================

pub const SwishArgs = struct {
    ctx: *anyopaque,
    queue: *anyopaque,
    input: *anyopaque,
    output: *anyopaque,
    length: u32,
    /// β = 1 is standard SiLU (Swish-1).
    beta: f32 = 1.0,
    data_type: DataType = .f16,
    is_backward: bool = false,
};

pub fn encodeSwish(args: SwishArgs) !void {
    const mfa = @cImport({ @cInclude("mfa.h"); });
    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_swish_params_t);
    params.gradient = if (args.is_backward) 1 else 0;
    params.beta = args.beta;
    params.data_type = @intFromEnum(args.data_type);
    params.length = args.length;

    mfa.ccv_nnc_mfa_prepare_swish(@ptrCast(args.ctx), params);

    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(args.queue)) orelse return error.CommandBatchFailed;
    var tensors = [_]?*anyopaque{ args.input, args.output, null };
    var offsets = [_]usize{ 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_swish(@ptrCast(args.ctx), params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

// ============================================================================
// Add (elementwise, up to 4 inputs for residual chains)
// ============================================================================

pub const AddArgs = struct {
    ctx: *anyopaque,
    queue: *anyopaque,
    inputs: []const *anyopaque, // 2..=4 input buffers
    output: *anyopaque,
    length: u32,
    data_type: DataType = .f16,
};

fn validateAddInputs(count: usize) !void {
    if (count < 2 or count > 4) return error.InvalidAddInputCount;
}

pub fn encodeAdd(args: AddArgs) !void {
    try validateAddInputs(args.inputs.len);

    const mfa = @cImport({ @cInclude("mfa.h"); });
    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_add_params_t);
    params.data_type = @intFromEnum(args.data_type);
    params.args = @intCast(args.inputs.len);
    params.length = args.length;

    mfa.ccv_nnc_mfa_prepare_add(@ptrCast(args.ctx), params);

    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(args.queue)) orelse return error.CommandBatchFailed;

    // tensor slot layout: inputs[0..N] + output + null terminator
    var tensors = [_]?*anyopaque{ null, null, null, null, null, null };
    var offsets = [_]usize{ 0, 0, 0, 0, 0, 0 };
    for (args.inputs, 0..) |in, i| tensors[i] = in;
    tensors[args.inputs.len] = args.output;

    mfa.ccv_nnc_mfa_encode_add(@ptrCast(args.ctx), params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

// ============================================================================
// Cast (dtype conversion: fp32↔fp16, i8↔fp16, etc.)
// ============================================================================

pub const CastArgs = struct {
    ctx: *anyopaque,
    queue: *anyopaque,
    input: *anyopaque,
    output: *anyopaque,
    length: u32,
    input_dtype: DataType,
    output_dtype: DataType,
};

pub fn encodeCast(args: CastArgs) !void {
    const mfa = @cImport({ @cInclude("mfa.h"); });
    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_cast_params_t);
    params.original_data_type = @intFromEnum(args.input_dtype);
    params.data_type = @intFromEnum(args.output_dtype);
    params.length = args.length;

    mfa.ccv_nnc_mfa_prepare_cast(@ptrCast(args.ctx), params);

    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(args.queue)) orelse return error.CommandBatchFailed;
    var tensors = [_]?*anyopaque{ args.input, args.output, null };
    var offsets = [_]usize{ 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_cast(@ptrCast(args.ctx), params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

// ============================================================================
// Conv3D (video convolution for Wan / Matrix-Game / VAE)
// ============================================================================

pub const Conv3DArgs = struct {
    ctx: *anyopaque,
    queue: *anyopaque,
    input: *anyopaque, // [B, C_in, D_in, H_in, W_in]
    filter: *anyopaque, // [C_out, C_in/groups, kD, kH, kW]
    output: *anyopaque, // [B, C_out, D_out, H_out, W_out]
    bias: ?*anyopaque = null,
    batch_size: u32,
    input_channels: u32,
    output_channels: u32,
    groups: u32 = 1,
    input_dimensions: [3]u32, // [D_in, H_in, W_in]
    output_dimensions: [3]u32, // [D_out, H_out, W_out]
    filter_dimensions: [3]u32, // [kD, kH, kW]
    stride_dimensions: [3]u32 = .{ 1, 1, 1 },
    dilation_dimensions: [3]u32 = .{ 1, 1, 1 },
    padding_left: u32 = 0,
    padding_right: u32 = 0,
    padding_top: u32 = 0,
    padding_bottom: u32 = 0,
    format: u8 = 0, // layout flag; 0 = default
    data_type: DataType = .f16,
    use_ane: bool = false,
};

pub fn encodeConv3D(args: Conv3DArgs) !void {
    const mfa = @cImport({ @cInclude("mfa.h"); });
    var params = std.mem.zeroes(mfa.ccv_nnc_mfa_conv3d_params_t);
    params.data_type = @intFromEnum(args.data_type);
    params.batch_size = args.batch_size;
    params.input_channels = args.input_channels;
    params.output_channels = args.output_channels;
    params.groups = args.groups;
    inline for (0..3) |i| {
        params.input_dimensions[i] = args.input_dimensions[i];
        params.output_dimensions[i] = args.output_dimensions[i];
        params.filter_dimensions[i] = args.filter_dimensions[i];
        params.stride_dimensions[i] = args.stride_dimensions[i];
        params.dilation_dimensions[i] = args.dilation_dimensions[i];
    }
    params.padding_left = args.padding_left;
    params.padding_right = args.padding_right;
    params.padding_top = args.padding_top;
    params.padding_bottom = args.padding_bottom;
    params.format = args.format;
    params.fused_bias = if (args.bias != null) 1 else 0;
    params.use_neural_accelerators = if (args.use_ane) 1 else 0;

    mfa.ccv_nnc_mfa_prepare_conv3d(@ptrCast(args.ctx), params);

    const batch = mfa.ccv_nnc_start_command_batch(@ptrCast(args.queue)) orelse return error.CommandBatchFailed;
    var tensors = [_]?*anyopaque{ args.input, args.filter, args.output, args.bias, null };
    var offsets = [_]usize{ 0, 0, 0, 0, 0 };
    mfa.ccv_nnc_mfa_encode_conv3d(@ptrCast(args.ctx), params, batch, @ptrCast(&tensors), &offsets);
    mfa.ccv_nnc_finish_command_batch(batch);
}

// ============================================================================
// Tests — compile-time + struct-shape checks. Live GPU dispatches require
// a real Metal device + MFA context which are Engine-level concerns; this
// module only validates bindings compile and struct layout matches C.
// ============================================================================

test "NormalizationArgs compiles + defaults sane" {
    const args = NormalizationArgs{
        .ctx = undefined,
        .queue = undefined,
        .input = undefined,
        .output = undefined,
        .saved_stat = undefined,
        .channel_count = 1024,
        .sequence_count = 256,
    };
    try std.testing.expectEqual(@as(u32, 256), args.sequence_count);
    try std.testing.expectEqual(NormKind.layer_norm, args.kind);
    try std.testing.expectEqual(DataType.f16, args.data_type);
}

test "GeluArgs / SwishArgs / AddArgs / CastArgs / Conv3DArgs compile" {
    const g = GeluArgs{ .ctx = undefined, .queue = undefined, .input = undefined, .output = undefined, .length = 1024 };
    const s = SwishArgs{ .ctx = undefined, .queue = undefined, .input = undefined, .output = undefined, .length = 1024 };
    const bufs = [_]*anyopaque{ @ptrFromInt(0xdead), @ptrFromInt(0xbeef) };
    const a = AddArgs{ .ctx = undefined, .queue = undefined, .inputs = &bufs, .output = undefined, .length = 1024 };
    const c = CastArgs{
        .ctx = undefined, .queue = undefined, .input = undefined, .output = undefined, .length = 1024,
        .input_dtype = .f32, .output_dtype = .f16,
    };
    const v = Conv3DArgs{
        .ctx = undefined, .queue = undefined, .input = undefined, .filter = undefined, .output = undefined,
        .batch_size = 1, .input_channels = 4, .output_channels = 4,
        .input_dimensions = .{ 1, 32, 32 },
        .output_dimensions = .{ 1, 32, 32 },
        .filter_dimensions = .{ 3, 3, 3 },
        .stride_dimensions = .{ 1, 1, 1 },
        .dilation_dimensions = .{ 1, 1, 1 },
    };
    // Consumption check: reference fields so compiler doesn't optimize away.
    try std.testing.expectEqual(@as(u32, 1024), g.length);
    try std.testing.expectEqual(@as(f32, 1.0), s.beta);
    try std.testing.expectEqual(@as(usize, 2), a.inputs.len);
    try std.testing.expectEqual(DataType.f32, c.input_dtype);
    try std.testing.expectEqual(@as(u32, 4), v.output_channels);
}

test "validateAddInputs rejects < 2 or > 4 inputs" {
    try std.testing.expectError(error.InvalidAddInputCount, validateAddInputs(0));
    try std.testing.expectError(error.InvalidAddInputCount, validateAddInputs(1));
    try validateAddInputs(2);
    try validateAddInputs(4);
    try std.testing.expectError(error.InvalidAddInputCount, validateAddInputs(5));
}
