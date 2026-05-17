// validator_layernorm_zc.zig — Zero-copy cb_eval substitute for MFA LayerNorm
// (GGML_OP_NORM), sister to validator_zc.zig (GGML_OP_RMS_NORM).
//
// Why a separate file (mirrors validator_zc.zig's rationale): LayerNorm has
// a meaningfully different MFA tensor-slot layout and requires an extra
// saved_inv_std scratch buffer. Rather than branch inside validator_zc.zig
// (which is stable and tested) we keep these as parallel validators and
// expose a combined dispatcher (`cbEvalNormAnyZC` in this file) that routes
// by op kind.
//
//   validator_zc           → GGML_OP_RMS_NORM (llama / Qwen / Gemma / ...)
//   validator_layernorm_zc → GGML_OP_NORM     (BGE-M3 / XLM-RoBERTa / BERT)
//
// GGML_OP_NORM in ggml.h is JUST the normalize step — scale (γ) + bias (β)
// are applied as a SEPARATE mul + add op downstream. So for the substitute
// path here we ALWAYS pass scale=null bias=null (no-affine MFA LayerNorm
// 4-tensor layout) and let ggml's following mul/add run normally.
//
// Activated by the same ZIGLLM_SUBSTITUTE_ZEROCOPY plumbing. Fallback path
// (ggml's own norm) runs whenever zero-copy preconditions fail.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const validator_zc = @import("validator_zc.zig");

// ============================================================================
// External C: metal_zc shim + MFA Normalization. (Same symbol set as
// validator_zc.zig — declared again here so this file is self-contained.)
// ============================================================================

extern "c" fn metal_zc_wrap_pool(device: *anyopaque, base: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_release(buf: *anyopaque) void;
extern "c" fn metal_zc_wait(queue: *anyopaque) void;
extern "c" fn metal_zc_new_buffer(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_fill_u16(buf: *anyopaque, offset: u64, n: u32, value: u16) c_int;

extern "c" fn ccv_nnc_init_mfa_context(device: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_deinit_mfa_context(ctx: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_context_supported(ctx: *anyopaque) u8;
extern "c" fn ccv_nnc_start_command_batch(queue: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_finish_command_batch(batch: *anyopaque) void;

// MfaNormParams — same C struct as validator_zc.zig. Duplicated here to keep
// this file independently readable (and because the upstream C type lives in
// mfa.h which we don't @cImport at module scope).
const MfaNormParams = extern struct {
    data_type: u64,
    channel_count: u32,
    channel_groups: u32,
    sequence_count: u32,
    epsilon: f32,
    elementwise_affine: u8,
    scale_translation_batched: u8,
    normalization_type: u8,
    reuse_saved_statistics: u8,
    batch_dims_data: [12]u32,
    batch_dims_scale_translation: [12]u32,
    src_batch_stride: u32,
    dst_batch_stride: u32,
};

extern "c" fn ccv_nnc_mfa_prepare_normalization(ctx: *anyopaque, params: MfaNormParams) void;
extern "c" fn ccv_nnc_mfa_encode_normalization(
    ctx: *anyopaque,
    params: MfaNormParams,
    batch: *anyopaque,
    tensors: [*]?*anyopaque,
    tensor_offsets: [*]usize,
) void;

extern "c" fn metal_copy_default_device() ?*anyopaque;
extern "c" fn metal_new_command_queue(device: *anyopaque) ?*anyopaque;
extern "c" fn metal_release(o: *anyopaque) void;

// ============================================================================
// LayerNorm-flavored zero-copy validator.
//
// Difference from ValidatorZC (RMSNorm):
//   - TWO scratch buffers (saved_mean + saved_inv_std), not one.
//     MFA's LayerNorm kernel writes both; it's the distinguishing
//     4-tensor vs 3-tensor contract.
//   - normalization_type = 0 (LayerNorm), not 2 (RMSNorm).
//   - Tensor slot layout (no-affine, which is what we always run for
//     substitute mode since scale/bias are downstream ggml ops):
//       {input, output, saved_mean, saved_inv_std, null}
//     vs RMSNorm's:
//       {input, output, saved_rstd, null}
//   - No opportunistic affine. Even if a caller wanted fused γ·x+β we'd need
//     those tensors in GGML's graph *before* GGML_OP_NORM which never
//     happens — ggml always emits mul/add as successor ops.
// ============================================================================

pub const ValidatorLayerNormZC = struct {
    allocator: std.mem.Allocator,
    device: *anyopaque,
    queue: *anyopaque,
    ctx: *anyopaque,

    /// Cache: ggml_backend_buffer_t → wrapped MTLBuffer over the same memory.
    pool_wrap: std.AutoHashMapUnmanaged(*anyopaque, *anyopaque) = .{},

    /// Per-token saved mean scratch (n_tokens × dtype_bytes).
    scratch_saved_mean: *anyopaque,
    /// Per-token saved reciprocal-std scratch — LayerNorm-only 4th slot.
    scratch_saved_inv_std: *anyopaque,
    /// Max bytes allocated for each of the two stat scratch buffers.
    /// (Same sizing convention as validator_zc.zig: f16 → 2B/tok, f32 → 4B/tok;
    /// we pick max_scratch_bytes once at init for the widest expected n_tokens.)
    scratch_bytes: u64,

    /// Counts.
    substitutions: u64 = 0,
    wraps_attempted: u64 = 0,
    wraps_failed_alignment: u64 = 0,
    fallbacks: u64 = 0,

    pub fn init(a: std.mem.Allocator, max_scratch_bytes: u64) !ValidatorLayerNormZC {
        const device = metal_copy_default_device() orelse return error.NoMetalDevice;
        errdefer metal_release(device);
        const queue = metal_new_command_queue(device) orelse return error.NoCommandQueue;
        errdefer metal_release(queue);
        const ctx = ccv_nnc_init_mfa_context(device) orelse return error.MfaInitFailed;
        errdefer ccv_nnc_deinit_mfa_context(ctx);
        if (ccv_nnc_mfa_context_supported(ctx) == 0) return error.MfaUnsupported;

        const mean_buf = metal_zc_new_buffer(device, max_scratch_bytes) orelse
            return error.ScratchAllocFailed;
        errdefer metal_zc_release(mean_buf);
        const rstd_buf = metal_zc_new_buffer(device, max_scratch_bytes) orelse
            return error.ScratchAllocFailed;
        errdefer metal_zc_release(rstd_buf);

        // Zero-init both scratches (MFA overwrites, but being explicit).
        _ = metal_zc_fill_u16(mean_buf, 0, @intCast(max_scratch_bytes / 2), 0);
        _ = metal_zc_fill_u16(rstd_buf, 0, @intCast(max_scratch_bytes / 2), 0);

        return .{
            .allocator = a,
            .device = device,
            .queue = queue,
            .ctx = ctx,
            .scratch_saved_mean = mean_buf,
            .scratch_saved_inv_std = rstd_buf,
            .scratch_bytes = max_scratch_bytes,
        };
    }

    pub fn deinit(self: *ValidatorLayerNormZC) void {
        var it = self.pool_wrap.valueIterator();
        while (it.next()) |v| metal_zc_release(v.*);
        self.pool_wrap.deinit(self.allocator);
        metal_zc_release(self.scratch_saved_inv_std);
        metal_zc_release(self.scratch_saved_mean);
        ccv_nnc_deinit_mfa_context(self.ctx);
        metal_release(self.queue);
        metal_release(self.device);
    }

    /// Get-or-create wrapped MTLBuffer for a ggml backend buffer pool.
    /// Returns null if the pool is not page-aligned.
    fn getPoolWrap(self: *ValidatorLayerNormZC, ggml_buf: *anyopaque) ?*anyopaque {
        if (self.pool_wrap.get(ggml_buf)) |existing| return existing;
        self.wraps_attempted += 1;
        const base = c.ggml_backend_buffer_get_base(@ptrCast(ggml_buf));
        if (base == null) return null;
        const size = c.ggml_backend_buffer_get_size(@ptrCast(ggml_buf));
        const wrapped = metal_zc_wrap_pool(self.device, base.?, size) orelse {
            self.wraps_failed_alignment += 1;
            return null;
        };
        self.pool_wrap.put(self.allocator, ggml_buf, wrapped) catch {
            metal_zc_release(wrapped);
            return null;
        };
        return wrapped;
    }

    /// Try to substitute MFA LayerNorm (no-affine) for this tensor via
    /// zero-copy. Returns false if any precondition fails; the caller then
    /// lets ggml's own GGML_OP_NORM run (and the subsequent mul/add apply
    /// γ·x+β downstream, same as before).
    pub fn tryLayerNormSubstitute(self: *ValidatorLayerNormZC, tensor: *c.ggml_tensor) bool {
        // Only LayerNorm on f32 (BERT/BGE-M3 compute in f32 inside ggml even
        // when weights are q*). f16 GGML_OP_NORM is rare; skip for safety.
        if (tensor.op != c.GGML_OP_NORM) return false;
        if (tensor.type != c.GGML_TYPE_F32) return false;
        if (tensor.src[0] == null) return false;
        const input_tensor = tensor.src[0];
        if (input_tensor.*.type != c.GGML_TYPE_F32) return false;

        const hidden_dim: u32 = @intCast(tensor.ne[0]);
        const n_tokens: u32 = @intCast(tensor.ne[1]);
        if (hidden_dim == 0 or n_tokens == 0) return false;
        if (tensor.ne[2] != 1 or tensor.ne[3] != 1) return false;

        // TWO stat scratches needed (vs RMSNorm's one). Each sized for
        // n_tokens f32 = 4 × n_tokens bytes.
        const stat_bytes_needed: u64 = @as(u64, n_tokens) * 4;
        if (stat_bytes_needed > self.scratch_bytes) return false;

        // ggml [*c] ptrs are C-nullable; guard explicitly before ptrCast to
        // *anyopaque so we don't UB-crash in getPoolWrap. This is the main
        // sharp-edge difference from validator_zc.zig (which trusts ggml to
        // never emit a null-buffer op). For the SUBSTITUTE smoke path we
        // intentionally hit the null branch.
        if (input_tensor.*.buffer == null) {
            self.fallbacks += 1;
            return false;
        }
        if (tensor.buffer == null) {
            self.fallbacks += 1;
            return false;
        }
        const in_pool_wrap = self.getPoolWrap(@ptrCast(input_tensor.*.buffer)) orelse {
            self.fallbacks += 1;
            return false;
        };
        const out_pool_wrap = self.getPoolWrap(@ptrCast(tensor.buffer)) orelse {
            self.fallbacks += 1;
            return false;
        };

        const in_pool_base = c.ggml_backend_buffer_get_base(@ptrCast(input_tensor.*.buffer));
        const out_pool_base = c.ggml_backend_buffer_get_base(@ptrCast(tensor.buffer));
        if (in_pool_base == null or out_pool_base == null) return false;

        const in_offset: usize = @intFromPtr(input_tensor.*.data) - @intFromPtr(in_pool_base.?);
        const out_offset: usize = @intFromPtr(tensor.data) - @intFromPtr(out_pool_base.?);

        // ggml stores eps as f32 bits in op_params[0] (same convention as RMS_NORM).
        const eps_bits: u32 = @bitCast(tensor.op_params[0]);
        const eps: f32 = @bitCast(eps_bits);
        const eps_use: f32 = if (eps > 0) eps else 1e-5;

        const params = MfaNormParams{
            .data_type = 3, // MTL::DataTypeFloat = 3 (f32)
            .channel_count = hidden_dim,
            .channel_groups = 1,
            .sequence_count = n_tokens,
            .epsilon = eps_use,
            .elementwise_affine = 0, // NO affine — ggml's downstream mul/add handles γ·x+β
            .scale_translation_batched = 0,
            .normalization_type = 0, // 0 = LayerNorm (see mfa_ops.NormKind)
            .reuse_saved_statistics = 0,
            .batch_dims_data = std.mem.zeroes([12]u32),
            .batch_dims_scale_translation = std.mem.zeroes([12]u32),
            .src_batch_stride = hidden_dim * n_tokens,
            .dst_batch_stride = hidden_dim * n_tokens,
        };

        ccv_nnc_mfa_prepare_normalization(self.ctx, params);

        const batch = ccv_nnc_start_command_batch(self.queue) orelse return false;

        // LayerNorm no-affine 4-tensor layout:
        //   {input, output, saved_mean, saved_inv_std, null}
        // (vs RMSNorm no-affine: {input, output, saved_rstd, null})
        var tensors = [_]?*anyopaque{ null, null, null, null, null };
        var offsets = [_]usize{ 0, 0, 0, 0, 0 };
        tensors[0] = in_pool_wrap;
        offsets[0] = in_offset;
        tensors[1] = out_pool_wrap;
        offsets[1] = out_offset;
        tensors[2] = self.scratch_saved_mean;
        offsets[2] = 0;
        tensors[3] = self.scratch_saved_inv_std;
        offsets[3] = 0;

        ccv_nnc_mfa_encode_normalization(self.ctx, params, batch, @ptrCast(&tensors), &offsets);
        ccv_nnc_finish_command_batch(batch);
        // MANDATORY cross-queue wait (see validator_zc.zig for rationale —
        // same story: MFA + ggml-metal use different MTLCommandQueues and
        // Metal only orders within a queue).
        metal_zc_wait(self.queue);

        self.substitutions += 1;
        return true;
    }
};

// ============================================================================
// cb_eval callback. Substitute-only: returns true so ggml trusts us, but
// leaves the tensor untouched when preconditions fail (fallback to ggml's
// own LayerNorm op).
// ============================================================================

pub fn cbEvalLayerNormZC(t: [*c]c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const self = @as(*ValidatorLayerNormZC, @ptrCast(@alignCast(user_data orelse return false)));
    if (t == null) return false;
    const tensor: *c.ggml_tensor = t;
    if (tensor.op != c.GGML_OP_NORM) return false;
    if (ask) return true;
    _ = self.tryLayerNormSubstitute(tensor);
    return true;
}

// ============================================================================
// Combined dispatcher.
//
// Wires both validators behind one cb_eval. The user_data pointer here is
// a `*NormAnyCtx` owning BOTH validators — callers construct this once per
// model load and pass it to llama-ctx cb_eval_user_data.
//
// Routing:
//   GGML_OP_RMS_NORM → ValidatorZC (existing, stable)
//   GGML_OP_NORM     → ValidatorLayerNormZC (this file)
//   everything else  → not ours, return false so ggml runs it
// ============================================================================

pub const NormAnyCtx = struct {
    rms: *validator_zc.ValidatorZC,
    ln: *ValidatorLayerNormZC,
};

pub fn cbEvalNormAnyZC(t: [*c]c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const any = @as(*NormAnyCtx, @ptrCast(@alignCast(user_data orelse return false)));
    if (t == null) return false;
    const tensor: *c.ggml_tensor = t;
    switch (tensor.op) {
        c.GGML_OP_RMS_NORM => {
            if (ask) return true;
            _ = any.rms.tryRmsNormSubstitute(tensor);
            return true;
        },
        c.GGML_OP_NORM => {
            if (ask) return true;
            _ = any.ln.tryLayerNormSubstitute(tensor);
            return true;
        },
        else => return false,
    }
}

// ============================================================================
// Report printer.
// ============================================================================

pub fn printReport(self: *const ValidatorLayerNormZC, writer: anytype) !void {
    try writer.print("\n=== ValidatorLayerNormZC Report ===\n", .{});
    try writer.print("substitutions={d}  wraps_attempted={d}  wraps_failed_alignment={d}  fallbacks={d}\n", .{
        self.substitutions, self.wraps_attempted, self.wraps_failed_alignment, self.fallbacks,
    });
    try writer.print("pool_cache_size={d}  scratch_bytes_each={d}\n", .{
        self.pool_wrap.count(), self.scratch_bytes,
    });
    if (self.substitutions > 0 and self.wraps_failed_alignment == 0) {
        try writer.print("LayerNorm zero-copy MFA substitute active\n", .{});
    } else if (self.wraps_failed_alignment > 0) {
        try writer.print("{d} pool wraps failed alignment (ggml pool not page-aligned)\n", .{self.wraps_failed_alignment});
    } else {
        try writer.print("(no tensors substituted)\n", .{});
    }
}

// ============================================================================
// Compile-only tests.
// ============================================================================

test "ValidatorLayerNormZC struct + callback signatures compile" {
    // Callback signature must match llama.cpp's ggml_backend_sched_eval_callback.
    const sig_ln: *const fn ([*c]c.ggml_tensor, bool, ?*anyopaque) callconv(.c) bool = &cbEvalLayerNormZC;
    const sig_any: *const fn ([*c]c.ggml_tensor, bool, ?*anyopaque) callconv(.c) bool = &cbEvalNormAnyZC;
    _ = sig_ln;
    _ = sig_any;
}

test "MfaNormParams struct has stable ABI size" {
    // Guard: the extern struct must not drift from ccv_nnc_mfa_normalization_params_t.
    // Field-by-field size:
    //   data_type u64 (8) + channel_count u32 (4) + channel_groups u32 (4)
    //   + sequence_count u32 (4) + epsilon f32 (4)
    //   + elementwise_affine u8 (1) + scale_translation_batched u8 (1)
    //   + normalization_type u8 (1) + reuse_saved_statistics u8 (1)
    //   + batch_dims_data [12]u32 (48) + batch_dims_scale_translation [12]u32 (48)
    //   + src_batch_stride u32 (4) + dst_batch_stride u32 (4)
    // = 8 + 4+4+4+4 + 4 bytes of u8s + 48+48 + 8 = 132 bytes.
    // (Zig lays out extern struct in declaration order with natural alignment;
    // the four u8 flags pack into 4 bytes exactly.)
    try std.testing.expectEqual(@as(usize, 132), @sizeOf(MfaNormParams));
}

test "NormAnyCtx shape: has both rms and ln validator pointers" {
    const ctx_info = @typeInfo(NormAnyCtx).@"struct";
    try std.testing.expectEqual(@as(usize, 2), ctx_info.fields.len);
    try std.testing.expect(std.mem.eql(u8, ctx_info.fields[0].name, "rms"));
    try std.testing.expect(std.mem.eql(u8, ctx_info.fields[1].name, "ln"));
}
