// validator_zc.zig — Zero-copy cb_eval substitute for MFA RMSNorm.
//
// Self-contained alternative to decode_validator.zig's substitute path.
// Trades off:
//
//   validator_zc (this file)        decode_validator (substitute mode)
//   ─────────────────────────       ─────────────────────────────────
//   Zero GPU↔CPU copies             4 copies per tensor (~730/decode)
//   Page-aligned pool required      Works anywhere
//   Substitute only                 Validate + Substitute both
//   No stats gathered               Per-layer L2 delta report
//
// Why a separate file: the shared-file-rollback pattern (per
// feedback_parallel_agents_same_file_rule + the author's own parallel
// abstraction-discipline work) makes it risky to modify mfa_ops.zig +
// decode_validator.zig + metal_device_probe.m simultaneously. This file
// lives alongside them instead of modifying them.
//
// Activated by ZIGLLM_SUBSTITUTE_ZEROCOPY=1 in embed_mode. The fallback
// path (decode_validator.zig) still runs when zerocopy isn't viable
// (e.g., pool not page-aligned, or kind isn't RMS_NORM on f32).

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

// ============================================================================
// External C: new shim (metal_zc.m) + MFA Normalization.
// ============================================================================

extern "c" fn metal_zc_wrap_pool(device: *anyopaque, base: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_release(buf: *anyopaque) void;
extern "c" fn metal_zc_wait(queue: *anyopaque) void;
extern "c" fn metal_zc_new_buffer(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_fill_u16(buf: *anyopaque, offset: u64, n: u32, value: u16) c_int;

// MFA (shared across the process with mfa_ops.zig @cImport).
extern "c" fn ccv_nnc_init_mfa_context(device: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_deinit_mfa_context(ctx: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_context_supported(ctx: *anyopaque) u8;
extern "c" fn ccv_nnc_start_command_batch(queue: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_finish_command_batch(batch: *anyopaque) void;

// The C struct. Fields kept minimal (only what we set). The rest ccv zeroes
// via designated initializer. Layout MUST match ccv_nnc_mfa_normalization_params_t.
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

// Metal device acquisition — share with metal_device_probe.m's impl by
// declaring the same symbol. Linker de-dups (both .m files define the
// same function). Actually no: metal_device_probe.m already owns these
// symbols; we just use them.
extern "c" fn metal_copy_default_device() ?*anyopaque;
extern "c" fn metal_new_command_queue(device: *anyopaque) ?*anyopaque;
extern "c" fn metal_release(o: *anyopaque) void;

// ============================================================================
// Zero-copy validator state.
// ============================================================================

pub const ValidatorZC = struct {
    allocator: std.mem.Allocator,
    device: *anyopaque,
    queue: *anyopaque,
    ctx: *anyopaque,

    /// Cache: ggml_backend_buffer_t → wrapped MTLBuffer over the same memory.
    /// Built lazily; released in deinit.
    pool_wrap: std.AutoHashMapUnmanaged(*anyopaque, *anyopaque) = .{},

    /// Single MTLBuffer for all saved_stat scratch (RMSNorm 3-tensor layout).
    /// Sized for max expected n_tokens. Shared across all layer invocations.
    scratch_saved_stat: *anyopaque,
    scratch_bytes: u64,

    /// Counts.
    substitutions: u64 = 0,
    wraps_attempted: u64 = 0,
    wraps_failed_alignment: u64 = 0,
    fallbacks: u64 = 0,

    pub fn init(a: std.mem.Allocator, max_scratch_bytes: u64) !ValidatorZC {
        const device = metal_copy_default_device() orelse return error.NoMetalDevice;
        errdefer metal_release(device);
        const queue = metal_new_command_queue(device) orelse return error.NoCommandQueue;
        errdefer metal_release(queue);
        const ctx = ccv_nnc_init_mfa_context(device) orelse return error.MfaInitFailed;
        errdefer ccv_nnc_deinit_mfa_context(ctx);
        if (ccv_nnc_mfa_context_supported(ctx) == 0) return error.MfaUnsupported;

        const scratch = metal_zc_new_buffer(device, max_scratch_bytes) orelse
            return error.ScratchAllocFailed;
        errdefer metal_zc_release(scratch);
        // Identity-init saved_stat to zeros (MFA writes here anyway).
        _ = metal_zc_fill_u16(scratch, 0, @intCast(max_scratch_bytes / 2), 0);

        return .{
            .allocator = a,
            .device = device,
            .queue = queue,
            .ctx = ctx,
            .scratch_saved_stat = scratch,
            .scratch_bytes = max_scratch_bytes,
        };
    }

    pub fn deinit(self: *ValidatorZC) void {
        var it = self.pool_wrap.valueIterator();
        while (it.next()) |v| metal_zc_release(v.*);
        self.pool_wrap.deinit(self.allocator);
        metal_zc_release(self.scratch_saved_stat);
        ccv_nnc_deinit_mfa_context(self.ctx);
        metal_release(self.queue);
        metal_release(self.device);
    }

    /// Get-or-create wrapped MTLBuffer for a ggml backend buffer pool.
    /// Returns null if the pool is not page-aligned (caller falls back).
    fn getPoolWrap(self: *ValidatorZC, ggml_buf: *anyopaque) ?*anyopaque {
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

    /// Try to substitute MFA RMSNorm for this tensor via zero-copy. Returns
    /// false if any precondition fails (caller should fall back).
    pub fn tryRmsNormSubstitute(self: *ValidatorZC, tensor: *c.ggml_tensor) bool {
        // Only RMS_NORM with f32 (llama-family).
        if (tensor.op != c.GGML_OP_RMS_NORM) return false;
        if (tensor.type != c.GGML_TYPE_F32) return false;
        if (tensor.src[0] == null) return false;
        const input_tensor = tensor.src[0];
        if (input_tensor.*.type != c.GGML_TYPE_F32) return false;

        const hidden_dim: u32 = @intCast(tensor.ne[0]);
        const n_tokens: u32 = @intCast(tensor.ne[1]);
        if (hidden_dim == 0 or n_tokens == 0) return false;
        if (tensor.ne[2] != 1 or tensor.ne[3] != 1) return false;

        // Need saved_stat scratch sized for n_tokens f32.
        const stat_bytes_needed: u64 = @as(u64, n_tokens) * 4;
        if (stat_bytes_needed > self.scratch_bytes) return false;

        // Wrap input + output pools. Usually same pool.
        const in_pool_wrap = self.getPoolWrap(@ptrCast(input_tensor.*.buffer)) orelse {
            self.fallbacks += 1;
            return false;
        };
        const out_pool_wrap = self.getPoolWrap(@ptrCast(tensor.buffer)) orelse {
            self.fallbacks += 1;
            return false;
        };

        // Compute tensor offsets within their pools.
        const in_pool_base = c.ggml_backend_buffer_get_base(@ptrCast(input_tensor.*.buffer));
        const out_pool_base = c.ggml_backend_buffer_get_base(@ptrCast(tensor.buffer));
        if (in_pool_base == null or out_pool_base == null) return false;

        const in_offset: usize = @intFromPtr(input_tensor.*.data) - @intFromPtr(in_pool_base.?);
        const out_offset: usize = @intFromPtr(tensor.data) - @intFromPtr(out_pool_base.?);

        // Epsilon from tensor.op_params[0] (f32 bits).
        const eps_bits: u32 = @bitCast(tensor.op_params[0]);
        const eps: f32 = @bitCast(eps_bits);
        const eps_use: f32 = if (eps > 0) eps else 1e-5;

        // Build MFA params.
        const params = MfaNormParams{
            .data_type = 3, // MTL::DataTypeFloat = 3 (f32)
            .channel_count = hidden_dim,
            .channel_groups = 1,
            .sequence_count = n_tokens,
            .epsilon = eps_use,
            .elementwise_affine = 0,
            .scale_translation_batched = 0,
            .normalization_type = 2, // RMSNorm (see mfa_ops.zig NormKind docstring)
            .reuse_saved_statistics = 0,
            .batch_dims_data = std.mem.zeroes([12]u32),
            .batch_dims_scale_translation = std.mem.zeroes([12]u32),
            .src_batch_stride = hidden_dim * n_tokens,
            .dst_batch_stride = hidden_dim * n_tokens,
        };

        ccv_nnc_mfa_prepare_normalization(self.ctx, params);

        const batch = ccv_nnc_start_command_batch(self.queue) orelse return false;

        // RMSNorm no-affine 3-tensor layout: {input, output, saved_stat, null}.
        var tensors = [_]?*anyopaque{ null, null, null, null };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        tensors[0] = in_pool_wrap;
        offsets[0] = in_offset;
        tensors[1] = out_pool_wrap;
        offsets[1] = out_offset;
        tensors[2] = self.scratch_saved_stat;
        offsets[2] = 0;

        ccv_nnc_mfa_encode_normalization(self.ctx, params, batch, @ptrCast(&tensors), &offsets);
        ccv_nnc_finish_command_batch(batch);
        // MANDATORY: wait for MFA's command buffer to complete before returning
        // to ggml. MFA uses our own MTLCommandQueue — a DIFFERENT queue from
        // ggml-metal's internal queue. Metal's ordering guarantee is per-queue,
        // not cross-queue, so without this wait ggml's next op could read
        // memory that MFA hasn't finished writing. Empirically verified:
        // skipping this wait produces wildly wrong embeddings (tested 2026-04-18).
        metal_zc_wait(self.queue);

        self.substitutions += 1;
        return true;
    }
};

// ============================================================================
// cb_eval callback. Substitute-only: if preconditions fail, returns false to
// decline the observation, and ggml runs its own op normally.
// ============================================================================

pub fn cbEvalZC(t: [*c]c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const self = @as(*ValidatorZC, @ptrCast(@alignCast(user_data orelse return false)));
    if (t == null) return false;
    const tensor: *c.ggml_tensor = t;
    if (tensor.op != c.GGML_OP_RMS_NORM) return false;
    if (ask) return true;

    // Observation phase: attempt zero-copy substitute. If it fails (pool
    // misalignment, unsupported dtype), we return true so ggml trusts the
    // callback — but we DIDN'T modify the tensor, so ggml's own output
    // stays intact. That's the fallback: model keeps using ggml's norm.
    _ = self.tryRmsNormSubstitute(tensor);
    return true;
}

// ============================================================================
// Report printer.
// ============================================================================

pub fn printReport(self: *const ValidatorZC, writer: anytype) !void {
    try writer.print("\n=== ValidatorZC Report ===\n", .{});
    try writer.print("substitutions={d}  wraps_attempted={d}  wraps_failed_alignment={d}  fallbacks={d}\n", .{
        self.substitutions, self.wraps_attempted, self.wraps_failed_alignment, self.fallbacks,
    });
    try writer.print("pool_cache_size={d}  scratch_bytes={d}\n", .{
        self.pool_wrap.count(), self.scratch_bytes,
    });
    if (self.substitutions > 0 and self.wraps_failed_alignment == 0) {
        try writer.print("✅ Zero-copy MFA substitute active — no GPU↔CPU copy overhead\n", .{});
    } else if (self.wraps_failed_alignment > 0) {
        try writer.print("⚠️  {d} pool wraps failed alignment — ggml's pool wasn't page-aligned\n", .{self.wraps_failed_alignment});
    } else {
        try writer.print("(no tensors substituted — perhaps all had unsupported dtype)\n", .{});
    }
}

// ============================================================================
// Compile-only tests.
// ============================================================================

test "ValidatorZC struct compiles" {
    // Just check the struct and callback signature match.
    const sig: *const fn ([*c]c.ggml_tensor, bool, ?*anyopaque) callconv(.c) bool = &cbEvalZC;
    _ = sig;
}
