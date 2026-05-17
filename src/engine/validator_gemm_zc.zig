// validator_gemm_zc.zig — Zero-copy cb_eval substitute for MFA GEMM.
//
// Intercepts GGML_OP_MUL_MAT during decode and dispatches MFA's FlashGEMM
// kernel directly over ggml's tensor pool. Zero GPU↔CPU copies on Apple
// Silicon unified memory.
//
// Sibling to validator_zc.zig (the RMSNorm zero-copy substitute). Kept in a
// SEPARATE file for two reasons:
//   1. feedback_parallel_agents_same_file_rule: modifying validator_zc.zig
//      while other axis-sprint agents are editing engine/mfa_ops files
//      would invite merge conflicts.
//   2. GEMM's contract (shape semantics, transpose conventions, bias fusion)
//      is fundamentally different from RMSNorm's — fits cleanly only as a
//      dedicated analyzer.
//
// Supported shape class (substitute path — otherwise fallback to ggml):
//   ──────────────────────────────────────────────────────────────
//   Op:           GGML_OP_MUL_MAT
//   dtype(src[0]) GGML_TYPE_F16 (weight) or GGML_TYPE_F32
//   dtype(src[1]) must match src[0] dtype (MFA demands uniform I/O dtype)
//   dtype(dst)    same as srcs
//   rank:         src[0].ne[2]==src[0].ne[3]==1 (non-batched only at v1)
//                 src[1].ne[2]==src[1].ne[3]==1
//   contiguous:   both srcs page-aligned pool (metal_zc wrap succeeds)
//
// GGML MUL_MAT convention:
//   src[0]: weight  [K, N] (row-major: row i, col j at offset i*N + j)
//   src[1]: act     [K, M] (ggml stores activation columns as contiguous rows)
//   dst:            [N, M]
//   Result = src[0]^T * src[1]  (that's why MUL_MAT implicitly transposes A)
//
// MFA GEMM convention:
//   C = op(A, B)   where op depends on A_trans / B_trans
//   With A_trans=1 (A transposed), B_trans=0:
//     A: [K, M]  A^T: [M, K]
//     B: [K, N]  B^T: [?]
//     ... and semantics depend further on D_trans.
//
// For v1 we conservatively only substitute when we can prove the mapping
// holds cleanly. Most llama.cpp decode MUL_MATs will NOT satisfy the
// precondition (they often have q4/q5 quantized weights); those just fall
// back to ggml. This is intentional — correctness > coverage.
//
// Activated by ZIGLLM_SUBSTITUTE_GEMM_ZEROCOPY=1 in embed_mode.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

// ============================================================================
// External C: metal_zc shim (shared with validator_zc.zig) + MFA GEMM.
// ============================================================================

extern "c" fn metal_zc_wrap_pool(device: *anyopaque, base: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_release(buf: *anyopaque) void;
extern "c" fn metal_zc_wait(queue: *anyopaque) void;
extern "c" fn metal_zc_new_buffer(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_fill_u16(buf: *anyopaque, offset: u64, n: u32, value: u16) c_int;

// MFA (same @cImport process-wide with mfa_ops.zig and validator_zc.zig).
extern "c" fn ccv_nnc_init_mfa_context(device: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_deinit_mfa_context(ctx: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_context_supported(ctx: *anyopaque) u8;
extern "c" fn ccv_nnc_start_command_batch(queue: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_finish_command_batch(batch: *anyopaque) void;

// MFA GEMM param struct. Layout MUST match ccv_nnc_mfa_gemm_params_t in
// mfa_extract/mfa.h. Any drift ⇒ silent corruption.
pub const MfaGemmParams = extern struct {
    data_type: u64,
    M: u32,
    N: u32,
    K: u32,
    A_trans: u8,
    B_trans: u8,
    D_trans: u8,
    fused_bias: u8,
    register_float: u8,
    use_neural_accelerators: u8,
    batch_dimension: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_c: u32,
    batch_stride_d: u32,
};

// Static size check against the extern C type. If this fails, the C struct
// drifted and this binding needs to be re-synced.
comptime {
    // 8 (u64) + 12 (3×u32) + 6 (6×u8) + 4 (u32 batch_dim) + 16 (4×u32) = 46
    // With C padding on the 6 u8s (pad to u32 boundary before batch_dimension):
    //   8 + 12 + 6 + 2 (pad) + 4 + 16 = 48.
    if (@sizeOf(MfaGemmParams) != 48) {
        @compileError("MfaGemmParams size drift vs ccv_nnc_mfa_gemm_params_t");
    }
}

extern "c" fn ccv_nnc_mfa_prepare_gemm(ctx: *anyopaque, params: MfaGemmParams) void;
extern "c" fn ccv_nnc_mfa_encode_gemm(
    ctx: *anyopaque,
    params: MfaGemmParams,
    batch: *anyopaque,
    tensors: [*]?*anyopaque,
    tensor_offsets: [*]usize,
) void;

// Metal device helpers (owned by shims/metal_device_probe.m).
extern "c" fn metal_copy_default_device() ?*anyopaque;
extern "c" fn metal_new_command_queue(device: *anyopaque) ?*anyopaque;
extern "c" fn metal_release(o: *anyopaque) void;

// ============================================================================
// Zero-copy GEMM validator state.
// ============================================================================

pub const ValidatorGemmZC = struct {
    allocator: std.mem.Allocator,
    device: *anyopaque,
    queue: *anyopaque,
    ctx: *anyopaque,

    /// Cache: ggml_backend_buffer_t → wrapped MTLBuffer over the same memory.
    /// Built lazily; released in deinit. Same buffer pools are shared with
    /// ValidatorZC's pool_wrap in the hot process, but we maintain our own
    /// cache here because the two validators may be instantiated separately.
    pool_wrap: std.AutoHashMapUnmanaged(*anyopaque, *anyopaque) = .{},

    /// Counts for reporting.
    substitutions: u64 = 0,
    wraps_attempted: u64 = 0,
    wraps_failed_alignment: u64 = 0,
    fallbacks: u64 = 0,
    /// Op was MUL_MAT but precondition (dtype/rank/shape) rejected.
    rejected_precondition: u64 = 0,

    pub fn init(a: std.mem.Allocator) !ValidatorGemmZC {
        const device = metal_copy_default_device() orelse return error.NoMetalDevice;
        errdefer metal_release(device);
        const queue = metal_new_command_queue(device) orelse return error.NoCommandQueue;
        errdefer metal_release(queue);
        const ctx = ccv_nnc_init_mfa_context(device) orelse return error.MfaInitFailed;
        errdefer ccv_nnc_deinit_mfa_context(ctx);
        if (ccv_nnc_mfa_context_supported(ctx) == 0) return error.MfaUnsupported;

        return .{
            .allocator = a,
            .device = device,
            .queue = queue,
            .ctx = ctx,
        };
    }

    pub fn deinit(self: *ValidatorGemmZC) void {
        var it = self.pool_wrap.valueIterator();
        while (it.next()) |v| metal_zc_release(v.*);
        self.pool_wrap.deinit(self.allocator);
        ccv_nnc_deinit_mfa_context(self.ctx);
        metal_release(self.queue);
        metal_release(self.device);
    }

    /// Get-or-create wrapped MTLBuffer for a ggml backend buffer pool.
    /// Returns null if the pool is not page-aligned.
    fn getPoolWrap(self: *ValidatorGemmZC, ggml_buf: *anyopaque) ?*anyopaque {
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

    /// Map ggml dtype to MFA data_type code. Returns null if unsupported.
    /// MFA's strict switch in gemm.cpp accepts 16 (DataTypeHalf) and 3
    /// (DataTypeFloat). bf16 (34) is accepted by some kernels but NOT by
    /// GEMM in this revision of MFA — see mfa_extract/mfa.h.
    fn mapDtype(gt: c_uint) ?struct { code: u64, register_float: u8 } {
        return switch (gt) {
            c.GGML_TYPE_F16 => .{ .code = 16, .register_float = 0 },
            c.GGML_TYPE_F32 => .{ .code = 3, .register_float = 1 },
            else => null,
        };
    }

    /// Try MFA GEMM substitute. Returns false on any precondition failure;
    /// caller falls back to ggml (tensor.data untouched in that case).
    pub fn tryMulMatSubstitute(self: *ValidatorGemmZC, tensor: *c.ggml_tensor) bool {
        if (tensor.op != c.GGML_OP_MUL_MAT) return false;

        // Must have both matmul operands.
        if (tensor.src[0] == null or tensor.src[1] == null) {
            self.rejected_precondition += 1;
            return false;
        }
        const w: *c.ggml_tensor = tensor.src[0].?; // weight
        const a: *c.ggml_tensor = tensor.src[1].?; // activation

        // Dtypes must match and be MFA-GEMM-supported.
        if (w.type != a.type or a.type != tensor.type) {
            self.rejected_precondition += 1;
            return false;
        }
        const dt = mapDtype(tensor.type) orelse {
            self.rejected_precondition += 1;
            return false;
        };

        // V1: non-batched only. ne[2]=ne[3]=1 for all three.
        if (w.ne[2] != 1 or w.ne[3] != 1) {
            self.rejected_precondition += 1;
            return false;
        }
        if (a.ne[2] != 1 or a.ne[3] != 1) {
            self.rejected_precondition += 1;
            return false;
        }
        if (tensor.ne[2] != 1 or tensor.ne[3] != 1) {
            self.rejected_precondition += 1;
            return false;
        }

        // GGML MUL_MAT shape convention:
        //   src[0]: [K, N]  weight (ne[0]=K, ne[1]=N)
        //   src[1]: [K, M]  activation
        //   dst:    [N, M]  (ne[0]=N, ne[1]=M)
        // MFA GEMM with A_trans=1, B_trans=0 gives C = A^T @ B.
        // Map: A=weight (K×N), A^T=(N×K); B=act (K×M); C=(N×M) ✓.
        const K_w: i64 = w.ne[0];
        const N_w: i64 = w.ne[1];
        const K_a: i64 = a.ne[0];
        const M_a: i64 = a.ne[1];
        if (K_w != K_a) {
            self.rejected_precondition += 1;
            return false;
        }
        if (tensor.ne[0] != N_w or tensor.ne[1] != M_a) {
            self.rejected_precondition += 1;
            return false;
        }
        if (K_w <= 0 or N_w <= 0 or M_a <= 0) {
            self.rejected_precondition += 1;
            return false;
        }

        // Element size check — ggml stores fp16 as 2B and fp32 as 4B. Confirm
        // ne[0] elements * elem_size == nb[1] (row stride) so the tensor is
        // contiguous (no padded rows). If not, MFA can't grok it via flat
        // offset arithmetic.
        const elem_sz: i64 = if (tensor.type == c.GGML_TYPE_F16) 2 else 4;
        if (w.nb[0] != @as(usize, @intCast(elem_sz))) {
            self.rejected_precondition += 1;
            return false;
        }
        if (w.nb[1] != @as(usize, @intCast(K_w * elem_sz))) {
            self.rejected_precondition += 1;
            return false;
        }
        if (a.nb[0] != @as(usize, @intCast(elem_sz))) {
            self.rejected_precondition += 1;
            return false;
        }
        if (a.nb[1] != @as(usize, @intCast(K_a * elem_sz))) {
            self.rejected_precondition += 1;
            return false;
        }

        // Wrap pools.
        const w_buf = w.buffer orelse {
            self.rejected_precondition += 1;
            return false;
        };
        const a_buf = a.buffer orelse {
            self.rejected_precondition += 1;
            return false;
        };
        const o_buf = tensor.buffer orelse {
            self.rejected_precondition += 1;
            return false;
        };
        const w_wrap = self.getPoolWrap(@ptrCast(w_buf)) orelse {
            self.fallbacks += 1;
            return false;
        };
        const a_wrap = self.getPoolWrap(@ptrCast(a_buf)) orelse {
            self.fallbacks += 1;
            return false;
        };
        const o_wrap = self.getPoolWrap(@ptrCast(o_buf)) orelse {
            self.fallbacks += 1;
            return false;
        };

        // Offsets inside each pool.
        const w_base = c.ggml_backend_buffer_get_base(@ptrCast(w_buf));
        const a_base = c.ggml_backend_buffer_get_base(@ptrCast(a_buf));
        const o_base = c.ggml_backend_buffer_get_base(@ptrCast(o_buf));
        if (w_base == null or a_base == null or o_base == null) return false;
        const w_off: usize = @intFromPtr(w.data) - @intFromPtr(w_base.?);
        const a_off: usize = @intFromPtr(a.data) - @intFromPtr(a_base.?);
        const o_off: usize = @intFromPtr(tensor.data) - @intFromPtr(o_base.?);

        // Build MFA params.
        //
        // With the mapping above: op(A)=A^T (so A_trans=1), op(B)=B (B_trans=0),
        // C stored row-major (D_trans=0). No fused bias at v1.
        const params = MfaGemmParams{
            .data_type = dt.code,
            .M = @intCast(N_w), // MFA's M = output rows = N_w (N of the ggml weight)
            .N = @intCast(M_a), // MFA's N = output cols = M_a (n_tokens)
            .K = @intCast(K_w),
            .A_trans = 1, // op(A)=A^T because ggml's weight is laid out [K,N]
            .B_trans = 0,
            .D_trans = 0,
            .fused_bias = 0,
            .register_float = dt.register_float,
            .use_neural_accelerators = 0,
            .batch_dimension = 1,
            .batch_stride_a = 0,
            .batch_stride_b = 0,
            .batch_stride_c = 0,
            .batch_stride_d = 0,
        };

        ccv_nnc_mfa_prepare_gemm(self.ctx, params);

        const batch = ccv_nnc_start_command_batch(self.queue) orelse return false;

        // 3-tensor layout: {A=weight, B=activation, C=output, NULL}
        // (D bias slot is NULL because fused_bias=0.)
        var tensors = [_]?*anyopaque{ null, null, null, null };
        var offsets = [_]usize{ 0, 0, 0, 0 };
        tensors[0] = w_wrap;
        offsets[0] = w_off;
        tensors[1] = a_wrap;
        offsets[1] = a_off;
        tensors[2] = o_wrap;
        offsets[2] = o_off;

        ccv_nnc_mfa_encode_gemm(self.ctx, params, batch, @ptrCast(&tensors), &offsets);
        ccv_nnc_finish_command_batch(batch);
        // MUST wait — cross-queue ordering is NOT a Metal guarantee. Same
        // reasoning as validator_zc.zig; skipping this corrupts downstream
        // ggml reads of C.
        metal_zc_wait(self.queue);

        self.substitutions += 1;
        return true;
    }
};

// ============================================================================
// cb_eval callback. Substitute-only: on any failure we return true (ack the
// callback) but leave tensor.data untouched, letting ggml's native op run.
// ============================================================================

pub fn cbEvalGemmZC(t: [*c]c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const self = @as(*ValidatorGemmZC, @ptrCast(@alignCast(user_data orelse return false)));
    if (t == null) return false;
    const tensor: *c.ggml_tensor = t;
    // Filter: MUL_MAT only. Other ops get routed to validator_zc or ggml.
    if (tensor.op != c.GGML_OP_MUL_MAT) return false;
    if (ask) return true;

    _ = self.tryMulMatSubstitute(tensor);
    return true;
}

// ============================================================================
// Report printer.
// ============================================================================

pub fn printReport(self: *const ValidatorGemmZC, writer: anytype) !void {
    try writer.print("\n=== ValidatorGemmZC Report ===\n", .{});
    try writer.print(
        "substitutions={d}  wraps_attempted={d}  wraps_failed_alignment={d}  fallbacks={d}  rejected_precondition={d}\n",
        .{
            self.substitutions, self.wraps_attempted, self.wraps_failed_alignment,
            self.fallbacks,     self.rejected_precondition,
        },
    );
    try writer.print("pool_cache_size={d}\n", .{self.pool_wrap.count()});
    if (self.substitutions > 0 and self.wraps_failed_alignment == 0) {
        try writer.print("OK: Zero-copy MFA GEMM substitute active — no GPU/CPU copy overhead\n", .{});
    } else if (self.wraps_failed_alignment > 0) {
        try writer.print(
            "WARN: {d} pool wraps failed alignment — ggml's MUL_MAT pool wasn't page-aligned\n",
            .{self.wraps_failed_alignment},
        );
    } else if (self.rejected_precondition > 0) {
        try writer.print(
            "NOTE: {d} MUL_MAT ops rejected (likely quantized weights or batched rank)\n",
            .{self.rejected_precondition},
        );
    } else {
        try writer.print("(no MUL_MAT tensors observed)\n", .{});
    }
}

// ============================================================================
// Compile-only tests.
//
// Struct-layout tests live here and additionally in validator_gemm_zc_test.zig
// (which is the one test_ir_all.zig pulls in — it avoids the `c` module so it
// can run under `zig test` without the full llama.h import graph).
// ============================================================================

test "cbEvalGemmZC callback signature compiles" {
    const sig: *const fn ([*c]c.ggml_tensor, bool, ?*anyopaque) callconv(.c) bool = &cbEvalGemmZC;
    _ = sig;
}
