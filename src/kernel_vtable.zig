// kernel_vtable.zig — Executable kernel registry for the algebra backend.
//
// Phase 1 scaffolding: the algebra backend's compileLayer() produces a
// DispatchPlan whose entries are no longer strings — each entry now carries
// a *const Kernel that is actually called at decode time. Phase 1 ships with
// one real path (ggml_token → llama_decode) plus a standalone MFA GEMM
// self-test, proving the registry accepts multi-backend kernels.
//
// Phase 2 will register per-op MFA kernels (attention / rms_norm / silu) and
// the forward loop will iterate per-layer entries, encoding each op into a
// shared hybrid Metal command batch. (Historical frontier marker
// `hybrid_metal.zig` was archived 2026-04-19 to `_archive/hybrid_metal/`; see
// that dir's ARCHIVE_NOTES.md for the revive condition — true command-buffer
// ownership, not just symbol forwarding.)

const std = @import("std");

pub const OpType = enum {
    token_forward,         // whole forward pass for one token (Phase 1 ggml path)
    gemm,                  // dense matmul
    gemm_standalone_bench, // standalone GEMM benchmark (self-test only)
    attention,
    rms_norm,
    rope,
    silu_mul,
    residual_add,
    embedding,
    lm_head,
    softmax,
    argmax,
};

pub const BackendTag = enum {
    ggml_full,    // whole-token/whole-layer via llama.cpp graph
    ggml_op,      // single-op via ggml (future)
    mfa,          // Draw Things Metal kernels
    mlx,
    ane,
    inline_cpu,
};

pub const ShapeParams = struct {
    m: u32 = 1,
    n: u32 = 0,
    k: u32 = 0,
    heads: u32 = 0,
    kv_heads: u32 = 0,
    head_dim: u32 = 0,
    seq_len: u32 = 0,
    is_quantized: bool = false,
};

// OpData is an op-type-discriminated union that carries per-call parameters
// from the dispatch loop into each kernel. Kernels read only the variant that
// matches their OpType.
pub const OpData = union(enum) {
    none: void,
    ggml_token: struct {
        llama_ctx: *anyopaque, // llama_context*
        batch_ptr: *anyopaque, // address of a stack-local llama_batch value
        status_out: *i32,      // llama_decode return code
    },
    gemm_bench: struct {
        m: u32,
        n: u32,
        k: u32,
        iters: u32,
        tflops_out: *f32,
    },
    // MFA FlashAttention bench. R = seq_q, C = seq_k, Hq = query heads,
    // Hk = kv heads (GQA), D = head_dim. flops = 2·R·C·Hq·D per pass
    // (Q·K^T) + 2·R·C·Hq·D (attn·V) = 4·R·C·Hq·D.
    attention_bench: struct {
        R: u32,
        C: u32,
        Hq: u32,
        Hk: u32,
        D: u32,
        iters: u32,
        tflops_out: *f32,
    },
    // MFA RMSNorm bench. channels = hidden_size, sequence = token count.
    // Bandwidth-bound — reports GB/s so we can see roofline saturation.
    rms_norm_bench: struct {
        channels: u32,
        sequence: u32,
        iters: u32,
        gb_per_s_out: *f32,
    },
};

// Global Metal environment that all kernels can touch.
pub const KernelCtx = struct {
    mfa_ctx: ?*anyopaque = null,
    mtl_device: ?*anyopaque = null,
    mtl_queue: ?*anyopaque = null,
    cmd_batch: ?*anyopaque = null,
    op_data: OpData = .{ .none = {} },
    trace: bool = false,
};

// A kernel returns wall-clock nanoseconds for the call (0 on skip/error).
pub const RunFn = *const fn (ctx: *KernelCtx) u64;

pub const Kernel = struct {
    name: []const u8,
    backend: BackendTag,
    op: OpType,
    run: RunFn,
};

pub const Registry = struct {
    alloc: std.mem.Allocator,
    kernels: std.ArrayList(Kernel) = .empty,

    pub fn init(alloc: std.mem.Allocator) Registry {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Registry) void {
        self.kernels.deinit(self.alloc);
    }

    pub fn register(self: *Registry, k: Kernel) !void {
        try self.kernels.append(self.alloc, k);
    }

    pub fn findByName(self: *const Registry, name: []const u8) ?*const Kernel {
        for (self.kernels.items) |*k| {
            if (std.mem.eql(u8, k.name, name)) return k;
        }
        return null;
    }

    pub fn findByOp(self: *const Registry, op: OpType) ?*const Kernel {
        for (self.kernels.items) |*k| {
            if (k.op == op) return k;
        }
        return null;
    }

    pub fn count(self: *const Registry) usize {
        return self.kernels.items.len;
    }
};
