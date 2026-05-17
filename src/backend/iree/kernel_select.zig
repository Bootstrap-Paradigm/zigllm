// kernel_select.zig — Best-of-breed kernel selection per operation
//
// IREE vmfb defines WHAT to compute (graph). This module decides HOW (kernel).
//
// For each dispatch in the vmfb, we can:
//   1. Use IREE's codegen kernel (default, always works)
//   2. Substitute with a faster external kernel (platform-specific)
//
// Selection is based on:
//   - Platform (Metal, CUDA, CPU)
//   - Op type (GEMM, attention, elementwise)
//   - Tensor size (small → overhead matters, large → throughput matters)
//   - Available libraries (Accelerate, cuBLAS, FlashAttention)
//
// Principle: IREE = graph scheduler, kernels = pluggable best-of-breed.
// We don't write kernels. We SELECT the best available kernel.

const std = @import("std");

pub const Platform = enum {
    apple_silicon,  // M1/M2/M3/M4 family
    nvidia_cuda,    // NVIDIA GPU
    amd_rocm,       // AMD GPU
    intel_cpu,      // Intel CPU (AVX512)
    arm_cpu,        // ARM CPU (NEON)
    generic,        // Fallback
};

pub const OpType = enum {
    gemm,              // Matrix multiply (Linear layers)
    attention,         // Scaled dot-product attention
    softmax,           // Softmax
    layer_norm,        // LayerNorm / RMSNorm
    rope,              // Rotary position embedding
    elementwise,       // SiLU, GELU, add, mul
    embedding_lookup,  // Token embedding
    allreduce,         // Distributed collective
    conv,              // Conv1d/2d
};

pub const KernelBackend = enum {
    iree_codegen,       // IREE's compiled kernel (always available)
    apple_accelerate,   // Apple Accelerate framework (AMX GEMM, vDSP)
    apple_metal,        // Custom Metal compute shaders (simdgroup_matrix)
    apple_mps,          // Metal Performance Shaders
    nvidia_cublas,      // cuBLAS GEMM
    nvidia_flash_attn,  // FlashAttention-2/3
    nvidia_cutlass,     // CUTLASS GEMM
    intel_onednn,       // oneDNN (MKL successor)
    arm_acl,            // ARM Compute Library
    custom_zig,         // Hand-written Zig kernel
};

pub const KernelChoice = struct {
    op: OpType,
    backend: KernelBackend,
    reason: []const u8,
    estimated_speedup: f32, // vs iree_codegen
};

/// Select the best kernel for each op type on the current platform.
pub fn selectKernels(platform: Platform) []const KernelChoice {
    return switch (platform) {
        .apple_silicon => &apple_silicon_kernels,
        .nvidia_cuda => &nvidia_kernels,
        .arm_cpu => &arm_cpu_kernels,
        else => &generic_kernels,
    };
}

const apple_silicon_kernels = [_]KernelChoice{
    .{ .op = .gemm, .backend = .apple_accelerate,
       .reason = "Apple AMX via Accelerate cblas_sgemm: 2-4× faster than IREE codegen",
       .estimated_speedup = 3.0 },
    .{ .op = .attention, .backend = .apple_metal,
       .reason = "Metal simdgroup_matrix_multiply: hardware matrix unit, 5-10× for large attention",
       .estimated_speedup = 5.0 },
    .{ .op = .softmax, .backend = .iree_codegen,
       .reason = "Softmax is memory-bound, IREE codegen is fine",
       .estimated_speedup = 1.0 },
    .{ .op = .layer_norm, .backend = .iree_codegen,
       .reason = "LayerNorm is simple reduce+scale, IREE is fine",
       .estimated_speedup = 1.0 },
    .{ .op = .rope, .backend = .iree_codegen,
       .reason = "RoPE is elementwise sin/cos, IREE is fine",
       .estimated_speedup = 1.0 },
    .{ .op = .elementwise, .backend = .iree_codegen,
       .reason = "Elementwise ops are memory-bound, codegen is fine",
       .estimated_speedup = 1.0 },
    .{ .op = .conv, .backend = .apple_accelerate,
       .reason = "Accelerate vDSP convolution: optimized for Apple silicon",
       .estimated_speedup = 2.0 },
};

const nvidia_kernels = [_]KernelChoice{
    .{ .op = .gemm, .backend = .nvidia_cublas,
       .reason = "cuBLAS: NVIDIA's optimized GEMM, near-peak FLOPS",
       .estimated_speedup = 2.0 },
    .{ .op = .attention, .backend = .nvidia_flash_attn,
       .reason = "FlashAttention-2/3: O(1) memory, 2-4× faster, IO-aware tiling",
       .estimated_speedup = 3.0 },
    .{ .op = .softmax, .backend = .iree_codegen,
       .reason = "Fused into FlashAttention, standalone softmax rare",
       .estimated_speedup = 1.0 },
    .{ .op = .layer_norm, .backend = .iree_codegen,
       .reason = "Simple kernel, IREE codegen is fine",
       .estimated_speedup = 1.0 },
    .{ .op = .elementwise, .backend = .iree_codegen,
       .reason = "IREE fuses elementwise chains well",
       .estimated_speedup = 1.0 },
};

const arm_cpu_kernels = [_]KernelChoice{
    .{ .op = .gemm, .backend = .arm_acl,
       .reason = "ARM Compute Library: NEON + SVE optimized GEMM",
       .estimated_speedup = 2.0 },
    .{ .op = .attention, .backend = .iree_codegen,
       .reason = "No specialized CPU attention kernel, IREE is fine",
       .estimated_speedup = 1.0 },
};

const generic_kernels = [_]KernelChoice{
    .{ .op = .gemm, .backend = .iree_codegen,
       .reason = "No platform-specific GEMM available",
       .estimated_speedup = 1.0 },
    .{ .op = .attention, .backend = .iree_codegen,
       .reason = "No platform-specific attention available",
       .estimated_speedup = 1.0 },
};

/// Estimate total speedup from kernel substitution.
pub fn estimateTotalSpeedup(platform: Platform) f32 {
    const kernels = selectKernels(platform);

    // Approximate compute distribution in a transformer:
    //   GEMM (QKV + O + MLP): ~60%
    //   Attention (softmax + matmul): ~25%
    //   Other (norm, rope, elementwise): ~15%
    const op_weights = [_]struct { op: OpType, weight: f32 }{
        .{ .op = .gemm, .weight = 0.60 },
        .{ .op = .attention, .weight = 0.25 },
        .{ .op = .softmax, .weight = 0.05 },
        .{ .op = .layer_norm, .weight = 0.03 },
        .{ .op = .rope, .weight = 0.02 },
        .{ .op = .elementwise, .weight = 0.05 },
    };

    var total_speedup: f32 = 0;
    for (op_weights) |ow| {
        var best_speedup: f32 = 1.0;
        for (kernels) |k| {
            if (k.op == ow.op and k.estimated_speedup > best_speedup) {
                best_speedup = k.estimated_speedup;
            }
        }
        total_speedup += ow.weight / best_speedup; // Amdahl's law
    }

    return 1.0 / total_speedup; // Overall speedup
}

/// Print kernel selection report.
pub fn printReport(platform: Platform) void {
    const kernels = selectKernels(platform);
    std.debug.print("\nKernel selection for {s}:\n", .{@tagName(platform)});
    std.debug.print("  {s:<20s} {s:<25s} {s:<8s}\n", .{ "Op", "Backend", "Speedup" });
    std.debug.print("  {s}\n", .{"─" ** 53});
    for (kernels) |k| {
        std.debug.print("  {s:<20s} {s:<25s} {d:.1}×\n", .{
            @tagName(k.op), @tagName(k.backend), k.estimated_speedup,
        });
    }
    const total = estimateTotalSpeedup(platform);
    std.debug.print("  Estimated total speedup: {d:.1}×\n", .{total});
}

// ============================================================
// IREE kernel substitution interface
// ============================================================

/// For IREE vmfb: register external kernel for a dispatch.
/// This uses IREE's dispatch.extern mechanism.
///
/// In practice:
///   1. Compile vmfb normally (IREE codegen for all ops)
///   2. At load time: override specific dispatches with external kernels
///   3. IREE runtime calls our kernel instead of codegen
///
/// The vmfb graph (op ordering, data flow) stays the same.
/// Only the kernel implementation changes.
pub const KernelOverride = struct {
    dispatch_name: []const u8,     // e.g., "matmul_f32_896x896"
    external_fn: ?*const fn () void, // Function pointer (when linked)
    library: []const u8,           // "libAccelerate.dylib", "libcublas.so"
};

// ============================================================
// Tests
// ============================================================

test "apple silicon kernel selection" {
    const kernels = selectKernels(.apple_silicon);
    // GEMM should use Accelerate
    for (kernels) |k| {
        if (k.op == .gemm) {
            try std.testing.expectEqual(KernelBackend.apple_accelerate, k.backend);
            break;
        }
    }
}

test "nvidia kernel selection" {
    const kernels = selectKernels(.nvidia_cuda);
    for (kernels) |k| {
        if (k.op == .attention) {
            try std.testing.expectEqual(KernelBackend.nvidia_flash_attn, k.backend);
            break;
        }
    }
}

test "speedup estimate" {
    const apple = estimateTotalSpeedup(.apple_silicon);
    try std.testing.expect(apple > 1.5); // Should be > 1.5× with Accelerate + Metal
    const generic = estimateTotalSpeedup(.generic);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), generic, 0.01); // No speedup on generic
}
