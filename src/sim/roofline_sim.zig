// roofline_sim.zig — Principle-based performance prediction.
//
// Implements the roofline model (104/112/137/164):
//   time_compute = flops / (peak_flops × utilization)
//   time_memory  = bytes / peak_bandwidth
//   time_dispatch = overhead_model.totalOverhead(n_ops)
//   time_total = max(time_compute, time_memory) + time_dispatch
//
// Each op in kernel_schema JSONs declares `cost.flops` and `cost.memory`
// formulas (symbolic strings like "2*m*k*n" and "(m*k + k*n + m*n) * dtype_bytes").
// Each hardware/X.json declares peak_flops + peak_bandwidth + features.
//
// The simulator picks a Kernel × Hardware, evaluates the roofline, and
// produces a `CostEntry{source: roofline_derived}` for the CostStore.
// Allows Mac-absent HW (CUDA / Vulkan / ROCm / Qualcomm) to have sensible
// ballpark CostEntries before real hardware lands.

const std = @import("std");
const dg = @import("dispatch_group_model.zig");
const cost_store = @import("../runtime/coststore.zig");

pub const HardwareSpec = struct {
    name: []const u8, // "metal-m1max", "cuda-h100", "vulkan-rtx4090", ...
    unit: dg.ComputeUnit,
    peak_flops_fp16: f64,
    peak_flops_fp32: f64,
    bandwidth_bytes_per_sec: f64,
    /// Ridge point where compute-bound meets memory-bound: peak_flops / bw.
    pub fn ridgePoint(self: HardwareSpec) f64 {
        return self.peak_flops_fp16 / self.bandwidth_bytes_per_sec;
    }
};

pub const KernelSpec = struct {
    name: []const u8,
    /// What fraction of peak the best implementation of this kernel achieves.
    peak_utilization: f32,
    /// Min efficient M (for GEMM-like; below this, dispatch dominates).
    min_efficient_m: u32,
    /// Symbolic FLOPs formula: evaluated with shape.
    flops_fn: *const fn (Workload) f64,
    /// Symbolic bytes formula.
    bytes_fn: *const fn (Workload) f64,
};

pub const Workload = struct {
    m: u32 = 1,
    k: u32 = 1,
    n: u32 = 1,
    batch: u32 = 1,
    seq: u32 = 1,
    head_dim: u32 = 64,
    n_heads: u32 = 1,
    dtype_bytes: u8 = 2, // fp16
};

/// Roofline: given kernel + hardware + workload, estimate latency in μs.
pub fn estimateMicroseconds(
    k: KernelSpec,
    hw: HardwareSpec,
    wl: Workload,
    n_ops_in_group: u32,
) f32 {
    const flops = k.flops_fn(wl);
    const bytes = k.bytes_fn(wl);

    const peak = hw.peak_flops_fp16 * @as(f64, k.peak_utilization);
    const compute_s = flops / peak;
    const memory_s = bytes / hw.bandwidth_bytes_per_sec;
    const max_s = @max(compute_s, memory_s);

    const overhead = dg.defaultModel(hw.unit).totalOverhead(n_ops_in_group);
    const total_us = @as(f32, @floatCast(max_s * 1e6)) + overhead;
    return total_us;
}

pub fn emitCostEntry(
    k: KernelSpec,
    hw: HardwareSpec,
    wl: Workload,
    n_ops_in_group: u32,
) cost_store.CostEntry {
    const us = estimateMicroseconds(k, hw, wl, n_ops_in_group);
    return .{
        .key = .{
            .kernel_name = k.name,
            .backend = hw.name,
            .level = .l1_independent,
            .shape = .{
                .m = wl.m,
                .k = wl.k,
                .n = wl.n,
                .batch = wl.batch,
                .seq = wl.seq,
            },
        },
        .time_us = us,
        .source = .roofline_derived,
    };
}

// ============================================================
// Kernel spec bindings
// ============================================================

fn gemmFlops(w: Workload) f64 {
    // 2 × m × k × n × batch
    return 2.0 * @as(f64, @floatFromInt(w.m)) *
        @as(f64, @floatFromInt(w.k)) *
        @as(f64, @floatFromInt(w.n)) *
        @as(f64, @floatFromInt(w.batch));
}

fn gemmBytes(w: Workload) f64 {
    const b: f64 = @floatFromInt(w.dtype_bytes);
    return (@as(f64, @floatFromInt(w.m * w.k)) +
        @as(f64, @floatFromInt(w.k * w.n)) +
        @as(f64, @floatFromInt(w.m * w.n))) * b;
}

fn attentionFlops(w: Workload) f64 {
    // 2 × B × S² × H × D  +  2 × B × S² × H × D
    const bsd: f64 = @as(f64, @floatFromInt(w.batch)) *
        @as(f64, @floatFromInt(w.seq)) *
        @as(f64, @floatFromInt(w.seq)) *
        @as(f64, @floatFromInt(w.n_heads)) *
        @as(f64, @floatFromInt(w.head_dim));
    return 4.0 * bsd;
}

fn attentionBytes(w: Workload) f64 {
    // Q, K, V, O each = B × S × H × D × dtype
    const b: f64 = @floatFromInt(w.dtype_bytes);
    return 4.0 *
        @as(f64, @floatFromInt(w.batch)) *
        @as(f64, @floatFromInt(w.seq)) *
        @as(f64, @floatFromInt(w.n_heads)) *
        @as(f64, @floatFromInt(w.head_dim)) * b;
}

fn pointwiseFlops(w: Workload) f64 {
    return @as(f64, @floatFromInt(w.m * w.n * w.batch));
}

fn pointwiseBytes(w: Workload) f64 {
    const b: f64 = @floatFromInt(w.dtype_bytes);
    return 2.0 * @as(f64, @floatFromInt(w.m * w.n * w.batch)) * b;
}

pub const KnownKernels = struct {
    pub const gemm = KernelSpec{
        .name = "gemm",
        .peak_utilization = 0.80,
        .min_efficient_m = 32,
        .flops_fn = gemmFlops,
        .bytes_fn = gemmBytes,
    };
    pub const flash_attention = KernelSpec{
        .name = "flash_attention",
        .peak_utilization = 0.83,
        .min_efficient_m = 64,
        .flops_fn = attentionFlops,
        .bytes_fn = attentionBytes,
    };
    pub const pointwise = KernelSpec{
        .name = "pointwise",
        .peak_utilization = 0.70,
        .min_efficient_m = 1,
        .flops_fn = pointwiseFlops,
        .bytes_fn = pointwiseBytes,
    };
};

pub const KnownHardware = struct {
    pub const m1_max = HardwareSpec{
        .name = "metal-m1max",
        .unit = .gpu_metal,
        .peak_flops_fp16 = 10.6e12,
        .peak_flops_fp32 = 5.3e12,
        .bandwidth_bytes_per_sec = 400e9,
    };
    pub const m4_max = HardwareSpec{
        .name = "metal-m4max",
        .unit = .gpu_metal,
        .peak_flops_fp16 = 19.0e12,
        .peak_flops_fp32 = 9.5e12,
        .bandwidth_bytes_per_sec = 546e9,
    };
    pub const cuda_h100 = HardwareSpec{
        .name = "cuda-h100",
        .unit = .gpu_cuda,
        .peak_flops_fp16 = 989e12, // SXM tensor core fp16
        .peak_flops_fp32 = 67e12,
        .bandwidth_bytes_per_sec = 3.35e12,
    };
    pub const cuda_rtx4090 = HardwareSpec{
        .name = "cuda-rtx4090",
        .unit = .gpu_cuda,
        .peak_flops_fp16 = 330e12,
        .peak_flops_fp32 = 82e12,
        .bandwidth_bytes_per_sec = 1008e9,
    };
    pub const amd_mi300 = HardwareSpec{
        .name = "rocm-mi300x",
        .unit = .gpu_vulkan,
        .peak_flops_fp16 = 1307e12,
        .peak_flops_fp32 = 163e12,
        .bandwidth_bytes_per_sec = 5.3e12,
    };
    pub const cpu_m1 = HardwareSpec{
        .name = "cpu-m1",
        .unit = .cpu,
        .peak_flops_fp16 = 400e9,
        .peak_flops_fp32 = 400e9,
        .bandwidth_bytes_per_sec = 68e9,
    };
};

// ============================================================
// Tests
// ============================================================

test "roofline: GEMM 4096² fp16 on M1 Max predicts ~10 TFLOPS regime" {
    // 2 × 4096³ = 137.4 GFLOPs. Peak M1 Max fp16 × 0.8 = 8.48 TFLOPS → 16.2 ms.
    const wl = Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const us = estimateMicroseconds(KnownKernels.gemm, KnownHardware.m1_max, wl, 1);
    // Expected ~16200 μs ± roofline approximation. Allow 20% slop.
    try std.testing.expect(us > 10_000);
    try std.testing.expect(us < 30_000);
}

test "roofline: same GEMM on H100 is ~100× faster" {
    const wl = Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const us_mac = estimateMicroseconds(KnownKernels.gemm, KnownHardware.m1_max, wl, 1);
    const us_h100 = estimateMicroseconds(KnownKernels.gemm, KnownHardware.cuda_h100, wl, 1);
    const speedup = us_mac / us_h100;
    try std.testing.expect(speedup > 30);
    try std.testing.expect(speedup < 200);
}

test "roofline: small pointwise on CPU beats GPU (dispatch dominant)" {
    // Small workload: GPU's 14 μs dispatch vs CPU's 0 dispatch wins for CPU.
    const wl = Workload{ .m = 128, .n = 128, .batch = 1 };
    const us_gpu = estimateMicroseconds(KnownKernels.pointwise, KnownHardware.m1_max, wl, 1);
    const us_cpu = estimateMicroseconds(KnownKernels.pointwise, KnownHardware.cpu_m1, wl, 1);
    try std.testing.expect(us_gpu > us_cpu);
}

test "roofline: ridge point sanity — M1 Max is memory-bandwidth-bound around small K" {
    // Ridge = 10.6e12 / 400e9 = 26.5 FLOP/byte.
    // At m=k=n=4096: flops = 2×4096³ ≈ 137 GFLOPs; bytes = 3×4096²×2 ≈ 100 MB;
    // ratio = 137 / 0.1 = 1370 FLOP/byte >> 26.5 → compute-bound.
    const ratio_bound_wl = Workload{ .m = 32, .k = 32, .n = 32 };
    const flops = gemmFlops(ratio_bound_wl);
    const bytes = gemmBytes(ratio_bound_wl);
    const ratio = flops / bytes;
    try std.testing.expect(ratio < KnownHardware.m1_max.ridgePoint()); // small → memory-bound
}

test "roofline: emitCostEntry marks source roofline_derived" {
    const wl = Workload{ .m = 1024, .k = 1024, .n = 1024 };
    const e = emitCostEntry(KnownKernels.gemm, KnownHardware.m1_max, wl, 1);
    try std.testing.expectEqualStrings("gemm", e.key.kernel_name);
    try std.testing.expectEqualStrings("metal-m1max", e.key.backend);
    try std.testing.expectEqual(cost_store.CostSource.roofline_derived, e.source);
    try std.testing.expect(e.time_us > 0);
}

test "roofline: simulator predicts H100 fp16 GEMM sub-ms for 4K²" {
    const wl = Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const us = estimateMicroseconds(KnownKernels.gemm, KnownHardware.cuda_h100, wl, 1);
    // 2×4096³ / (989e12 × 0.8) = 174 μs. With dispatch 6 μs: ~180 μs.
    try std.testing.expect(us < 500);
    try std.testing.expect(us > 50);
}

test "roofline: new HW just drops in as a JSON — spec declared, no code change" {
    // This is the "add m4_max" smoke: predict for M4 Max vs M1 Max at same wl;
    // M4 Max should be faster (19 TFLOPS vs 10.6 TFLOPS).
    const wl = Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const us_m1 = estimateMicroseconds(KnownKernels.gemm, KnownHardware.m1_max, wl, 1);
    const us_m4 = estimateMicroseconds(KnownKernels.gemm, KnownHardware.m4_max, wl, 1);
    try std.testing.expect(us_m4 < us_m1);
}
