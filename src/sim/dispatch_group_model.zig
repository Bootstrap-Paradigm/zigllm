// dispatch_group_model.zig — Per-compute-unit dispatch overhead model.
//
// Source: `167_dispatch_batching_as_compiler_primitive.md`:
//   GPU  (Metal):      per_group_overhead = 14 μs, per_op_overhead = 2 μs
//   ANE  (CoreML):     per_group_overhead = 300 μs, per_op_overhead = 0 μs
//   CPU  (Accelerate): per_group_overhead = 0, per_op_overhead = 0
//
// Total overhead = per_group + N × per_op. This drives:
//   - Batching benefit: 8 ops per_op = 112 μs overhead; grouped = 14 + 8×2 = 30 μs.
//   - ANE threshold: per_group = 300 μs means ANE only wins if the compute it
//     replaces is >> 300 μs (else GPU dispatch wins).
//
// Simulator consumers use this for roofline_derived time estimation before
// real HW is available.

const std = @import("std");

pub const ComputeUnit = enum {
    gpu_metal,
    gpu_cuda,
    gpu_vulkan,
    ane,
    cpu,
};

pub const OverheadModel = struct {
    per_group_overhead_us: f32,
    per_op_overhead_us: f32,
    concurrent_queues: u8, // how many ops can overlap across queues

    /// Total dispatch overhead for a group of N ops on this unit.
    pub fn totalOverhead(self: OverheadModel, n_ops: u32) f32 {
        const n: f32 = @floatFromInt(n_ops);
        return self.per_group_overhead_us + n * self.per_op_overhead_us;
    }

    /// Break-even: batching N ops saves how much overhead?
    /// In "per-op dispatch" mode each op IS its own group (no per_op bonus);
    /// in batched mode, one group + N × per_op.
    /// Sequential = N × per_group
    /// Batched = per_group + N × per_op
    /// Savings = (N - 1) × per_group - N × per_op
    pub fn batchingSavingsUs(self: OverheadModel, n_ops: u32) f32 {
        if (n_ops == 0) return 0;
        const n: f32 = @floatFromInt(n_ops);
        return (n - 1.0) * self.per_group_overhead_us - n * self.per_op_overhead_us;
    }
};

pub fn defaultModel(unit: ComputeUnit) OverheadModel {
    return switch (unit) {
        .gpu_metal => .{
            .per_group_overhead_us = 14.0,
            .per_op_overhead_us = 2.0,
            .concurrent_queues = 2,
        },
        .gpu_cuda => .{
            // CUDA stream dispatch ~5 μs host + ~1 μs per kernel launch.
            .per_group_overhead_us = 5.0,
            .per_op_overhead_us = 1.0,
            .concurrent_queues = 4,
        },
        .gpu_vulkan => .{
            .per_group_overhead_us = 20.0, // command buffer overhead higher
            .per_op_overhead_us = 3.0,
            .concurrent_queues = 2,
        },
        .ane => .{
            .per_group_overhead_us = 300.0,
            .per_op_overhead_us = 0.0,
            .concurrent_queues = 1, // ANE is single-queue per CoreML doc
        },
        .cpu => .{
            .per_group_overhead_us = 0.0,
            .per_op_overhead_us = 0.0,
            .concurrent_queues = 1,
        },
    };
}

test "dispatch_group_model: GPU Metal overhead matches doc 167" {
    const m = defaultModel(.gpu_metal);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), m.per_group_overhead_us, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), m.per_op_overhead_us, 0.001);
    // 8 ops: sequential vs batched
    // sequential: 8 × 14 = 112 μs (each op is own group, no per_op overhead)
    // batched: 14 + 8×2 = 30 μs → savings 82 μs
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), m.totalOverhead(8), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 82.0), m.batchingSavingsUs(8), 0.001);
}

test "dispatch_group_model: ANE 300us overhead dominates for tiny ops" {
    const m = defaultModel(.ane);
    // 1 op: 300 μs overhead. Useless for anything < 300 μs of compute.
    try std.testing.expectApproxEqAbs(@as(f32, 300.0), m.totalOverhead(1), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 300.0), m.totalOverhead(4), 0.001); // N=4 still 300 (per_op=0)
    // Batching 4 ops saves 3 × 300 - 0 = 900 μs
    try std.testing.expectApproxEqAbs(@as(f32, 900.0), m.batchingSavingsUs(4), 0.001);
}

test "dispatch_group_model: CPU has zero dispatch overhead" {
    const m = defaultModel(.cpu);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), m.totalOverhead(100), 0.001);
}

test "dispatch_group_model: CUDA lighter than Metal per-group" {
    const metal = defaultModel(.gpu_metal);
    const cuda = defaultModel(.gpu_cuda);
    try std.testing.expect(cuda.per_group_overhead_us < metal.per_group_overhead_us);
}
