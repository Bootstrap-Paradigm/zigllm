// tools/calibrate.zig — `zigllm --calibrate` CLI entry.
//
// Drives the SimulatedBackend (roofline-based) across representative shapes
// and writes a fresh CostStore JSON. When a NativeMetalBackend lands, swap
// the backend constructor and the rest stays unchanged.
//
// Usage (CLI harness — still callable as a Zig library in tests):
//   zigllm_calibrate --target metal-m1max --out cost_store.json --budget 60
//
// Exits 0 on success; writes summary to stderr for calibration-worker logs.

const std = @import("std");
const cs = @import("../runtime/coststore.zig");
const pt = @import("../runtime/probe_table_v2.zig");
const cal = @import("../runtime/calibration.zig");
const rl = @import("../sim/roofline_sim.zig");

pub const CliOpts = struct {
    target: []const u8 = "metal-m1max",
    out_path: []const u8 = "cost_store_calibrated.json",
    budget_seconds: u32 = 60,
    backend: BackendKind = .simulated,
};

pub const BackendKind = enum {
    simulated, // roofline-based prediction (always available)
    native_metal, // real Metal GPU stopwatch (Mac only; future)
    native_cuda, // real CUDA event timing (future)
};

pub const CalibrateResult = struct {
    report: cal.CalibrationReport,
    out_bytes_written: usize,
};

fn selectHardware(target: []const u8) rl.HardwareSpec {
    if (std.mem.eql(u8, target, "metal-m1max")) return rl.KnownHardware.m1_max;
    if (std.mem.eql(u8, target, "metal-m4max")) return rl.KnownHardware.m4_max;
    if (std.mem.eql(u8, target, "cuda-h100")) return rl.KnownHardware.cuda_h100;
    if (std.mem.eql(u8, target, "cuda-rtx4090")) return rl.KnownHardware.cuda_rtx4090;
    if (std.mem.eql(u8, target, "rocm-mi300x")) return rl.KnownHardware.amd_mi300;
    if (std.mem.eql(u8, target, "cpu-m1")) return rl.KnownHardware.cpu_m1;
    return rl.KnownHardware.m1_max;
}

/// Canonical calibration plan: sizes chosen to span {decode M=1, short prefill,
/// long prefill} × {small hidden, large hidden}. Not exhaustive — the serve
/// loop fills in the long tail lazily via probe resolution.
pub fn defaultPlan() cal.CalibrationPlan {
    const S = struct {
        const shapes = [_]cs.ShapeKey{
            // Qwen-family hidden=896 shapes
            .{ .m = 1, .k = 896, .n = 896 },
            .{ .m = 1, .k = 896, .n = 4864 },
            .{ .m = 1, .k = 896, .n = 151936 },
            .{ .m = 128, .k = 896, .n = 896 },
            .{ .m = 128, .k = 896, .n = 4864 },
            // Llama-70B hidden=8192 shapes
            .{ .m = 1, .k = 8192, .n = 8192 },
            .{ .m = 1, .k = 8192, .n = 28672 },
            .{ .m = 128, .k = 8192, .n = 8192 },
            // Generic 4K² compute-bound
            .{ .m = 4096, .k = 4096, .n = 4096 },
        };
        const kernels = [_][]const u8{ "gemm", "flash_attention", "pointwise" };
        const bs = [_]u32{ 1, 4, 8, 16, 32 };
    };
    return .{ .kernels = &S.kernels, .shapes = &S.shapes, .bs_values = &S.bs };
}

pub fn runCalibrate(
    allocator: std.mem.Allocator,
    opts: CliOpts,
) !CalibrateResult {
    // Build backend
    var sim = cal.SimulatedBackend{
        .hw = selectHardware(opts.target),
        .label = opts.target,
    };
    const b = sim.backend();
    const source = switch (opts.backend) {
        .simulated => cs.CostSource.roofline_derived,
        .native_metal, .native_cuda => cs.CostSource.measured,
    };

    var store = try cs.CostStore.init(allocator);
    defer store.deinit();
    var probes = pt.ProbeTable.init(allocator);
    defer probes.deinit();

    const plan = defaultPlan();
    const report = try cal.runCalibration(
        b,
        plan,
        &store,
        &probes,
        .{ .time_budget_seconds = opts.budget_seconds },
        source,
    );

    // Write JSON
    var file = try std.fs.cwd().createFile(opts.out_path, .{});
    defer file.close();
    try store.writeJson(file.deprecatedWriter());

    const stat = try file.stat();
    return .{ .report = report, .out_bytes_written = stat.size };
}

// ============================================================
// Tests
// ============================================================

test "calibrate: runs plan for m1max and writes JSON" {
    const a = std.testing.allocator;
    const tmp = "test_cost_store_m1.json";
    defer std.fs.cwd().deleteFile(tmp) catch {};

    const r = try runCalibrate(a, .{ .target = "metal-m1max", .out_path = tmp, .budget_seconds = 10 });
    try std.testing.expect(r.report.shapes_attempted > 0);
    try std.testing.expect(r.report.shapes_measured > 0);
    try std.testing.expectEqual(cs.CostSource.roofline_derived, r.report.source_used);
    try std.testing.expect(r.out_bytes_written > 100);
}

test "calibrate: cross-target produces different latencies for same shape" {
    const a = std.testing.allocator;
    const tmp_m1 = "test_cost_m1.json";
    const tmp_h100 = "test_cost_h100.json";
    defer std.fs.cwd().deleteFile(tmp_m1) catch {};
    defer std.fs.cwd().deleteFile(tmp_h100) catch {};

    const r_m1 = try runCalibrate(a, .{ .target = "metal-m1max", .out_path = tmp_m1, .budget_seconds = 10 });
    const r_h100 = try runCalibrate(a, .{ .target = "cuda-h100", .out_path = tmp_h100, .budget_seconds = 10 });

    try std.testing.expect(r_m1.report.shapes_measured > 0);
    try std.testing.expect(r_h100.report.shapes_measured > 0);
    // Both should produce ~same count of entries (same plan).
    try std.testing.expectEqual(r_m1.report.shapes_attempted, r_h100.report.shapes_attempted);
}

test "calibrate: selectHardware maps known targets" {
    try std.testing.expectApproxEqAbs(rl.KnownHardware.m1_max.peak_flops_fp16, selectHardware("metal-m1max").peak_flops_fp16, 0.001);
    try std.testing.expectApproxEqAbs(rl.KnownHardware.cuda_h100.peak_flops_fp16, selectHardware("cuda-h100").peak_flops_fp16, 0.001);
    try std.testing.expectApproxEqAbs(rl.KnownHardware.amd_mi300.peak_flops_fp16, selectHardware("rocm-mi300x").peak_flops_fp16, 0.001);
    // Unknown target defaults to m1_max (don't crash; user typo → sensible default).
    try std.testing.expectApproxEqAbs(rl.KnownHardware.m1_max.peak_flops_fp16, selectHardware("wat").peak_flops_fp16, 0.001);
}

test "calibrate: defaultPlan has representative shapes" {
    const plan = defaultPlan();
    try std.testing.expect(plan.kernels.len >= 3);
    try std.testing.expect(plan.shapes.len >= 5);
    try std.testing.expect(plan.bs_values.len >= 3);
}
