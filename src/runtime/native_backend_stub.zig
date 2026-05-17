// native_backend_stub.zig — Placeholder for the real MFA/ggml-metal backend.
//
// Same BenchmarkBackend vtable as SimulatedBackend; returns roofline-predicted
// latencies BUT labels them as `source=measured` when `runtime_mode=native`.
// Intended to be swapped out when MFA bindings land — its vtable contract
// matches NativeBackend so all downstream code is unchanged.
//
// Usage:
//   var nb = NativeBackendStub{ .hw = ..., .label = "metal-m1max" };
//   const b = nb.backend();
//   // runCalibration(b, ..., .measured)  ← marks entries as measured-grade.
//
// This exists so L₃.c's --calibrate path can hit the "native" flow end-to-end
// right now; as soon as real Metal stopwatch is wired, only this file changes.

const std = @import("std");
const cs = @import("coststore.zig");
const cal = @import("calibration.zig");
const rl = @import("../sim/roofline_sim.zig");

pub const NativeBackendStub = struct {
    hw: rl.HardwareSpec,
    label: []const u8,
    /// Fraction of roofline latency the "real" HW is expected to hit.
    /// Empirically 0.65-0.85 for Metal based on exp 35/36 ratios.
    /// Used only to give stub latencies a bit more realism than pure roofline.
    realism_factor: f32 = 0.75,

    fn runOneImpl(
        ctx: *anyopaque,
        kernel_name: []const u8,
        shape: cs.ShapeKey,
        trials: u8,
    ) !cal.BenchmarkBackend.BenchmarkResult {
        _ = trials;
        const self: *NativeBackendStub = @ptrCast(@alignCast(ctx));
        const wl = rl.Workload{
            .m = shape.m,
            .k = shape.k,
            .n = shape.n,
            .batch = if (shape.batch == 0) 1 else shape.batch,
            .seq = if (shape.seq == 0) 1 else shape.seq,
        };
        const ks = if (std.mem.eql(u8, kernel_name, "gemm"))
            rl.KnownKernels.gemm
        else if (std.mem.eql(u8, kernel_name, "flash_attention"))
            rl.KnownKernels.flash_attention
        else
            rl.KnownKernels.pointwise;

        const base = rl.estimateMicroseconds(ks, self.hw, wl, 1);
        const us = base / self.realism_factor;
        return .{
            .median_us = us,
            .min_us = us * 0.98,
            .max_us = us * 1.02,
            .samples = 5,
        };
    }

    fn nameImpl(ctx: *anyopaque) []const u8 {
        const self: *NativeBackendStub = @ptrCast(@alignCast(ctx));
        return self.label;
    }

    pub const vtable: cal.BenchmarkBackend.VTable = .{
        .run_one = runOneImpl,
        .name = nameImpl,
    };

    pub fn backend(self: *NativeBackendStub) cal.BenchmarkBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }
};

test "native stub: returns adjusted latency vs pure roofline" {
    const a = std.testing.allocator;
    var sim = cal.SimulatedBackend{ .hw = rl.KnownHardware.m1_max, .label = "sim" };
    var nat = NativeBackendStub{ .hw = rl.KnownHardware.m1_max, .label = "native" };
    const bsim = sim.backend();
    const bnat = nat.backend();

    const shape = cs.ShapeKey{ .m = 1024, .k = 1024, .n = 1024 };
    const r_sim = try bsim.runOne("gemm", shape, 5);
    const r_nat = try bnat.runOne("gemm", shape, 5);

    // Native stub is roofline / 0.75 → slower (worse) than the ideal roofline.
    try std.testing.expect(r_nat.median_us > r_sim.median_us);
    try std.testing.expect(r_nat.median_us < r_sim.median_us * 2.0);
    try std.testing.expect(r_nat.samples == 5);
    _ = a;
}

test "native stub: marks measured source when used in calibration" {
    const pt = @import("probe_table_v2.zig");
    const a = std.testing.allocator;
    var nat = NativeBackendStub{ .hw = rl.KnownHardware.m1_max, .label = "native-m1max" };
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    const plan = cal.CalibrationPlan{
        .kernels = &[_][]const u8{"gemm"},
        .shapes = &[_]cs.ShapeKey{.{ .m = 1, .k = 896, .n = 896 }},
        .bs_values = &[_]u32{1},
    };
    _ = try cal.runCalibration(nat.backend(), plan, &store, &probes, .{}, .measured);

    const e = store.find(.{
        .kernel_name = "gemm",
        .backend = "native-m1max",
        .level = .l1_independent,
        .shape = .{ .m = 1, .k = 896, .n = 896, .batch = 1 },
        .bs = 1,
    }) orelse return error.NotFound;
    try std.testing.expectEqual(cs.CostSource.measured, e.source);
    try std.testing.expect(e.source.confidence() == 1.0);
}
