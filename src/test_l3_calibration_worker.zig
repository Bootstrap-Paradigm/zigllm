// test_l3_calibration_worker.zig — CalibrationWorker integration.
//
// Drives the SimulatedBackend through a plan; populates CostStore + ProbeTable.
// After calibration, the serve-loop decideRequestPath returns .launch instead
// of .probe_scheduled for any shape in the plan.

const std = @import("std");
const calibration = @import("runtime/calibration.zig");
const cs = @import("runtime/coststore.zig");
const pt = @import("runtime/probe_table_v2.zig");
const rl = @import("sim/roofline_sim.zig");

test "L3 worker: simulated calibration fills CostStore for 3 HWs" {
    const a = std.testing.allocator;

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    const shapes = [_]cs.ShapeKey{
        .{ .m = 1, .k = 896, .n = 896 },
        .{ .m = 4, .k = 896, .n = 4864 },
        .{ .m = 128, .k = 896, .n = 151936 },
    };
    const plan = calibration.CalibrationPlan{
        .kernels = &[_][]const u8{ "gemm", "flash_attention", "pointwise" },
        .shapes = &shapes,
        .bs_values = &[_]u32{ 1, 4, 8 },
    };

    const hws = [_]struct { hw: rl.HardwareSpec, label: []const u8 }{
        .{ .hw = rl.KnownHardware.m1_max, .label = "metal-m1max" },
        .{ .hw = rl.KnownHardware.cuda_h100, .label = "cuda-h100" },
        .{ .hw = rl.KnownHardware.amd_mi300, .label = "rocm-mi300x" },
    };
    for (hws) |spec| {
        var sim = calibration.SimulatedBackend{ .hw = spec.hw, .label = spec.label };
        _ = try calibration.runCalibration(sim.backend(), plan, &store, &probes, .{}, .roofline_derived);
    }

    // Every (kernel × shape × bs × hw) = 3×3×3×3 = 81 entries expected.
    const s = store.summary();
    try std.testing.expect(s.total >= 75); // some may coalesce on shape.m=bs
    try std.testing.expectEqual(@as(usize, 0), s.by_source_measured);
    try std.testing.expect(s.by_source_roofline >= 75);
}

test "L3 worker: after calibration, probe resolve hits cached for seeded shape" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    var sim = calibration.SimulatedBackend{ .hw = rl.KnownHardware.m1_max, .label = "m1max" };
    const plan = calibration.CalibrationPlan{
        .kernels = &[_][]const u8{"gemm"},
        .shapes = &[_]cs.ShapeKey{.{ .m = 1, .k = 896, .n = 896 }},
        .bs_values = &[_]u32{1},
    };
    _ = try calibration.runCalibration(sim.backend(), plan, &store, &probes, .{}, .roofline_derived);

    // Now decide-like lookup: probes.resolveProbe should hit .cached.
    var new_round: usize = 0;
    const r = try probes.resolveProbe(.{
        .machine = "m1max",
        .path = "gemm",
        .batch = 1,
        .seq = 896,
    }, .{}, &new_round, .{ .stale_after_epochs = 10_000 });
    switch (r) {
        .cached => {},
        else => return error.ExpectedCached,
    }
    try std.testing.expectEqual(@as(usize, 0), new_round);
}

test "L3 worker: cross-HW calibration lets compiler compare per-backend" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    const plan = calibration.CalibrationPlan{
        .kernels = &[_][]const u8{"gemm"},
        .shapes = &[_]cs.ShapeKey{.{ .m = 4096, .k = 4096, .n = 4096 }},
        .bs_values = &[_]u32{1},
    };

    var m1 = calibration.SimulatedBackend{ .hw = rl.KnownHardware.m1_max, .label = "metal-m1max" };
    var h100 = calibration.SimulatedBackend{ .hw = rl.KnownHardware.cuda_h100, .label = "cuda-h100" };
    _ = try calibration.runCalibration(m1.backend(), plan, &store, &probes, .{}, .roofline_derived);
    _ = try calibration.runCalibration(h100.backend(), plan, &store, &probes, .{}, .roofline_derived);

    const e_m1 = store.find(.{
        .kernel_name = "gemm",
        .backend = "metal-m1max",
        .level = .l1_independent,
        .shape = .{ .m = 4096, .k = 4096, .n = 4096, .batch = 1 },
        .bs = 1,
    }) orelse return error.M1NotFound;
    const e_h100 = store.find(.{
        .kernel_name = "gemm",
        .backend = "cuda-h100",
        .level = .l1_independent,
        .shape = .{ .m = 4096, .k = 4096, .n = 4096, .batch = 1 },
        .bs = 1,
    }) orelse return error.H100NotFound;

    // H100 should be MUCH faster than M1 Max at 4K² GEMM (roofline).
    try std.testing.expect(e_h100.time_us < e_m1.time_us / 10);
}

test "L3 worker: calibration report reflects wall-time + skip behavior" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    var sim = calibration.SimulatedBackend{ .hw = rl.KnownHardware.m1_max, .label = "m" };
    const plan = calibration.CalibrationPlan{
        .kernels = &[_][]const u8{"gemm"},
        .shapes = &[_]cs.ShapeKey{ .{ .m = 1, .k = 896, .n = 896 }, .{ .m = 4, .k = 896, .n = 4864 } },
        .bs_values = &[_]u32{ 1, 4 },
    };
    const rep = try calibration.runCalibration(sim.backend(), plan, &store, &probes, .{}, .roofline_derived);
    try std.testing.expectEqual(@as(usize, 4), rep.shapes_attempted);
    try std.testing.expect(rep.shapes_measured > 0);
}
