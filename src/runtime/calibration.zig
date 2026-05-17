// calibration.zig — CalibrationWorker drives a BenchmarkBackend through
// a representative (PCKC × shape) matrix, marks the ProbeTable, and upserts
// into the CostStore.
//
// Pluggable BenchmarkBackend interface:
//   .runOne(kernel_name, shape) !latency_us
//
// Two implementations in this codebase:
//   SimulatedBackend — uses roofline_sim; source=roofline_derived or simulated.
//   NativeMetalBackend (stub) — will bind to MFA/ggml-metal when built on Mac.

const std = @import("std");
const cs = @import("coststore.zig");
const pt = @import("probe_table_v2.zig");
const rl = @import("../sim/roofline_sim.zig");

/// Abstract benchmark driver. runOne must be idempotent and honor `trials`
/// (caller requests a median of N). Implementations own device/state setup.
pub const BenchmarkBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        run_one: *const fn (ctx: *anyopaque, kernel_name: []const u8, shape: cs.ShapeKey, trials: u8) anyerror!BenchmarkResult,
        name: *const fn (ctx: *anyopaque) []const u8,
    };

    pub const BenchmarkResult = struct {
        median_us: f32,
        min_us: f32,
        max_us: f32,
        samples: u8,
    };

    pub fn runOne(self: BenchmarkBackend, kernel_name: []const u8, shape: cs.ShapeKey, trials: u8) !BenchmarkResult {
        return self.vtable.run_one(self.ptr, kernel_name, shape, trials);
    }
    pub fn name(self: BenchmarkBackend) []const u8 {
        return self.vtable.name(self.ptr);
    }
};

/// Simulated backend: uses the roofline simulator to produce a "measurement".
/// Marked as `.roofline_derived` in the CostStore (not `.measured`) so the
/// confidence ordering surfaces this honestly.
pub const SimulatedBackend = struct {
    hw: rl.HardwareSpec,
    label: []const u8,

    fn runOneImpl(
        ctx: *anyopaque,
        kernel_name: []const u8,
        shape: cs.ShapeKey,
        trials: u8,
    ) !BenchmarkBackend.BenchmarkResult {
        _ = trials;
        const self: *SimulatedBackend = @ptrCast(@alignCast(ctx));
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

        const us = rl.estimateMicroseconds(ks, self.hw, wl, 1);
        return .{
            .median_us = us,
            .min_us = us,
            .max_us = us,
            .samples = 1,
        };
    }

    fn nameImpl(ctx: *anyopaque) []const u8 {
        const self: *SimulatedBackend = @ptrCast(@alignCast(ctx));
        return self.label;
    }

    pub const vtable: BenchmarkBackend.VTable = .{
        .run_one = runOneImpl,
        .name = nameImpl,
    };

    pub fn backend(self: *SimulatedBackend) BenchmarkBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }
};

pub const CalibrationPolicy = struct {
    trials_per_shape: u8 = 5, // median of N (doc 137:165)
    stale_after_epochs: u32 = 1000,
    max_new_per_round: u8 = 64, // calibration session can be aggressive
    /// Upper bound on total probes to run; stops calibration for time budget.
    time_budget_seconds: u32 = 60,
};

pub const CalibrationPlan = struct {
    kernels: []const []const u8,
    shapes: []const cs.ShapeKey,
    bs_values: []const u32 = &.{ 1, 4, 8, 16, 32 },
};

pub const CalibrationReport = struct {
    shapes_attempted: usize,
    shapes_measured: usize,
    shapes_skipped: usize,
    total_time_us: f64,
    source_used: cs.CostSource,
    backend_name: []const u8,
};

/// Run the calibration plan: for each (kernel × shape × bs), run the
/// BenchmarkBackend, mark the ProbeTable, and upsert the CostStore entry.
/// Returns a summary report.
pub fn runCalibration(
    backend: BenchmarkBackend,
    plan: CalibrationPlan,
    store: *cs.CostStore,
    probes: *pt.ProbeTable,
    policy: CalibrationPolicy,
    source: cs.CostSource,
) !CalibrationReport {
    var report = CalibrationReport{
        .shapes_attempted = 0,
        .shapes_measured = 0,
        .shapes_skipped = 0,
        .total_time_us = 0,
        .source_used = source,
        .backend_name = backend.name(),
    };

    const start_ns = std.time.nanoTimestamp();
    const budget_ns: i128 = @as(i128, @intCast(policy.time_budget_seconds)) * std.time.ns_per_s;

    for (plan.kernels) |kn| {
        for (plan.shapes) |shape| {
            for (plan.bs_values) |bs| {
                report.shapes_attempted += 1;

                // Budget gate: stop if we've used up our wall-time budget.
                const elapsed = std.time.nanoTimestamp() - start_ns;
                if (elapsed > budget_ns) {
                    report.shapes_skipped += 1;
                    continue;
                }

                var shape_with_bs = shape;
                if (shape_with_bs.batch == 0) shape_with_bs.batch = bs;
                shape_with_bs.m = if (shape.m == 0) bs else shape.m;

                const r = backend.runOne(kn, shape_with_bs, policy.trials_per_shape) catch {
                    report.shapes_skipped += 1;
                    continue;
                };
                report.shapes_measured += 1;
                report.total_time_us += r.median_us;

                try store.upsert(.{
                    .key = .{
                        .kernel_name = kn,
                        .backend = backend.name(),
                        .level = .l1_independent,
                        .shape = shape_with_bs,
                        .bs = bs,
                    },
                    .time_us = r.median_us,
                    .source = source,
                    .samples = r.samples,
                    .bs = bs,
                    .native_ms = r.median_us / 1000.0,
                });

                try probes.markMeasured(.{
                    .machine = backend.name(),
                    .path = kn,
                    .batch = bs,
                    .seq = shape.k,
                }, r.median_us);
            }
        }
    }

    return report;
}

test "calibration: SimulatedBackend produces entries for a small plan" {
    const a = std.testing.allocator;

    var sim = SimulatedBackend{
        .hw = rl.KnownHardware.m1_max,
        .label = "metal-m1max",
    };
    const b = sim.backend();

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    const plan = CalibrationPlan{
        .kernels = &[_][]const u8{ "gemm", "flash_attention" },
        .shapes = &[_]cs.ShapeKey{
            .{ .m = 1, .k = 896, .n = 896 },
            .{ .m = 4, .k = 896, .n = 896 },
        },
        .bs_values = &[_]u32{ 1, 4 },
    };
    const rep = try runCalibration(b, plan, &store, &probes, .{}, .roofline_derived);

    try std.testing.expectEqual(@as(usize, 8), rep.shapes_attempted);
    try std.testing.expect(rep.shapes_measured > 0);
    try std.testing.expectEqualStrings("metal-m1max", rep.backend_name);
    try std.testing.expectEqual(cs.CostSource.roofline_derived, rep.source_used);

    // Every (kernel × shape × bs) should appear in the store.
    const q = store.find(.{
        .kernel_name = "gemm",
        .backend = "metal-m1max",
        .level = .l1_independent,
        .shape = .{ .m = 1, .k = 896, .n = 896, .batch = 1 },
        .bs = 1,
    });
    try std.testing.expect(q != null);
}

test "calibration: time budget stops early when exceeded" {
    const a = std.testing.allocator;
    var sim = SimulatedBackend{ .hw = rl.KnownHardware.m1_max, .label = "m" };
    const b = sim.backend();

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    // Huge plan + zero budget → all get skipped (or just the first couple pass).
    const many: [50]cs.ShapeKey = blk: {
        var arr: [50]cs.ShapeKey = undefined;
        var i: usize = 0;
        while (i < arr.len) : (i += 1) arr[i] = .{ .m = @intCast(i + 1), .k = 896, .n = 896 };
        break :blk arr;
    };
    const plan = CalibrationPlan{
        .kernels = &[_][]const u8{"gemm"},
        .shapes = &many,
        .bs_values = &[_]u32{ 1, 2, 4, 8 },
    };
    const rep = try runCalibration(b, plan, &store, &probes, .{ .time_budget_seconds = 0 }, .roofline_derived);
    try std.testing.expectEqual(@as(usize, 200), rep.shapes_attempted); // 50 × 4
    // With 0 seconds budget, nearly all get skipped. At least measured << attempted.
    try std.testing.expect(rep.shapes_skipped > rep.shapes_measured);
}

test "calibration: simulated source confidence lower than measured" {
    const a = std.testing.allocator;
    var sim = SimulatedBackend{ .hw = rl.KnownHardware.m1_max, .label = "m" };
    const b = sim.backend();
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    const plan = CalibrationPlan{
        .kernels = &[_][]const u8{"gemm"},
        .shapes = &[_]cs.ShapeKey{.{ .m = 1, .k = 896, .n = 896 }},
        .bs_values = &[_]u32{1},
    };
    _ = try runCalibration(b, plan, &store, &probes, .{}, .roofline_derived);

    const e = store.find(.{
        .kernel_name = "gemm",
        .backend = "m",
        .level = .l1_independent,
        .shape = .{ .m = 1, .k = 896, .n = 896, .batch = 1 },
        .bs = 1,
    }) orelse return error.NotFound;
    try std.testing.expectEqual(cs.CostSource.roofline_derived, e.source);
    // roofline_derived < measured confidence
    try std.testing.expect(e.source.confidence() < cs.CostSource.measured.confidence());
}
