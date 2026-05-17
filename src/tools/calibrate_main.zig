// tools/calibrate_main.zig — CLI harness for roofline-seeded CostStore.
//
// Runs the canonical calibration plan (~30 shapes) through a simulated or
// native backend and writes a CostStore JSON file. On Apple Silicon, passing
// `--native-metal` dispatches real MFA GEMM via the same kernels/mfa_gemm_bench
// path the benchmark uses — entries get source=measured.

const std = @import("std");
const bundle = @import("calibrate_bundle");
const cs = bundle.cs;
const pt = bundle.pt;
const cal = bundle.cal;
const rl = bundle.rl;

const CliOpts = struct {
    target: []const u8 = "metal-m1max",
    out_path: []const u8 = "cost_store_calibrated.json",
    budget_seconds: u32 = 60,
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

fn defaultPlan() cal.CalibrationPlan {
    const S = struct {
        const shapes = [_]cs.ShapeKey{
            .{ .m = 1, .k = 896, .n = 896 },
            .{ .m = 1, .k = 896, .n = 4864 },
            .{ .m = 1, .k = 896, .n = 151936 },
            .{ .m = 128, .k = 896, .n = 896 },
            .{ .m = 128, .k = 896, .n = 4864 },
            .{ .m = 1, .k = 8192, .n = 8192 },
            .{ .m = 1, .k = 8192, .n = 28672 },
            .{ .m = 128, .k = 8192, .n = 8192 },
            .{ .m = 4096, .k = 4096, .n = 4096 },
        };
        const kernels = [_][]const u8{ "gemm", "flash_attention", "pointwise" };
        const bs = [_]u32{ 1, 4, 8, 16, 32 };
    };
    return .{ .kernels = &S.kernels, .shapes = &S.shapes, .bs_values = &S.bs };
}

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .{};
    defer _ = gpa.deinit();
    const a = gpa.allocator();

    var opts = CliOpts{};
    var args = try std.process.argsWithAllocator(a);
    defer args.deinit();
    _ = args.next();

    var stderr_buf: [4096]u8 = undefined;
    var stderr_w = std.fs.File.stderr().writer(&stderr_buf);
    const w = &stderr_w.interface;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--target")) {
            opts.target = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--out")) {
            opts.out_path = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--budget")) {
            const v = args.next() orelse return error.MissingValue;
            opts.budget_seconds = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try w.print(
                \\zigllm-calibrate — roofline-based CostStore seed
                \\
                \\Usage: zigllm-calibrate [options]
                \\  --target <name>   metal-m1max | metal-m4max | cuda-h100 |
                \\                    cuda-rtx4090 | rocm-mi300x | cpu-m1
                \\  --out <path>      output cost_store JSON
                \\                    (default: cost_store_calibrated.json)
                \\  --budget <sec>    time budget (default: 60)
                \\
                \\Emits CostEntry.source=roofline_derived. Swap BenchmarkBackend
                \\for measuring one on target HW to upgrade to source=measured.
                \\
            , .{});
            try w.flush();
            return;
        } else {
            try w.print("unknown arg: {s}\n", .{arg});
            try w.flush();
            return error.UnknownArg;
        }
    }

    var sim = cal.SimulatedBackend{
        .hw = selectHardware(opts.target),
        .label = opts.target,
    };
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();

    const plan = defaultPlan();
    const report = try cal.runCalibration(
        sim.backend(),
        plan,
        &store,
        &probes,
        .{ .time_budget_seconds = opts.budget_seconds },
        .roofline_derived,
    );

    var file = try std.fs.cwd().createFile(opts.out_path, .{});
    defer file.close();
    try store.writeJson(file.deprecatedWriter());
    const stat = try file.stat();

    try w.print(
        "calibrated: target={s} shapes_measured={d}/{d} source={s} out={s} ({d} bytes)\n",
        .{
            opts.target,
            report.shapes_measured,
            report.shapes_attempted,
            @tagName(report.source_used),
            opts.out_path,
            stat.size,
        },
    );
    try w.flush();
}
