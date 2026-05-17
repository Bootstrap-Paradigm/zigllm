// bench_lifecycle_main.zig — microbenchmark for Lifecycle(Spec) overhead.
//
// Purpose: quantify the framework overhead of pushing a request through the
// generic 5-state typed lifecycle (Raw → Parsed → Admitted → Scheduled →
// Completed) vs an unstructured inline equivalent that performs the same
// allocations + frees without the phantom-state wrappers.
//
// Cases:
//   1. inline_baseline       — 5-step sequence, raw alloc/free, no states.
//   2. lifecycle_happy_path  — full Raw→…→Completed→cleanup via template.
//   3. lifecycle_abort_parsed   — Raw → parse → abort.
//   4. lifecycle_abort_admitted — Raw → parse → admit → abort.
//   5. lifecycle_hook_overhead — happy path + 1 registered cleanup hook.
//
// Output: aligned text table to stdout; optional JSON via `--json <path>`.

const std = @import("std");
const rl = @import("request_lifecycle");

const DEFAULT_ITERS: u32 = 100_000;

// ---------------------------------------------------------------------------
// MinSpec — the trimmest Spec that still exercises every lifecycle seam.
// ---------------------------------------------------------------------------

const MinSpec = struct {
    pub const RawData = []u8;
    pub const ParsedData = []u32;
    pub const AdmissionHandle = struct { slot: u32 };
    pub const ScheduleHandle = struct { session: u64 };

    pub const ParseError = error{ ParseFail, OutOfMemory };
    pub const AdmitError = error{ AdmitFail, OutOfMemory };
    pub const ScheduleError = error{ ScheduleFail, OutOfMemory };

    pub const ParseDeps = struct {};
    pub const AdmissionDeps = struct {};
    pub const ScheduleDeps = struct {};

    pub fn parse_fn(deps: ParseDeps, allocator: std.mem.Allocator, raw: RawData) ParseError!ParsedData {
        _ = deps;
        _ = raw;
        return allocator.alloc(u32, 4) catch return error.OutOfMemory;
    }

    pub fn admit_fn(deps: AdmissionDeps, parsed: *const ParsedData) AdmitError!AdmissionHandle {
        _ = deps;
        _ = parsed;
        return .{ .slot = 7 };
    }

    pub fn schedule_fn(deps: ScheduleDeps, parsed: *const ParsedData, admission: *const AdmissionHandle) ScheduleError!ScheduleHandle {
        _ = deps;
        _ = parsed;
        _ = admission;
        return .{ .session = 0xdeadbeef };
    }

    pub fn release_raw_data(allocator: std.mem.Allocator, raw: RawData) void {
        allocator.free(raw);
    }
    pub fn release_parsed_data(allocator: std.mem.Allocator, parsed: ParsedData) void {
        allocator.free(parsed);
    }
    pub fn release_admission(deps: AdmissionDeps, handle: AdmissionHandle, tokens_written: u32) void {
        _ = deps;
        _ = handle;
        _ = tokens_written;
    }
    pub fn release_schedule(deps: ScheduleDeps, handle: ScheduleHandle) void {
        _ = deps;
        _ = handle;
    }
};

const Life = rl.Lifecycle(MinSpec);

// ---------------------------------------------------------------------------
// Result record.
// ---------------------------------------------------------------------------

const Result = struct {
    name: []const u8,
    iters: u32,
    total_ns: u64,

    fn nsPerIter(self: Result) f64 {
        return @as(f64, @floatFromInt(self.total_ns)) / @as(f64, @floatFromInt(self.iters));
    }
    fn opsPerSec(self: Result) f64 {
        if (self.total_ns == 0) return std.math.inf(f64);
        return @as(f64, @floatFromInt(self.iters)) * 1_000_000_000.0 /
            @as(f64, @floatFromInt(self.total_ns));
    }
};

// ---------------------------------------------------------------------------
// Case 1 — inline baseline. Same alloc/free shape as the lifecycle path,
//          no state-machine wrappers, no vtable-struct plumbing.
// ---------------------------------------------------------------------------

fn inlineBaseline(alloc: std.mem.Allocator) !void {
    // (1) produce RawData
    const raw = try alloc.dupe(u8, "hello");
    // (2) "parse" — produce ParsedData
    const parsed = try alloc.alloc(u32, 4);
    // (3) "admit" — stack value
    const admission: MinSpec.AdmissionHandle = .{ .slot = 7 };
    // (4) "schedule" — stack value
    const schedule_handle: MinSpec.ScheduleHandle = .{ .session = 0xdeadbeef };
    // (5) cleanup in LIFO order
    _ = admission;
    _ = schedule_handle;
    alloc.free(parsed);
    alloc.free(raw);
}

// ---------------------------------------------------------------------------
// Case 2 — lifecycle happy path.
// ---------------------------------------------------------------------------

fn lifecycleHappyPath(alloc: std.mem.Allocator) !void {
    const body = try alloc.dupe(u8, "hello");
    const raw: Life.Raw = .{
        .id = .{},
        .data = body,
        .allocator = alloc,
    };
    const parsed = try raw.parse(.{});
    const admitted = try parsed.admit(.{});
    const scheduled = try admitted.schedule(.{});
    const completed = scheduled.complete(.success);
    completed.cleanup();
}

// ---------------------------------------------------------------------------
// Case 3 — abort at Parsed.
// ---------------------------------------------------------------------------

fn lifecycleAbortParsed(alloc: std.mem.Allocator) !void {
    const body = try alloc.dupe(u8, "hello");
    const raw: Life.Raw = .{
        .id = .{},
        .data = body,
        .allocator = alloc,
    };
    const parsed = try raw.parse(.{});
    const completed = parsed.abort(.aborted_client);
    completed.cleanup();
}

// ---------------------------------------------------------------------------
// Case 4 — abort at Admitted.
// ---------------------------------------------------------------------------

fn lifecycleAbortAdmitted(alloc: std.mem.Allocator) !void {
    const body = try alloc.dupe(u8, "hello");
    const raw: Life.Raw = .{
        .id = .{},
        .data = body,
        .allocator = alloc,
    };
    const parsed = try raw.parse(.{});
    const admitted = try parsed.admit(.{});
    const completed = admitted.abort(.timeout);
    completed.cleanup();
}

// ---------------------------------------------------------------------------
// Case 5 — happy path with one cleanup hook. Measures the LIFO-stack
//          append + fire overhead on the hot path.
// ---------------------------------------------------------------------------

var hook_counter: u64 = 0;

fn hookFn(ctx: ?*anyopaque) void {
    _ = ctx;
    hook_counter +%= 1;
}

fn lifecycleHookOverhead(alloc: std.mem.Allocator) !void {
    const body = try alloc.dupe(u8, "hello");
    const raw: Life.Raw = .{
        .id = .{},
        .data = body,
        .allocator = alloc,
    };
    const parsed = try raw.parse(.{});
    const admitted = try parsed.admit(.{});
    var scheduled = try admitted.schedule(.{});
    try scheduled.onCleanup(.{ .ctx = null, .func = hookFn });
    const completed = scheduled.complete(.success);
    completed.cleanup();
}

// ---------------------------------------------------------------------------
// Runner.
// ---------------------------------------------------------------------------

fn runCase(
    comptime name: []const u8,
    comptime f: fn (std.mem.Allocator) anyerror!void,
    alloc: std.mem.Allocator,
    iters: u32,
) !Result {
    // warm-up (not timed) — touches code paths, flushes first-call noise.
    var w: u32 = 0;
    while (w < 32) : (w += 1) try f(alloc);

    const t0 = std.time.nanoTimestamp();
    var i: u32 = 0;
    while (i < iters) : (i += 1) try f(alloc);
    const t1 = std.time.nanoTimestamp();

    const total: i128 = t1 - t0;
    return .{
        .name = name,
        .iters = iters,
        .total_ns = @intCast(@max(total, 0)),
    };
}

fn printHeader(w: *std.io.Writer) !void {
    try w.print("{s: <28}{s: >10}{s: >14}{s: >10}{s: >12}{s: >12}\n", .{
        "case", "iters", "total_ns", "ns/iter", "ops/sec", "rel_inline",
    });
}

fn printRow(w: *std.io.Writer, r: Result, baseline_ns_per_iter: f64) !void {
    const rel = if (baseline_ns_per_iter > 0) r.nsPerIter() / baseline_ns_per_iter else 0.0;
    try w.print("{s: <28}{d: >10}{d: >14}{d: >10.0}{d: >12.0}{d: >11.2}x\n", .{
        r.name,
        r.iters,
        r.total_ns,
        r.nsPerIter(),
        r.opsPerSec(),
        rel,
    });
}

fn writeJson(path: []const u8, results: []const Result, opt_mode: []const u8) !void {
    var file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    var buf: [4096]u8 = undefined;
    var fw = file.writer(&buf);
    const w = &fw.interface;
    try w.writeAll("{\n");
    try w.print("  \"optimize\": \"{s}\",\n", .{opt_mode});
    try w.writeAll("  \"results\": [\n");
    const baseline = if (results.len > 0) results[0].nsPerIter() else 0.0;
    for (results, 0..) |r, idx| {
        const comma = if (idx + 1 == results.len) "" else ",";
        const rel = if (baseline > 0) r.nsPerIter() / baseline else 0.0;
        try w.print(
            "    {{\"name\":\"{s}\",\"iters\":{d},\"total_ns\":{d},\"ns_per_iter\":{d:.2},\"ops_per_sec\":{d:.2},\"rel_inline\":{d:.3}}}{s}\n",
            .{ r.name, r.iters, r.total_ns, r.nsPerIter(), r.opsPerSec(), rel, comma },
        );
    }
    try w.writeAll("  ]\n}\n");
    try w.flush();
}

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .{};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var iters: u32 = DEFAULT_ITERS;
    var json_path: ?[]const u8 = null;

    var args = try std.process.argsWithAllocator(alloc);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--iters")) {
            const v = args.next() orelse return error.MissingValue;
            iters = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_path = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print(
                \\bench-lifecycle — microbenchmark for Lifecycle(Spec) overhead
                \\
                \\Usage: zigllm-bench-lifecycle [--iters N] [--json <path>]
                \\
                \\  --iters N     iterations per case (default {d})
                \\  --json PATH   also dump machine-readable results
                \\
            , .{DEFAULT_ITERS});
            return;
        } else {
            std.debug.print("unknown arg: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }

    const opt_mode = @tagName(@import("builtin").mode);

    var stdout_buf: [4096]u8 = undefined;
    var out = std.fs.File.stdout().writer(&stdout_buf);
    const w = &out.interface;

    try w.print("bench-lifecycle — optimize={s}, iters={d}\n\n", .{ opt_mode, iters });
    try printHeader(w);

    const r_inline = try runCase("inline_baseline", inlineBaseline, alloc, iters);
    const baseline_ns = r_inline.nsPerIter();
    try printRow(w, r_inline, baseline_ns);

    const r_happy = try runCase("lifecycle_happy_path", lifecycleHappyPath, alloc, iters);
    try printRow(w, r_happy, baseline_ns);

    const r_ap = try runCase("lifecycle_abort_parsed", lifecycleAbortParsed, alloc, iters);
    try printRow(w, r_ap, baseline_ns);

    const r_aa = try runCase("lifecycle_abort_admitted", lifecycleAbortAdmitted, alloc, iters);
    try printRow(w, r_aa, baseline_ns);

    const r_hook = try runCase("lifecycle_hook_overhead", lifecycleHookOverhead, alloc, iters);
    try printRow(w, r_hook, baseline_ns);

    const rel_happy = r_happy.nsPerIter() / baseline_ns;
    try w.print(
        "\nlifecycle overhead: {d:.2}x vs inline baseline (happy path)\n",
        .{rel_happy},
    );
    try w.flush();

    if (json_path) |p| {
        const all = [_]Result{ r_inline, r_happy, r_ap, r_aa, r_hook };
        try writeJson(p, &all, opt_mode);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "each case produces non-zero ops_sec" {
    const a = testing.allocator;
    const small_iters: u32 = 1_000;
    const r1 = try runCase("inline_baseline", inlineBaseline, a, small_iters);
    try testing.expect(r1.opsPerSec() > 0);
    const r2 = try runCase("lifecycle_happy_path", lifecycleHappyPath, a, small_iters);
    try testing.expect(r2.opsPerSec() > 0);
    const r3 = try runCase("lifecycle_abort_parsed", lifecycleAbortParsed, a, small_iters);
    try testing.expect(r3.opsPerSec() > 0);
    const r4 = try runCase("lifecycle_abort_admitted", lifecycleAbortAdmitted, a, small_iters);
    try testing.expect(r4.opsPerSec() > 0);
    const r5 = try runCase("lifecycle_hook_overhead", lifecycleHookOverhead, a, small_iters);
    try testing.expect(r5.opsPerSec() > 0);
}

test "happy path ratio is bounded (< 50x inline baseline)" {
    const a = testing.allocator;
    const iters: u32 = 5_000;
    const r_inline = try runCase("inline_baseline", inlineBaseline, a, iters);
    const r_happy = try runCase("lifecycle_happy_path", lifecycleHappyPath, a, iters);
    const ratio = r_happy.nsPerIter() / r_inline.nsPerIter();
    try testing.expect(ratio > 0);
    try testing.expect(ratio < 50.0);
}

test "inline baseline runs in reasonable time" {
    // 10_000 iters in debug/testing-allocator bounds ~100ms even on cold
    // VM runners; 1s is a generous ceiling meant to catch pathological
    // regressions, not tight-bound wall time.
    const a = testing.allocator;
    const r = try runCase("inline_baseline", inlineBaseline, a, 10_000);
    try testing.expect(r.total_ns < 1_000_000_000);
}

test "abort cases are no slower than happy path" {
    // Sanity: aborts skip work, so they shouldn't be materially slower than
    // the full 5-state walk. Allow 2x slack for noise.
    const a = testing.allocator;
    const iters: u32 = 5_000;
    const r_happy = try runCase("lifecycle_happy_path", lifecycleHappyPath, a, iters);
    const r_ap = try runCase("lifecycle_abort_parsed", lifecycleAbortParsed, a, iters);
    try testing.expect(r_ap.nsPerIter() < r_happy.nsPerIter() * 2.0);
}
