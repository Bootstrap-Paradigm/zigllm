// boot_diag_diff_main.zig — Tier A5 · boot-diagnostic CI regression gate.
//
// Compares two boot-diagnostic packets produced by
// `runtime/boot_diagnostics.zig::writeReportJson`. Human-readable diff goes
// to stdout; a machine-readable summary is optionally dropped at `--out`.
//
// Exit codes:
//   0 — no regression (identical or only forward-progress changes).
//   1 — regression detected (see below).
//   2 — parse / I/O / CLI error.
//
// Regression = any field with a clear ladder ordering moving DOWN from prior
// to current:
//   - program_state_table_created: true > false
//   - host_shell_decisions_made / evidence_packets_written / probes_observed:
//     numeric counters, higher = healthier boot.
//   - first_error: absent > present.
// A schema_version mismatch is reported as a change (not a regression) —
// tooling upgrades are expected to add fields, and the parser already ignores
// unknown ones.

const std = @import("std");
const runtime_bundle = @import("runtime_bundle");
const boot_diag = runtime_bundle.boot_diagnostics;

const EXIT_OK: u8 = 0;
const EXIT_REGRESSION: u8 = 1;
const EXIT_ERROR: u8 = 2;

const CliOpts = struct {
    current: ?[]const u8 = null,
    prior: ?[]const u8 = null,
    out: ?[]const u8 = null,
};

const CounterField = enum {
    host_shell_decisions_made,
    evidence_packets_written,
    probes_observed,

    fn get(self: CounterField, p: boot_diag.ParsedReport) u32 {
        return switch (self) {
            .host_shell_decisions_made => p.host_shell_decisions_made,
            .evidence_packets_written => p.evidence_packets_written,
            .probes_observed => p.probes_observed,
        };
    }

    fn name(self: CounterField) []const u8 {
        return @tagName(self);
    }
};

const Diff = struct {
    regressions: std.ArrayListUnmanaged(u8) = .empty,
    changes: std.ArrayListUnmanaged(u8) = .empty,
    regression_count: u32 = 0,
    change_count: u32 = 0,

    fn deinit(self: *Diff, a: std.mem.Allocator) void {
        self.regressions.deinit(a);
        self.changes.deinit(a);
    }

    fn regress(self: *Diff, a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
        try self.regressions.writer(a).print(fmt, args);
        self.regression_count += 1;
    }

    fn change(self: *Diff, a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
        try self.changes.writer(a).print(fmt, args);
        self.change_count += 1;
    }
};

fn compareReports(
    a: std.mem.Allocator,
    prior: boot_diag.ParsedReport,
    current: boot_diag.ParsedReport,
) !Diff {
    var d: Diff = .{};
    errdefer d.deinit(a);

    if (prior.schema_version != current.schema_version) {
        try d.change(a, "  schema_version: {d} -> {d}\n", .{
            prior.schema_version, current.schema_version,
        });
    }

    // program_state_table_created: true > false.
    if (prior.program_state_table_created and !current.program_state_table_created) {
        try d.regress(a, "  program_state_table_created: true -> false\n", .{});
    } else if (prior.program_state_table_created != current.program_state_table_created) {
        try d.change(a, "  program_state_table_created: {} -> {}\n", .{
            prior.program_state_table_created, current.program_state_table_created,
        });
    }

    // Counter fields: regression if current < prior.
    const counters = [_]CounterField{
        .host_shell_decisions_made,
        .evidence_packets_written,
        .probes_observed,
    };
    for (counters) |cf| {
        const p = cf.get(prior);
        const c = cf.get(current);
        if (c < p) {
            try d.regress(a, "  {s}: {d} -> {d} (decreased)\n", .{ cf.name(), p, c });
        } else if (c > p) {
            try d.change(a, "  {s}: {d} -> {d} (increased)\n", .{ cf.name(), p, c });
        }
    }

    // first_error: null > non-null. Non-null -> null is recovery (not a regression
    // but notable). Non-null -> different non-null is a change.
    const prior_err = prior.first_error;
    const curr_err = current.first_error;
    if (prior_err == null and curr_err != null) {
        try d.regress(a, "  first_error: null -> \"{s}\"\n", .{curr_err.?});
    } else if (prior_err != null and curr_err == null) {
        try d.change(a, "  first_error: \"{s}\" -> null (recovered)\n", .{prior_err.?});
    } else if (prior_err != null and curr_err != null) {
        if (!std.mem.eql(u8, prior_err.?, curr_err.?)) {
            try d.change(a, "  first_error: \"{s}\" -> \"{s}\"\n", .{ prior_err.?, curr_err.? });
        }
    }

    return d;
}

fn readAllAlloc(a: std.mem.Allocator, path: []const u8) ![]u8 {
    const f = std.fs.cwd().openFile(path, .{}) catch |e| {
        std.debug.print("error: cannot open {s}: {s}\n", .{ path, @errorName(e) });
        return e;
    };
    defer f.close();
    return try f.readToEndAlloc(a, 1 << 20); // 1 MiB cap — boot packets are ~200 bytes.
}

fn writeJsonSummary(path: []const u8, d: Diff, regressed: bool) !void {
    var file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    var buf: [4096]u8 = undefined;
    var w = file.writer(&buf);
    try w.interface.print(
        "{{\"regressed\":{s},\"regression_count\":{d},\"change_count\":{d}}}\n",
        .{ if (regressed) "true" else "false", d.regression_count, d.change_count },
    );
    try w.interface.flush();
}

fn printHelp(writer: anytype) !void {
    try writer.writeAll(
        \\zigllm-boot-diag-diff — Tier A5 boot-diagnostic CI regression gate
        \\
        \\Usage:
        \\  zigllm-boot-diag-diff --current <path> --prior <path> [--out <path>]
        \\
        \\Exit codes:
        \\  0  no regression
        \\  1  regression detected
        \\  2  parse/tool error
        \\
        \\Regression = any ladder-ordered field moving DOWN from prior to current
        \\  (true->false, higher counter -> lower counter, null -> set error).
        \\
    );
}

pub fn main() !u8 {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .{};
    defer _ = gpa.deinit();
    const a = gpa.allocator();

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.fs.File.stdout().writer(&stdout_buf);
    const out = &stdout_w.interface;

    var opts: CliOpts = .{};
    var args = try std.process.argsWithAllocator(a);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--current")) {
            opts.current = args.next() orelse {
                try out.writeAll("error: --current needs a value\n");
                try out.flush();
                return EXIT_ERROR;
            };
        } else if (std.mem.eql(u8, arg, "--prior")) {
            opts.prior = args.next() orelse {
                try out.writeAll("error: --prior needs a value\n");
                try out.flush();
                return EXIT_ERROR;
            };
        } else if (std.mem.eql(u8, arg, "--out")) {
            opts.out = args.next() orelse {
                try out.writeAll("error: --out needs a value\n");
                try out.flush();
                return EXIT_ERROR;
            };
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try printHelp(out);
            try out.flush();
            return EXIT_OK;
        } else {
            try out.print("error: unknown arg: {s}\n", .{arg});
            try out.flush();
            return EXIT_ERROR;
        }
    }

    if (opts.current == null or opts.prior == null) {
        try printHelp(out);
        try out.flush();
        return EXIT_ERROR;
    }

    const curr_bytes = readAllAlloc(a, opts.current.?) catch return EXIT_ERROR;
    defer a.free(curr_bytes);
    const prior_bytes = readAllAlloc(a, opts.prior.?) catch return EXIT_ERROR;
    defer a.free(prior_bytes);

    const curr = boot_diag.parseReportJson(a, curr_bytes) catch |e| {
        try out.print("error: parse --current: {s}\n", .{@errorName(e)});
        try out.flush();
        return EXIT_ERROR;
    };
    defer boot_diag.freeParsed(a, curr);

    const prior = boot_diag.parseReportJson(a, prior_bytes) catch |e| {
        try out.print("error: parse --prior: {s}\n", .{@errorName(e)});
        try out.flush();
        return EXIT_ERROR;
    };
    defer boot_diag.freeParsed(a, prior);

    var diff = compareReports(a, prior, curr) catch |e| {
        try out.print("error: compare: {s}\n", .{@errorName(e)});
        try out.flush();
        return EXIT_ERROR;
    };
    defer diff.deinit(a);

    const regressed = diff.regression_count > 0;

    try out.writeAll("[boot-diag-diff]\n");
    try out.print("  prior:   {s}\n", .{opts.prior.?});
    try out.print("  current: {s}\n", .{opts.current.?});
    if (diff.regression_count == 0 and diff.change_count == 0) {
        try out.writeAll("  no diff\n");
    }
    if (diff.regression_count > 0) {
        try out.print("regressions ({d}):\n", .{diff.regression_count});
        try out.writeAll(diff.regressions.items);
    }
    if (diff.change_count > 0) {
        try out.print("changes ({d}):\n", .{diff.change_count});
        try out.writeAll(diff.changes.items);
    }
    try out.flush();

    if (opts.out) |p| {
        writeJsonSummary(p, diff, regressed) catch |e| {
            try out.print("error: write --out: {s}\n", .{@errorName(e)});
            try out.flush();
            return EXIT_ERROR;
        };
    }

    return if (regressed) EXIT_REGRESSION else EXIT_OK;
}

// ---------------------------------------------------------------------------
// Tests — run via `zig build boot-diag-diff-test`. Synthetic reports keep the
// test fast + filesystem-free.
// ---------------------------------------------------------------------------

test "identical packets: no diff, no regression" {
    const a = std.testing.allocator;
    const r: boot_diag.ParsedReport = .{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 1,
        .probes_observed = 2,
    };
    var d = try compareReports(a, r, r);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), d.regression_count);
    try std.testing.expectEqual(@as(u32, 0), d.change_count);
}

test "counter decrease counts as regression" {
    const a = std.testing.allocator;
    const prior: boot_diag.ParsedReport = .{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 2,
        .probes_observed = 2,
    };
    const current: boot_diag.ParsedReport = .{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 1, // decreased
        .probes_observed = 2,
    };
    var d = try compareReports(a, prior, current);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 1), d.regression_count);
    try std.testing.expect(std.mem.indexOf(u8, d.regressions.items, "evidence_packets_written") != null);
    try std.testing.expect(std.mem.indexOf(u8, d.regressions.items, "2 -> 1") != null);
}

test "program_state_table_created true -> false is regression" {
    const a = std.testing.allocator;
    const prior: boot_diag.ParsedReport = .{ .program_state_table_created = true };
    const current: boot_diag.ParsedReport = .{ .program_state_table_created = false };
    var d = try compareReports(a, prior, current);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 1), d.regression_count);
}

test "new first_error where none was before is regression" {
    const a = std.testing.allocator;
    const prior: boot_diag.ParsedReport = .{
        .program_state_table_created = true,
        .first_error = null,
    };
    const current: boot_diag.ParsedReport = .{
        .program_state_table_created = true,
        .first_error = "OutOfMemory",
    };
    var d = try compareReports(a, prior, current);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 1), d.regression_count);
    try std.testing.expect(std.mem.indexOf(u8, d.regressions.items, "OutOfMemory") != null);
}

test "error recovery (present -> null) is a change, not a regression" {
    const a = std.testing.allocator;
    const prior: boot_diag.ParsedReport = .{ .first_error = "OutOfMemory" };
    const current: boot_diag.ParsedReport = .{ .first_error = null };
    var d = try compareReports(a, prior, current);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), d.regression_count);
    try std.testing.expectEqual(@as(u32, 1), d.change_count);
}

test "counter increase is a change, not a regression" {
    const a = std.testing.allocator;
    const prior: boot_diag.ParsedReport = .{ .probes_observed = 1 };
    const current: boot_diag.ParsedReport = .{ .probes_observed = 2 };
    var d = try compareReports(a, prior, current);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), d.regression_count);
    try std.testing.expectEqual(@as(u32, 1), d.change_count);
}

test "discharged obligation stays discharged: no regression" {
    // Proxy: program_state_table_created stays true across runs — the
    // obligation "PST instantiated" was discharged prior and remains so.
    const a = std.testing.allocator;
    const prior: boot_diag.ParsedReport = .{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 1,
        .probes_observed = 1,
    };
    const current = prior;
    var d = try compareReports(a, prior, current);
    defer d.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), d.regression_count);
    try std.testing.expectEqual(@as(u32, 0), d.change_count);
}
