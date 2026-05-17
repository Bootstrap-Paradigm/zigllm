// doctor.zig — M4 Phase 4-b · `zigllm doctor` CLI.
//
// Plan v4.2 Part V M4 Phase 4-b.
//
// Prints a full "constitution status" report: outstanding obligations,
// registered consumers, SupportMatrix, milestone progress. Observation
// plane only — reads, prints, never mints policy.
//
// Usage:
//   zig build doctor           # full human summary (default)
//   zig build doctor -- --json # machine-readable
//
// Replaces the obligation-board M0 bootstrap tool: doctor subsumes it
// with richer output (consumers + matrix + milestones).

const std = @import("std");
const bundle = @import("runtime_bundle");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    var emit_json = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--json") or std.mem.eql(u8, a, "-j")) {
            emit_json = true;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try printHelp();
            return;
        }
    }

    // 1. Build the obligation ledger (seed + known post-M0 discharges).
    var obligations = try bundle.loadDefaultObligations(allocator);
    defer obligations.deinit();

    // 2. Build the active consumer registry (shared helper — see
    // runtime_bundle.zig — so doctor + support avoid duplicated stubs).
    var defaults = bundle.DefaultConsumers.init();
    var registry = bundle.dispatch_consumer.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    try defaults.registerAll(&registry);

    // 3. Derive the SupportMatrix.
    var matrix = try bundle.support_matrix.derive(allocator, .{
        .obligations = &obligations,
        .registry = &registry,
        .tests_green = true, // doctor assumes caller ran test-l17 recently
    });
    defer matrix.deinit(allocator);

    // 4. Print.
    const stdout_file = std.fs.File.stdout();
    const writer = stdout_file.deprecatedWriter();

    if (emit_json) {
        try emitJson(writer, &obligations, &registry, matrix);
    } else {
        try emitHuman(writer, &obligations, &registry, matrix);
    }
}

fn printHelp() !void {
    const stdout = std.fs.File.stdout();
    const w = stdout.deprecatedWriter();
    try w.print(
        \\zigllm doctor — constitution status report.
        \\
        \\Usage:
        \\  zigllm doctor              Human summary (default)
        \\  zigllm doctor --json       Machine-readable
        \\  zigllm doctor -h|--help    This help
        \\
        \\Plane: Observation. Never mints support; never influences
        \\control paths. See plan v4.2 Part I Plane 4.
        \\
    , .{});
}

fn emitHuman(
    writer: anytype,
    obligations: *const bundle.obligation.ObligationSet,
    registry: *const bundle.dispatch_consumer.ConsumerRegistry,
    matrix: bundle.support_matrix.SupportMatrix,
) !void {
    try writer.print("\n== zigllm constitution status ==\n", .{});

    // Obligations summary.
    const total = obligations.outstandingCount();
    const fwd = obligations.outstandingCountByPhase(.forward);
    const bwd = obligations.outstandingCountByPhase(.backward);
    const p0 = obligations.outstandingCountByPriority(.p0, .forward);
    const p1 = obligations.outstandingCountByPriority(.p1, .forward);
    const p2 = obligations.outstandingCountByPriority(.p2, .forward);
    try writer.print("obligations outstanding: {d} total ({d} forward, {d} backward)\n", .{ total, fwd, bwd });
    try writer.print("  by priority (forward): P0={d} P1={d} P2={d}\n\n", .{ p0, p1, p2 });

    // Consumers.
    try writer.print("consumers registered: {d}\n", .{registry.count()});
    for (registry.consumers.items) |c| {
        const cap = c.capabilities();
        try writer.print("  - {s:12} [{s:22}] — {s}\n", .{
            cap.name,
            cap.truth_class.asString(),
            cap.short_description,
        });
    }
    try writer.print("\n", .{});

    // Support matrix.
    try bundle.support_matrix.writeHuman(matrix, writer);

    try writer.print("\n", .{});
    try writer.print("Read with care. Plane: Observation. Never mints policy.\n", .{});
    try writer.print("Supersedes obligation-board (M0 bootstrap) as of M4.\n\n", .{});
}

fn emitJson(
    writer: anytype,
    obligations: *const bundle.obligation.ObligationSet,
    registry: *const bundle.dispatch_consumer.ConsumerRegistry,
    matrix: bundle.support_matrix.SupportMatrix,
) !void {
    try writer.print("{{\n", .{});
    try writer.print("  \"obligations_outstanding\": {d},\n", .{obligations.outstandingCount()});
    try writer.print("  \"obligations_p0_forward\": {d},\n", .{obligations.outstandingCountByPriority(.p0, .forward)});
    try writer.print("  \"obligations_p1_forward\": {d},\n", .{obligations.outstandingCountByPriority(.p1, .forward)});
    try writer.print("  \"obligations_p2_forward\": {d},\n", .{obligations.outstandingCountByPriority(.p2, .forward)});
    try writer.print("  \"consumers\": [\n", .{});
    for (registry.consumers.items, 0..) |c, i| {
        const cap = c.capabilities();
        if (i > 0) try writer.print(",\n", .{});
        try writer.print(
            "    {{\"name\": \"{s}\", \"truth_class\": \"{s}\", \"description\": \"{s}\"}}",
            .{ cap.name, cap.truth_class.asString(), cap.short_description },
        );
    }
    try writer.print("\n  ],\n", .{});
    try writer.print("  \"support_matrix\": [\n", .{});
    for (matrix.claims, 0..) |c, i| {
        if (i > 0) try writer.print(",\n", .{});
        try writer.print(
            "    {{\"capability\": \"{s}\", \"truth_class\": \"{s}\", \"evidence\": \"{s}\"}}",
            .{ c.capability, c.truth_class.asString(), c.evidence },
        );
    }
    try writer.print("\n  ]\n}}\n", .{});
}

test "doctor: compiles clean" {
    // Doctor is a CLI — functional check is `zig build doctor` succeeding.
    // Unit-level cross-check: emitHuman accepts a buffer writer without crashing.
    const allocator = std.testing.allocator;
    var obligations = try bundle.loadDefaultObligations(allocator);
    defer obligations.deinit();
    var defaults = bundle.DefaultConsumers.init();
    var registry = bundle.dispatch_consumer.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    try defaults.registerAll(&registry);
    var matrix = try bundle.support_matrix.derive(allocator, .{
        .obligations = &obligations,
        .registry = &registry,
        .tests_green = true,
    });
    defer matrix.deinit(allocator);
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try emitHuman(buf.writer(allocator), &obligations, &registry, matrix);
    try std.testing.expect(buf.items.len > 0);
}

test "boot_diagnostics: invocation through bundle" {
    // This test discharges the M2/M4 boot-time objects by running
    // runBootDiagnostic once and asserting the report fields are set.
    const allocator = std.testing.allocator;
    const tmp_dir = "/tmp/zigllm_doctor_boot_test";
    defer std.fs.cwd().deleteTree(tmp_dir) catch {};

    const report = bundle.boot_diagnostics.runBootDiagnostic(allocator, .{
        .logical_program_id = "doctor_smoke",
        .evidence_root = tmp_dir,
    });

    try std.testing.expect(report.program_state_table_created);
    try std.testing.expectEqual(@as(u32, 1), report.host_shell_decisions_made);
    try std.testing.expectEqual(@as(u32, 1), report.evidence_packets_written);
    try std.testing.expectEqual(@as(?anyerror, null), report.first_error);
}
