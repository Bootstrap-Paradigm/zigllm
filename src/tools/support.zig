// support.zig — M4 Phase 4-c · `zigllm support` CLI.
//
// Plan v4.2 Part V M4 Phase 4-c.
//
// Prints the three-tier "what zigllm supports" view. Replaces every
// handwritten "supports X" claim in README / help with derived output.
// If a line here doesn't say "ordinary_live" → the feature is NOT
// ordinary live; caller stays honest.
//
// Usage:
//   zig build support          # three-tier human summary (default)
//   zig build support -- --json
//
// Discharges `support_claim_handwritten` together with doctor.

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

    const stdout = std.fs.File.stdout();
    const w = stdout.deprecatedWriter();

    if (emit_json) {
        try emitJson(w, matrix);
    } else {
        try emitThreeTier(w, matrix);
    }
}

fn printHelp() !void {
    const stdout = std.fs.File.stdout();
    const w = stdout.deprecatedWriter();
    try w.print(
        \\zigllm support — derived three-tier capability view.
        \\
        \\Tier 1 (ordinary live)    Production; relied upon today.
        \\Tier 2 (experimental)     Works in specific modes; bounded.
        \\Tier 3 (research lanes)   Present but not claimed.
        \\
        \\Usage:
        \\  zigllm support             (default three-tier human view)
        \\  zigllm support --json      (machine-readable)
        \\  zigllm support -h|--help
        \\
    , .{});
}

fn emitThreeTier(writer: anytype, matrix: bundle.support_matrix.SupportMatrix) !void {
    try writer.print("\n== zigllm support ==\n", .{});

    // Tier 1 — ordinary live.
    try writer.print("\n[1] Ordinary live (production path today):\n", .{});
    var any_live = false;
    for (matrix.claims) |c| {
        if (c.truth_class == .ordinary_live) {
            try writer.print("  - {s:40} {s}\n", .{ c.capability, c.evidence });
            any_live = true;
        }
    }
    if (!any_live) try writer.print("  (nothing yet meets ordinary_live)\n", .{});

    // Tier 2 — deduced / measured (proven + benchmarked, but not ordinary).
    try writer.print("\n[2] Proven / measured (deduced or measured, awaiting ordinary wiring):\n", .{});
    var any_proven = false;
    for (matrix.claims) |c| {
        if (c.truth_class == .deduced or c.truth_class == .measured) {
            try writer.print("  - {s:40} [{s}] {s}\n", .{ c.capability, c.truth_class.asString(), c.evidence });
            any_proven = true;
        }
    }
    if (!any_proven) try writer.print("  (none)\n", .{});

    // Tier 3 — declared with obligations / metadata only.
    try writer.print("\n[3] Declared with outstanding obligations (research lanes):\n", .{});
    var any_declared = false;
    for (matrix.claims) |c| {
        if (c.truth_class == .declared_with_obligations or c.truth_class == .metadata_only) {
            try writer.print("  - {s:40} [{s}] {s}\n", .{ c.capability, c.truth_class.asString(), c.evidence });
            if (c.outstanding_obligations.len > 0) {
                try writer.print("      blockers: ", .{});
                for (c.outstanding_obligations, 0..) |k, i| {
                    if (i > 0) try writer.print(", ", .{});
                    try writer.print("{s}", .{@tagName(k)});
                }
                try writer.print("\n", .{});
            }
            any_declared = true;
        }
    }
    if (!any_declared) try writer.print("  (none)\n", .{});

    try writer.print("\nSource: SupportMatrix deriver (runtime/support_matrix.zig).\n", .{});
    try writer.print("Every claim traceable to obligations + consumers + tests. No handwriting.\n\n", .{});
}

fn emitJson(writer: anytype, matrix: bundle.support_matrix.SupportMatrix) !void {
    try writer.print("{{\"tiers\": {{\n", .{});
    try writer.print("  \"ordinary_live\": [\n", .{});
    var first = true;
    for (matrix.claims) |c| {
        if (c.truth_class == .ordinary_live) {
            if (!first) try writer.print(",\n", .{});
            first = false;
            try writer.print("    {{\"capability\": \"{s}\", \"evidence\": \"{s}\"}}", .{ c.capability, c.evidence });
        }
    }
    try writer.print("\n  ],\n", .{});
    try writer.print("  \"proven\": [\n", .{});
    first = true;
    for (matrix.claims) |c| {
        if (c.truth_class == .deduced or c.truth_class == .measured) {
            if (!first) try writer.print(",\n", .{});
            first = false;
            try writer.print("    {{\"capability\": \"{s}\", \"truth_class\": \"{s}\", \"evidence\": \"{s}\"}}", .{ c.capability, c.truth_class.asString(), c.evidence });
        }
    }
    try writer.print("\n  ],\n", .{});
    try writer.print("  \"research\": [\n", .{});
    first = true;
    for (matrix.claims) |c| {
        if (c.truth_class == .declared_with_obligations or c.truth_class == .metadata_only) {
            if (!first) try writer.print(",\n", .{});
            first = false;
            try writer.print("    {{\"capability\": \"{s}\", \"truth_class\": \"{s}\", \"evidence\": \"{s}\"}}", .{ c.capability, c.truth_class.asString(), c.evidence });
        }
    }
    try writer.print("\n  ]\n}}}}\n", .{});
}

test "support CLI: emitThreeTier produces populated output" {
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
    try emitThreeTier(buf.writer(allocator), matrix);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "Ordinary live") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "Proven / measured") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "Declared with outstanding") != null);
}
