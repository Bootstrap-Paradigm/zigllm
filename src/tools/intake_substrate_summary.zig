const std = @import("std");
const intake_mod = @import("intake_substrate");
const registry_mod = @import("kernel_registry");
const artifact_mod = @import("artifact_preflight");

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\intake-substrate-summary - bounded Zig-owned compile intake digest
        \\
        \\Usage:
        \\  intake-substrate-summary [artifact.mlir]
        \\
        \\Purpose:
        \\  Collapse dense mainline, MoE bounded frontier, and custom-op
        \\  admission into one typed compile-side packet/digest/actions surface.
        \\  If an MLIR artifact path is supplied, also map known importer findings
        \\  into one bounded intake action.
        \\
    , .{}) catch {};
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const args = try std.process.argsAlloc(allocator);
    const artifact_path: ?[]const u8 = blk: {
        if (args.len == 1) break :blk null;
        if (std.mem.eql(u8, args[1], "--help")) {
            printHelp();
            return;
        }
        if (args.len == 2) break :blk args[1];
        return error.UnexpectedArgument;
    };

    var registry = try registry_mod.loadBundled(allocator);
    defer registry.deinit();

    const packets = intake_mod.buildPackets(registry);
    const digest = intake_mod.computeDigest(&packets);
    const actions = intake_mod.computeActions(&packets, digest);

    const stdout = std.fs.File.stdout().deprecatedWriter();
    try stdout.writeAll("Intake substrate digest\n");
    try stdout.print("  total packets: {d}\n", .{digest.total_packets});
    try stdout.print(
        "  compile: solved={d}, object_pending={d}, unsolved={d}\n",
        .{ digest.compile_solved, digest.compile_object_pending, digest.compile_unsolved },
    );
    try stdout.print(
        "  import: solved={d}, object_pending={d}, unsolved={d}\n",
        .{ digest.import_solved, digest.import_object_pending, digest.import_unsolved },
    );
    try stdout.print(
        "  runtime: solved={d}, object_pending={d}, unsolved={d}\n",
        .{ digest.runtime_solved, digest.runtime_object_pending, digest.runtime_unsolved },
    );
    if (digest.highest_ready_frontier) |frontier| {
        try stdout.print("  highest ready frontier: {s}\n", .{@tagName(frontier)});
    } else {
        try stdout.writeAll("  highest ready frontier: none\n");
    }

    try stdout.writeAll("\nPackets:\n");
    for (packets) |packet| {
        try stdout.print(
            "  {s}\n    frontier={s} compile={s}/{s} import={s}/{s} runtime={s}/{s}\n    kernels={d}/{d} bounded_contract={any} next={s}\n    summary={s}\n",
            .{
                packet.name,
                @tagName(packet.frontier),
                @tagName(packet.compile_status),
                @tagName(packet.compile_evidence),
                @tagName(packet.import_status),
                @tagName(packet.import_evidence),
                @tagName(packet.runtime_status),
                @tagName(packet.runtime_evidence),
                packet.available_kernel_count,
                packet.required_kernel_count,
                packet.bounded_contract_attached,
                packet.next_action,
                packet.summary,
            },
        );
        if (packet.measured_dispatches) |value| {
            try stdout.print("    measured dispatches={d}\n", .{value});
        }
        if (packet.measured_match_rate_pct) |value| {
            try stdout.print("    measured match rate={d:.1}%\n", .{value});
        }
        if (packet.measured_arena_mb) |value| {
            try stdout.print("    measured arena={d:.1} MB\n", .{value});
        }
        if (packet.measured_total_allreduce) |value| {
            try stdout.print("    measured allreduce={d}\n", .{value});
        }
        if (packet.bounded_step_count) |value| {
            try stdout.print("    bounded steps={d}\n", .{value});
        }
    }

    try stdout.writeAll("\nTyped actions:\n");
    for (actions.slice()) |action| {
        try stdout.print(
            "  [{d}] {s} frontier={s} confidence={d}%\n    {s}\n",
            .{
                action.priority,
                action.kind,
                @tagName(action.frontier),
                action.confidence_pct,
                action.reason,
            },
        );
    }

    if (artifact_path) |path| {
        const inventory = try artifact_mod.inventoryArtifact(allocator, path);
        try stdout.print(
            "\nArtifact preflight:\n  path={s}\n  level={s}\n  finding={s}\n  summary={s}\n",
            .{ path, @tagName(inventory.level), @tagName(inventory.finding), inventory.summary },
        );
        if (intake_mod.actionForArtifactFindingTag(@tagName(inventory.finding))) |action| {
            try stdout.print(
                "  mapped intake action: {s} frontier={s} confidence={d}%\n    {s}\n",
                .{ action.kind, @tagName(action.frontier), action.confidence_pct, action.reason },
            );
        } else {
            try stdout.writeAll("  mapped intake action: none\n");
        }
    }
}
