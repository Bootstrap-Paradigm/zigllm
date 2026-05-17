const std = @import("std");
const custom_mod = @import("custom_op_intake_admission");

const json = std.json;

const Route = struct {
    lane: []const u8,
    kind: []const u8,
    next_action: []const u8,
};

const CustomSpec = struct {
    name: []const u8,
    requested_mode: custom_mod.IsolationMode,
    envelope: custom_mod.ResourceEnvelope,
    numerics_known: bool,
    effects_known: bool,
    has_stateful_effects: bool,
};

const CustomDecision = struct {
    admitted: bool,
    mode: ?custom_mod.IsolationMode = null,
    reason: []const u8,
};

const CustomReport = struct {
    spec: CustomSpec,
    decision: CustomDecision,
};

const ExecutionContract = struct {
    requires_process_isolation: bool,
    admitted: bool,
    admitted_mode: ?custom_mod.IsolationMode = null,
    recommended_runner: []const u8,
};

const FrontierPacket = struct {
    model_name: []const u8,
    packet_family: []const u8,
    route: Route,
    custom_op_report: ?CustomReport = null,
    execution_contract: ?ExecutionContract = null,
};

const RunnerTicket = struct {
    version: []const u8 = "1.0",
    ticket_kind: []const u8 = "isolated_runner_ticket",
    model_name: []const u8,
    packet_family: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    acknowledged: bool = true,
    chosen_runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    requires_process_isolation: bool,
    scratch_bytes: usize,
    latency_variance_ns: usize,
    numerics_known: bool,
    effects_known: bool,
    has_stateful_effects: bool,
    execution_stub_closure: bool = true,
    next_action: []const u8 = "bind_isolated_runner_stub",
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\isolated-runner - consume a custom-op frontier packet and emit a runner ticket
        \\
        \\Usage:
        \\  isolated-runner --packet <frontier_packet.json> [--ticket-out <runner_ticket.json>] [--json]
        \\
        \\Purpose:
        \\  Turn a blocked custom-op ordinary compile artifact into a downstream
        \\  runner acknowledgment object. This closes the bounded seam at the
        \\  ticket layer without pretending runtime/performance closure.
        \\
    , .{}) catch {};
}

fn modeString(mode: custom_mod.IsolationMode) []const u8 {
    return switch (mode) {
        .@"inline" => "inline",
        .isolated_stream => "isolated_stream",
        .isolated_process => "isolated_process",
    };
}

fn chooseRunner(admitted_mode: custom_mod.IsolationMode, recommended_runner: []const u8) ![]const u8 {
    return switch (admitted_mode) {
        .isolated_stream => if (std.mem.eql(u8, recommended_runner, "route_to_isolated_stream"))
            recommended_runner
        else
            error.RecommendedRunnerMismatch,
        .isolated_process => if (std.mem.eql(u8, recommended_runner, "route_to_isolated_process"))
            recommended_runner
        else
            error.RecommendedRunnerMismatch,
        .@"inline" => error.InlineModeDoesNotOwnIsolatedRunner,
    };
}

fn buildTicket(packet: FrontierPacket) !RunnerTicket {
    if (!std.mem.eql(u8, packet.packet_family, "custom_op_admission_lane")) {
        return error.UnsupportedPacketFamily;
    }
    if (!std.mem.eql(u8, packet.route.kind, "custom_op_bounded_lane")) {
        return error.UnsupportedRouteKind;
    }

    const custom_report = packet.custom_op_report orelse return error.MissingCustomOpReport;
    const contract = packet.execution_contract orelse return error.MissingExecutionContract;

    if (!contract.requires_process_isolation) {
        return error.ProcessIsolationRequired;
    }
    if (!contract.admitted or !custom_report.decision.admitted) {
        return error.PacketNotAdmitted;
    }

    const admitted_mode = contract.admitted_mode orelse return error.MissingAdmittedMode;
    if (custom_report.decision.mode == null or custom_report.decision.mode.? != admitted_mode) {
        return error.AdmittedModeMismatch;
    }
    if (!std.mem.eql(u8, packet.route.next_action, contract.recommended_runner)) {
        return error.RouteActionMismatch;
    }

    const chosen_runner = try chooseRunner(admitted_mode, contract.recommended_runner);

    return .{
        .model_name = packet.model_name,
        .packet_family = packet.packet_family,
        .lane = packet.route.lane,
        .route_kind = packet.route.kind,
        .chosen_runner = chosen_runner,
        .admitted_mode = modeString(admitted_mode),
        .custom_op_name = custom_report.spec.name,
        .requires_process_isolation = contract.requires_process_isolation,
        .scratch_bytes = custom_report.spec.envelope.scratch_bytes,
        .latency_variance_ns = custom_report.spec.envelope.latency_variance_ns,
        .numerics_known = custom_report.spec.numerics_known,
        .effects_known = custom_report.spec.effects_known,
        .has_stateful_effects = custom_report.spec.has_stateful_effects,
    };
}

fn defaultTicketPath(alloc: std.mem.Allocator, packet_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(packet_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "runner_ticket.json" });
}

fn writeTicket(path: []const u8, ticket: RunnerTicket) !void {
    const file = try std.fs.cwd().createFile(path, .{ .truncate = true });
    defer file.close();
    const writer = file.deprecatedWriter();
    try writer.print("{f}\n", .{json.fmt(ticket, .{ .whitespace = .indent_2 })});
}

fn loadFrontierPacket(alloc: std.mem.Allocator, path: []const u8) !FrontierPacket {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(FrontierPacket, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var packet_path: ?[]const u8 = null;
    var ticket_out: ?[]const u8 = null;
    var emit_json = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help")) {
            printHelp();
            return;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--packet")) {
            i += 1;
            if (i >= args.len) return error.MissingPacketPath;
            packet_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--ticket-out")) {
            i += 1;
            if (i >= args.len) return error.MissingTicketPath;
            ticket_out = args[i];
            continue;
        }
        return error.UnexpectedArgument;
    }

    const resolved_packet_path = packet_path orelse return error.MissingPacketPath;
    const packet = try loadFrontierPacket(alloc, resolved_packet_path);
    const ticket = try buildTicket(packet);
    const ticket_path = ticket_out orelse try defaultTicketPath(alloc, resolved_packet_path);

    try writeTicket(ticket_path, ticket);

    const stdout = std.fs.File.stdout().deprecatedWriter();
    if (emit_json) {
        try stdout.writeAll("{\"ticket_path\":");
        try stdout.print("{f}", .{json.fmt(ticket_path, .{})});
        try stdout.writeAll(",\"ticket\":");
        try stdout.print("{f}", .{json.fmt(ticket, .{ .whitespace = .indent_2 })});
        try stdout.writeAll("}\n");
        return;
    }

    try stdout.print(
        "isolated runner ticket emitted\n  packet={s}\n  ticket={s}\n  runner={s}\n  mode={s}\n",
        .{
            resolved_packet_path,
            ticket_path,
            ticket.chosen_runner,
            ticket.admitted_mode,
        },
    );
}

test "buildTicket accepts bounded custom-op stream packet" {
    const packet = FrontierPacket{
        .model_name = "Qwen/Qwen2.5-0.5B",
        .packet_family = "custom_op_admission_lane",
        .route = .{
            .lane = "custom_op_admission_lane",
            .kind = "custom_op_bounded_lane",
            .next_action = "route_to_isolated_stream",
        },
        .custom_op_report = .{
            .spec = .{
                .name = "paged_attention_custom",
                .requested_mode = .@"inline",
                .envelope = .{
                    .scratch_bytes = 32768,
                    .latency_variance_ns = 600,
                    .max_scratch_bytes = 65536,
                    .max_latency_variance_ns = 800,
                },
                .numerics_known = false,
                .effects_known = true,
                .has_stateful_effects = false,
            },
            .decision = .{
                .admitted = true,
                .mode = .isolated_stream,
                .reason = "unknown numerics forbid inline admission",
            },
        },
        .execution_contract = .{
            .requires_process_isolation = true,
            .admitted = true,
            .admitted_mode = .isolated_stream,
            .recommended_runner = "route_to_isolated_stream",
        },
    };

    const ticket = try buildTicket(packet);
    try std.testing.expectEqualStrings("isolated_runner_ticket", ticket.ticket_kind);
    try std.testing.expectEqualStrings("route_to_isolated_stream", ticket.chosen_runner);
    try std.testing.expectEqualStrings("isolated_stream", ticket.admitted_mode);
    try std.testing.expect(ticket.execution_stub_closure);
}

test "buildTicket rejects non custom-op family" {
    const packet = FrontierPacket{
        .model_name = "Qwen/Qwen2.5-0.5B",
        .packet_family = "qwen_dense_mainline",
        .route = .{
            .lane = "qwen_dense_mainline",
            .kind = "dense_mainline",
            .next_action = "compile_dense_mainline",
        },
    };
    try std.testing.expectError(error.UnsupportedPacketFamily, buildTicket(packet));
}

test "buildTicket rejects missing process isolation contract" {
    const packet = FrontierPacket{
        .model_name = "Qwen/Qwen2.5-0.5B",
        .packet_family = "custom_op_admission_lane",
        .route = .{
            .lane = "custom_op_admission_lane",
            .kind = "custom_op_bounded_lane",
            .next_action = "route_to_isolated_process",
        },
        .custom_op_report = .{
            .spec = .{
                .name = "stateful_custom",
                .requested_mode = .isolated_process,
                .envelope = .{
                    .scratch_bytes = 4096,
                    .latency_variance_ns = 200,
                    .max_scratch_bytes = 65536,
                    .max_latency_variance_ns = 800,
                },
                .numerics_known = true,
                .effects_known = false,
                .has_stateful_effects = true,
            },
            .decision = .{
                .admitted = true,
                .mode = .isolated_process,
                .reason = "unknown or stateful effects require process isolation",
            },
        },
        .execution_contract = .{
            .requires_process_isolation = false,
            .admitted = true,
            .admitted_mode = .isolated_process,
            .recommended_runner = "route_to_isolated_process",
        },
    };
    try std.testing.expectError(error.ProcessIsolationRequired, buildTicket(packet));
}
