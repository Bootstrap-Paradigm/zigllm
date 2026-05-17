const std = @import("std");
const json = std.json;

const RunnerTicket = struct {
    ticket_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    chosen_runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const StubBinding = struct {
    bound_stub_name: []const u8,
    binding_family: []const u8,
    next_action: []const u8,
};

const StubBindingWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "stub_binding_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    bound_stub_name: []const u8,
    binding_family: []const u8,
    execution_closure: bool = true,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\stub-binding-witness - bind a runner ticket to one real bounded stub name
        \\
        \\Usage:
        \\  stub-binding-witness --ticket <runner_ticket.json> [--witness-out <stub_binding_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Promote runner-ticket closure into execution-stub closure without
        \\  pretending runtime/performance closure. This is the next lawful rung
        \\  after a bounded runner acknowledgment.
        \\
    , .{}) catch {};
}

fn selectBinding(chosen_runner: []const u8) !StubBinding {
    if (std.mem.eql(u8, chosen_runner, "route_to_isolated_stream")) {
        return .{
            .bound_stub_name = "isolated_stream_stub_v1",
            .binding_family = "stream_isolation",
            .next_action = "collect_isolated_stub_runtime_witness",
        };
    }
    if (std.mem.eql(u8, chosen_runner, "route_to_isolated_process")) {
        return .{
            .bound_stub_name = "isolated_process_stub_v1",
            .binding_family = "process_isolation",
            .next_action = "collect_isolated_stub_runtime_witness",
        };
    }
    return error.UnknownRunner;
}

fn buildWitness(ticket: RunnerTicket) !StubBindingWitness {
    if (!std.mem.eql(u8, ticket.ticket_kind, "isolated_runner_ticket")) {
        return error.UnsupportedTicketKind;
    }
    if (!std.mem.eql(u8, ticket.next_action, "bind_isolated_runner_stub")) {
        return error.TicketNotReadyForStubBinding;
    }

    const binding = try selectBinding(ticket.chosen_runner);
    return .{
        .model_name = ticket.model_name,
        .lane = ticket.lane,
        .route_kind = ticket.route_kind,
        .runner = ticket.chosen_runner,
        .admitted_mode = ticket.admitted_mode,
        .custom_op_name = ticket.custom_op_name,
        .bound_stub_name = binding.bound_stub_name,
        .binding_family = binding.binding_family,
        .numerics_known = ticket.numerics_known,
        .effects_known = ticket.effects_known,
        .next_action = binding.next_action,
    };
}

fn loadTicket(alloc: std.mem.Allocator, path: []const u8) !RunnerTicket {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(RunnerTicket, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn defaultWitnessPath(alloc: std.mem.Allocator, ticket_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(ticket_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "stub_binding_witness.json" });
}

fn writeWitness(path: []const u8, witness: StubBindingWitness) !void {
    const file = try std.fs.cwd().createFile(path, .{ .truncate = true });
    defer file.close();
    const writer = file.deprecatedWriter();
    try writer.print("{f}\n", .{json.fmt(witness, .{ .whitespace = .indent_2 })});
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var ticket_path: ?[]const u8 = null;
    var witness_out: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--ticket")) {
            i += 1;
            if (i >= args.len) return error.MissingTicketPath;
            ticket_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--witness-out")) {
            i += 1;
            if (i >= args.len) return error.MissingWitnessPath;
            witness_out = args[i];
            continue;
        }
        return error.UnexpectedArgument;
    }

    const resolved_ticket_path = ticket_path orelse return error.MissingTicketPath;
    const ticket = try loadTicket(alloc, resolved_ticket_path);
    const witness = try buildWitness(ticket);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_ticket_path);

    try writeWitness(witness_path, witness);

    const stdout = std.fs.File.stdout().deprecatedWriter();
    if (emit_json) {
        try stdout.writeAll("{\"witness_path\":");
        try stdout.print("{f}", .{json.fmt(witness_path, .{})});
        try stdout.writeAll(",\"witness\":");
        try stdout.print("{f}", .{json.fmt(witness, .{ .whitespace = .indent_2 })});
        try stdout.writeAll("}\n");
        return;
    }

    try stdout.print(
        "stub binding witness emitted\n  ticket={s}\n  witness={s}\n  runner={s}\n  stub={s}\n",
        .{
            resolved_ticket_path,
            witness_path,
            witness.runner,
            witness.bound_stub_name,
        },
    );
}

test "buildWitness binds isolated stream runner to concrete stub" {
    const ticket = RunnerTicket{
        .ticket_kind = "isolated_runner_ticket",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .chosen_runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "bind_isolated_runner_stub",
    };

    const witness = try buildWitness(ticket);
    try std.testing.expectEqualStrings("stub_binding_witness", witness.witness_kind);
    try std.testing.expectEqualStrings("isolated_stream_stub_v1", witness.bound_stub_name);
    try std.testing.expectEqualStrings("collect_isolated_stub_runtime_witness", witness.next_action);
    try std.testing.expect(witness.execution_closure);
}

test "buildWitness rejects ticket not ready for binding" {
    const ticket = RunnerTicket{
        .ticket_kind = "isolated_runner_ticket",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .chosen_runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "some_other_action",
    };
    try std.testing.expectError(error.TicketNotReadyForStubBinding, buildWitness(ticket));
}
