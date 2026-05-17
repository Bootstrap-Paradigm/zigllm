const std = @import("std");
const json = std.json;

const LiveBackendExecutionWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    blocked_by_route_contract: bool,
    observed_event: []const u8,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const LiveRequestShellWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    observed_event: []const u8,
    alignment: []const u8,
    request_ready: bool,
    blocked: bool,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const TruthTransportWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "truth_transport_witness",
    transport_family: []const u8 = "backend_shell_to_request_shell",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    source_event: []const u8,
    target_event: []const u8,
    discriminant_preserved: bool,
    polarity_preserved: bool,
    obligation_refined: bool,
    numerics_preserved: bool,
    effects_preserved: bool,
    split_brain: bool,
    observed_relation: []const u8,
    truth_transport_closure: bool,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\truth-transport-check - verify whether truth stayed coherent across shells
        \\
        \\Usage:
        \\  truth-transport-check --live-backend <live_backend_execution_witness.json> --live-request <live_request_shell_witness.json>
        \\      [--witness-out <truth_transport_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Check whether the same lane truth survived from the live backend shell
        \\  into the request/front-door shell without split-brain drift.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, request_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(request_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "truth_transport_witness.json" });
}

fn loadJson(comptime T: type, alloc: std.mem.Allocator, path: []const u8) !T {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(T, alloc, text, .{ .ignore_unknown_fields = true });
    return parsed.value;
}

fn buildWitness(
    backend: LiveBackendExecutionWitness,
    request: LiveRequestShellWitness,
) !TruthTransportWitness {
    if (!std.mem.eql(u8, backend.witness_kind, "live_backend_execution_witness")) {
        return error.ExpectedLiveBackendExecutionWitness;
    }
    if (!std.mem.eql(u8, request.witness_kind, "live_request_shell_witness")) {
        return error.ExpectedLiveRequestShellWitness;
    }

    const discriminant_preserved =
        std.mem.eql(u8, backend.model_name, request.model_name) and
        std.mem.eql(u8, backend.lane, request.lane);
    const numerics_preserved = backend.numerics_known == request.numerics_known;
    const effects_preserved = backend.effects_known == request.effects_known;

    const polarity_preserved = if (backend.blocked_by_route_contract)
        request.blocked and !request.request_ready
    else
        request.request_ready and !request.blocked;

    const obligation_refined = if (backend.blocked_by_route_contract)
        !std.mem.eql(u8, request.next_action, "investigate_route_contract_split_brain")
    else
        !std.mem.eql(u8, request.next_action, "investigate_route_contract_split_brain");

    const split_brain =
        !discriminant_preserved or
        !polarity_preserved or
        !numerics_preserved or
        !effects_preserved or
        !obligation_refined or
        std.mem.eql(u8, request.alignment, "front_door_wider_than_live_shell") or
        std.mem.eql(u8, request.alignment, "front_door_stricter_than_live_shell");

    const relation = if (split_brain)
        "split_brain_detected"
    else if (backend.blocked_by_route_contract)
        "blocked_consistent"
    else
        "ready_consistent";

    return .{
        .model_name = backend.model_name,
        .lane = backend.lane,
        .route_kind = backend.route_kind,
        .source_event = backend.observed_event,
        .target_event = request.observed_event,
        .discriminant_preserved = discriminant_preserved,
        .polarity_preserved = polarity_preserved,
        .obligation_refined = obligation_refined,
        .numerics_preserved = numerics_preserved,
        .effects_preserved = effects_preserved,
        .split_brain = split_brain,
        .observed_relation = relation,
        .truth_transport_closure = !split_brain,
        .next_action = if (split_brain)
            "repair_truth_transport_split_brain"
        else
            request.next_action,
    };
}

fn writeWitness(path: []const u8, witness: TruthTransportWitness) !void {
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
    var backend_path: ?[]const u8 = null;
    var request_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--live-backend")) {
            i += 1;
            if (i >= args.len) return error.MissingLiveBackendWitnessPath;
            backend_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--live-request")) {
            i += 1;
            if (i >= args.len) return error.MissingLiveRequestWitnessPath;
            request_path = args[i];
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

    const resolved_backend_path = backend_path orelse return error.MissingLiveBackendWitnessPath;
    const resolved_request_path = request_path orelse return error.MissingLiveRequestWitnessPath;

    const backend = try loadJson(LiveBackendExecutionWitness, alloc, resolved_backend_path);
    const request = try loadJson(LiveRequestShellWitness, alloc, resolved_request_path);
    const witness = try buildWitness(backend, request);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_request_path);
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
        "truth transport witness emitted\n  live_backend={s}\n  live_request={s}\n  witness={s}\n  relation={s}\n  next_action={s}\n",
        .{
            resolved_backend_path,
            resolved_request_path,
            witness_path,
            witness.observed_relation,
            witness.next_action,
        },
    );
}

test "blocked transport remains consistent across backend and request shells" {
    const backend = LiveBackendExecutionWitness{
        .witness_kind = "live_backend_execution_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "bounded_frontier",
        .blocked_by_route_contract = true,
        .observed_event = "route_blocked_live",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "attach_live_request_shell_witness",
    };
    const request = LiveRequestShellWitness{
        .witness_kind = "live_request_shell_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "bounded_frontier",
        .observed_event = "raw_front_door_blocked",
        .alignment = "blocked_consistent",
        .request_ready = false,
        .blocked = true,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "route_to_isolated_stream",
    };

    const witness = try buildWitness(backend, request);
    try std.testing.expect(witness.truth_transport_closure);
    try std.testing.expect(!witness.split_brain);
    try std.testing.expectEqualStrings("blocked_consistent", witness.observed_relation);
    try std.testing.expectEqualStrings("route_to_isolated_stream", witness.next_action);
}

test "polarity drift is reported as split brain" {
    const backend = LiveBackendExecutionWitness{
        .witness_kind = "live_backend_execution_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "bounded_frontier",
        .blocked_by_route_contract = true,
        .observed_event = "route_blocked_live",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "attach_live_request_shell_witness",
    };
    const request = LiveRequestShellWitness{
        .witness_kind = "live_request_shell_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "bounded_frontier",
        .observed_event = "raw_front_door_ready",
        .alignment = "front_door_wider_than_live_shell",
        .request_ready = true,
        .blocked = false,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "investigate_route_contract_split_brain",
    };

    const witness = try buildWitness(backend, request);
    try std.testing.expect(!witness.truth_transport_closure);
    try std.testing.expect(witness.split_brain);
    try std.testing.expectEqualStrings("split_brain_detected", witness.observed_relation);
    try std.testing.expectEqualStrings("repair_truth_transport_split_brain", witness.next_action);
}
