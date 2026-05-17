const std = @import("std");
const json = std.json;

const LiveRequestShellWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    observed_event: []const u8,
    alignment: []const u8,
    request_ready: bool,
    blocked: bool,
    requires_process_isolation: bool,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const RuntimeWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    runtime_family: []const u8,
    invocation_ok: bool,
    observed_output_tag: []const u8,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const IsolatedRouteExecutionWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "isolated_route_execution_witness",
    route_family: []const u8 = "request_shell_to_isolated_runtime",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    route_action: []const u8,
    request_event: []const u8,
    runtime_family: []const u8,
    runtime_runner: []const u8,
    runtime_output_tag: []const u8,
    discriminant_preserved: bool,
    request_truth_consistent: bool,
    route_runner_consistent: bool,
    numerics_preserved: bool,
    effects_preserved: bool,
    split_brain: bool,
    observed_relation: []const u8,
    route_reified: bool,
    isolated_route_execution_closure: bool,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\isolated-route-execution-witness - prove that a blocked isolated route owns a live downstream runtime
        \\
        \\Usage:
        \\  isolated-route-execution-witness --live-request <live_request_shell_witness.json> --runtime <runtime_witness.json>
        \\      [--witness-out <isolated_route_execution_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Reify `route_to_isolated_stream` from a request-shell next-action string
        \\  into a route-owned execution truth that is coherent with a real isolated runtime witness.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, request_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(request_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "isolated_route_execution_witness.json" });
}

fn loadJson(comptime T: type, alloc: std.mem.Allocator, path: []const u8) !T {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(T, alloc, text, .{ .ignore_unknown_fields = true });
    return parsed.value;
}

fn buildWitness(
    request: LiveRequestShellWitness,
    runtime: RuntimeWitness,
) !IsolatedRouteExecutionWitness {
    if (!std.mem.eql(u8, request.witness_kind, "live_request_shell_witness")) {
        return error.ExpectedLiveRequestShellWitness;
    }
    if (!std.mem.eql(u8, runtime.witness_kind, "runtime_witness")) {
        return error.ExpectedRuntimeWitness;
    }

    const discriminant_preserved =
        std.mem.eql(u8, request.model_name, runtime.model_name) and
        std.mem.eql(u8, request.lane, runtime.lane) and
        std.mem.eql(u8, request.route_kind, runtime.route_kind);

    const request_truth_consistent =
        request.blocked and
        !request.request_ready and
        request.requires_process_isolation and
        std.mem.eql(u8, request.alignment, "blocked_consistent") and
        std.mem.eql(u8, request.next_action, "route_to_isolated_stream");

    const route_runner_consistent =
        std.mem.eql(u8, runtime.runner, "route_to_isolated_stream") and
        runtime.invocation_ok;

    const numerics_preserved = request.numerics_known == runtime.numerics_known;
    const effects_preserved = request.effects_known == runtime.effects_known;

    const split_brain =
        !discriminant_preserved or
        !request_truth_consistent or
        !route_runner_consistent or
        !numerics_preserved or
        !effects_preserved;

    const route_reified = !split_brain;
    const relation = if (split_brain)
        "isolated_route_split_brain"
    else
        "blocked_route_owns_live_runtime";

    return .{
        .model_name = request.model_name,
        .lane = request.lane,
        .route_kind = request.route_kind,
        .route_action = request.next_action,
        .request_event = request.observed_event,
        .runtime_family = runtime.runtime_family,
        .runtime_runner = runtime.runner,
        .runtime_output_tag = runtime.observed_output_tag,
        .discriminant_preserved = discriminant_preserved,
        .request_truth_consistent = request_truth_consistent,
        .route_runner_consistent = route_runner_consistent,
        .numerics_preserved = numerics_preserved,
        .effects_preserved = effects_preserved,
        .split_brain = split_brain,
        .observed_relation = relation,
        .route_reified = route_reified,
        .isolated_route_execution_closure = route_reified,
        .next_action = if (route_reified)
            "promote_isolated_route_launch_meta"
        else
            "repair_isolated_route_execution_split_brain",
    };
}

fn writeWitness(path: []const u8, witness: IsolatedRouteExecutionWitness) !void {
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
    var request_path: ?[]const u8 = null;
    var runtime_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--live-request")) {
            i += 1;
            if (i >= args.len) return error.MissingLiveRequestWitnessPath;
            request_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--runtime")) {
            i += 1;
            if (i >= args.len) return error.MissingRuntimeWitnessPath;
            runtime_path = args[i];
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

    const resolved_request_path = request_path orelse return error.MissingLiveRequestWitnessPath;
    const resolved_runtime_path = runtime_path orelse return error.MissingRuntimeWitnessPath;

    const request = try loadJson(LiveRequestShellWitness, alloc, resolved_request_path);
    const runtime = try loadJson(RuntimeWitness, alloc, resolved_runtime_path);
    const witness = try buildWitness(request, runtime);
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
        "isolated route execution witness emitted\n  live_request={s}\n  runtime={s}\n  witness={s}\n  relation={s}\n  next_action={s}\n",
        .{
            resolved_request_path,
            resolved_runtime_path,
            witness_path,
            witness.observed_relation,
            witness.next_action,
        },
    );
}

test "blocked request route owns a live isolated runtime" {
    const request = LiveRequestShellWitness{
        .witness_kind = "live_request_shell_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .observed_event = "raw_front_door_blocked",
        .alignment = "blocked_consistent",
        .request_ready = false,
        .blocked = true,
        .requires_process_isolation = true,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "route_to_isolated_stream",
    };
    const runtime = RuntimeWitness{
        .witness_kind = "runtime_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .runtime_family = "isolated_stream_runtime",
        .invocation_ok = true,
        .observed_output_tag = "stream_stub_invocation_ok",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_isolated_stub_performance_witness",
    };

    const witness = try buildWitness(request, runtime);
    try std.testing.expect(witness.isolated_route_execution_closure);
    try std.testing.expect(witness.route_reified);
    try std.testing.expect(!witness.split_brain);
    try std.testing.expectEqualStrings("blocked_route_owns_live_runtime", witness.observed_relation);
    try std.testing.expectEqualStrings("promote_isolated_route_launch_meta", witness.next_action);
}

test "route/runtime mismatch becomes isolated route split brain" {
    const request = LiveRequestShellWitness{
        .witness_kind = "live_request_shell_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .observed_event = "raw_front_door_blocked",
        .alignment = "blocked_consistent",
        .request_ready = false,
        .blocked = true,
        .requires_process_isolation = true,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "route_to_isolated_stream",
    };
    const runtime = RuntimeWitness{
        .witness_kind = "runtime_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_process",
        .runtime_family = "isolated_process_runtime",
        .invocation_ok = true,
        .observed_output_tag = "process_stub_invocation_ok",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_isolated_stub_performance_witness",
    };

    const witness = try buildWitness(request, runtime);
    try std.testing.expect(!witness.isolated_route_execution_closure);
    try std.testing.expect(!witness.route_reified);
    try std.testing.expect(witness.split_brain);
    try std.testing.expectEqualStrings("isolated_route_split_brain", witness.observed_relation);
    try std.testing.expectEqualStrings("repair_isolated_route_execution_split_brain", witness.next_action);
}
