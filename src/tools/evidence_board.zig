const std = @import("std");
const json = std.json;

const ClosureStage = enum(u8) {
    callsite_artifact_closure = 1,
    isolated_runner_ticket_closure = 2,
    execution_stub_closure = 3,
    runtime_execution_closure = 4,
    bounded_performance_closure = 5,
    backend_measured_closure = 6,
    live_backend_execution_closure = 7,
    live_request_shell_closure = 8,
    isolated_route_execution_closure = 9,
    route_tensor_admission_closure = 10,
    router_runtime_object_closure = 11,
    router_runtime_live_shell_closure = 12,
    route_tensor_ingress_closure = 13,
};

const EvidenceRecord = struct {
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    stage: ClosureStage,
    next_action: []const u8,
    numerics_known: ?bool = null,
    effects_known: ?bool = null,
};

const JoinedResidue = struct {
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    highest_stage: ClosureStage,
    next_action: []const u8,
    source_count: usize,
    has_artifact: bool,
    has_ticket: bool,
    has_stub_binding: bool,
    has_runtime_witness: bool,
    has_performance_witness: bool,
    has_backend_witness: bool,
    has_live_backend_witness: bool,
    has_live_request_shell_witness: bool,
    has_isolated_route_execution_witness: bool,
    has_route_tensor_admission_witness: bool,
    has_router_runtime_object_witness: bool,
    has_router_runtime_live_shell_witness: bool,
    has_route_tensor_ingress_witness: bool,
    numerics_known: ?bool = null,
    effects_known: ?bool = null,
    pressure_score: u32,
};

const Board = struct {
    kind: []const u8 = "evidence_pressure_board",
    total_inputs: usize,
    joined_residues: usize,
    callsite_artifact_residues: usize,
    isolated_runner_ticket_residues: usize,
    execution_stub_residues: usize,
    runtime_execution_residues: usize,
    bounded_performance_residues: usize,
    backend_measured_residues: usize,
    live_backend_execution_residues: usize,
    live_request_shell_residues: usize,
    isolated_route_execution_residues: usize,
    route_tensor_admission_residues: usize,
    router_runtime_object_residues: usize,
    router_runtime_live_shell_residues: usize,
    route_tensor_ingress_residues: usize,
    numerics_unknown_residues: usize,
    effects_unknown_residues: usize,
    dominant_next_action: []const u8,
    dominant_reason: []const u8,
    residues: []const JoinedResidue,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\evidence-board - deterministic closure-pressure board for evidence objects
        \\
        \\Usage:
        \\  evidence-board --input <frontier_packet.json|runner_ticket.json> [--input <...>] [--json]
        \\
        \\Purpose:
        \\  Join packet/ticket evidence into one bounded closure-pressure surface.
        \\  This is the lawful handoff point for any future local assistant:
        \\  the assistant may read this board, but it must not invent policy
        \\  upstream of it.
        \\
    , .{}) catch {};
}

fn getField(obj: json.ObjectMap, key: []const u8) !json.Value {
    return obj.get(key) orelse error.MissingField;
}

fn getString(obj: json.ObjectMap, key: []const u8) ![]const u8 {
    const value = try getField(obj, key);
    return switch (value) {
        .string => |s| s,
        else => error.ExpectedString,
    };
}

fn getBool(obj: json.ObjectMap, key: []const u8) !bool {
    const value = try getField(obj, key);
    return switch (value) {
        .bool => |b| b,
        else => error.ExpectedBool,
    };
}

fn getObject(obj: json.ObjectMap, key: []const u8) !json.ObjectMap {
    const value = try getField(obj, key);
    return switch (value) {
        .object => |o| o,
        else => error.ExpectedObject,
    };
}

fn getOptionalObject(obj: json.ObjectMap, key: []const u8) ?json.ObjectMap {
    if (obj.get(key)) |value| {
        return switch (value) {
            .object => |o| o,
            else => null,
        };
    }
    return null;
}

fn getOptionalBool(obj: json.ObjectMap, key: []const u8) ?bool {
    if (obj.get(key)) |value| {
        return switch (value) {
            .bool => |b| b,
            else => null,
        };
    }
    return null;
}

fn parseRecord(value: json.Value) !EvidenceRecord {
    const root = switch (value) {
        .object => |o| o,
        else => return error.ExpectedObject,
    };

    if (root.get("ticket_kind")) |kind_value| {
        switch (kind_value) {
            .string => |s| {
                if (std.mem.eql(u8, s, "isolated_runner_ticket")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .isolated_runner_ticket_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
            },
            else => {},
        }
    }

    if (root.get("witness_kind")) |kind_value| {
        switch (kind_value) {
            .string => |s| {
                if (std.mem.eql(u8, s, "stub_binding_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .execution_stub_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
                if (std.mem.eql(u8, s, "runtime_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .runtime_execution_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
                if (std.mem.eql(u8, s, "performance_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .bounded_performance_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
                if (std.mem.eql(u8, s, "backend_performance_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .backend_measured_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
                if (std.mem.eql(u8, s, "live_backend_execution_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .live_backend_execution_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
                if (std.mem.eql(u8, s, "live_request_shell_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .live_request_shell_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_known"),
                        .effects_known = try getBool(root, "effects_known"),
                    };
                }
                if (std.mem.eql(u8, s, "isolated_route_execution_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .isolated_route_execution_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = try getBool(root, "numerics_preserved"),
                        .effects_known = try getBool(root, "effects_preserved"),
                    };
                }
                if (std.mem.eql(u8, s, "route_tensor_admission_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .route_tensor_admission_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = null,
                        .effects_known = null,
                    };
                }
                if (std.mem.eql(u8, s, "router_topk_permute_runtime_object_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .router_runtime_object_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = null,
                        .effects_known = null,
                    };
                }
                if (std.mem.eql(u8, s, "router_runtime_live_shell_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .router_runtime_live_shell_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = null,
                        .effects_known = null,
                    };
                }
                if (std.mem.eql(u8, s, "route_tensor_ingress_witness")) {
                    return .{
                        .model_name = try getString(root, "model_name"),
                        .lane = try getString(root, "lane"),
                        .route_kind = try getString(root, "route_kind"),
                        .stage = .route_tensor_ingress_closure,
                        .next_action = try getString(root, "next_action"),
                        .numerics_known = null,
                        .effects_known = null,
                    };
                }
            },
            else => {},
        }
    }

    if (root.get("route") != null and root.get("execution_contract") != null) {
        const route = try getObject(root, "route");
        var numerics_known: ?bool = null;
        var effects_known: ?bool = null;

        if (getOptionalObject(root, "custom_op_report")) |report| {
            if (getOptionalObject(report, "spec")) |spec| {
                numerics_known = getOptionalBool(spec, "numerics_known");
                effects_known = getOptionalBool(spec, "effects_known");
            }
        }

        return .{
            .model_name = try getString(root, "model_name"),
            .lane = try getString(route, "lane"),
            .route_kind = try getString(route, "kind"),
            .stage = .callsite_artifact_closure,
            .next_action = try getString(route, "next_action"),
            .numerics_known = numerics_known,
            .effects_known = effects_known,
        };
    }

    return error.UnsupportedEvidenceShape;
}

fn mergeKnownBool(current: ?bool, incoming: ?bool) ?bool {
    if (current == null) return incoming;
    if (incoming == null) return current;
    return current.? and incoming.?;
}

fn computePressureScore(residue: JoinedResidue) u32 {
    var score: u32 = switch (residue.highest_stage) {
        .callsite_artifact_closure => 10,
        .isolated_runner_ticket_closure => 20,
        .execution_stub_closure => 30,
        .runtime_execution_closure => 40,
        .bounded_performance_closure => 50,
        .backend_measured_closure => 60,
        .live_backend_execution_closure => 70,
        .live_request_shell_closure => 80,
        .isolated_route_execution_closure => 90,
        .route_tensor_admission_closure => 88,
        .router_runtime_object_closure => 92,
        .router_runtime_live_shell_closure => 94,
        .route_tensor_ingress_closure => 96,
    };

    if (residue.numerics_known != null and !residue.numerics_known.?) score += 5;
    if (residue.effects_known != null and !residue.effects_known.?) score += 3;
    if (residue.has_artifact and residue.has_ticket) score += 2;

    return score;
}

fn joinRecord(residues: *std.ArrayList(JoinedResidue), record: EvidenceRecord, alloc: std.mem.Allocator) !void {
    for (residues.items) |*residue| {
        if (std.mem.eql(u8, residue.model_name, record.model_name) and
            std.mem.eql(u8, residue.lane, record.lane))
        {
            residue.source_count += 1;
            residue.has_artifact = residue.has_artifact or record.stage == .callsite_artifact_closure;
            residue.has_ticket = residue.has_ticket or record.stage == .isolated_runner_ticket_closure;
            residue.has_stub_binding = residue.has_stub_binding or record.stage == .execution_stub_closure;
            residue.has_runtime_witness = residue.has_runtime_witness or record.stage == .runtime_execution_closure;
            residue.has_performance_witness = residue.has_performance_witness or record.stage == .bounded_performance_closure;
            residue.has_backend_witness = residue.has_backend_witness or record.stage == .backend_measured_closure;
            residue.has_live_backend_witness = residue.has_live_backend_witness or record.stage == .live_backend_execution_closure;
            residue.has_live_request_shell_witness = residue.has_live_request_shell_witness or record.stage == .live_request_shell_closure;
            residue.has_isolated_route_execution_witness = residue.has_isolated_route_execution_witness or record.stage == .isolated_route_execution_closure;
            residue.has_route_tensor_admission_witness = residue.has_route_tensor_admission_witness or record.stage == .route_tensor_admission_closure;
            residue.has_router_runtime_object_witness = residue.has_router_runtime_object_witness or record.stage == .router_runtime_object_closure;
            residue.has_router_runtime_live_shell_witness = residue.has_router_runtime_live_shell_witness or record.stage == .router_runtime_live_shell_closure;
            residue.has_route_tensor_ingress_witness = residue.has_route_tensor_ingress_witness or record.stage == .route_tensor_ingress_closure;
            residue.numerics_known = mergeKnownBool(residue.numerics_known, record.numerics_known);
            residue.effects_known = mergeKnownBool(residue.effects_known, record.effects_known);

            if (@intFromEnum(record.stage) > @intFromEnum(residue.highest_stage)) {
                residue.highest_stage = record.stage;
                residue.route_kind = record.route_kind;
                residue.next_action = record.next_action;
            }

            residue.pressure_score = computePressureScore(residue.*);
            return;
        }
    }

    var residue = JoinedResidue{
        .model_name = record.model_name,
        .lane = record.lane,
        .route_kind = record.route_kind,
        .highest_stage = record.stage,
        .next_action = record.next_action,
        .source_count = 1,
        .has_artifact = record.stage == .callsite_artifact_closure,
        .has_ticket = record.stage == .isolated_runner_ticket_closure,
        .has_stub_binding = record.stage == .execution_stub_closure,
        .has_runtime_witness = record.stage == .runtime_execution_closure,
        .has_performance_witness = record.stage == .bounded_performance_closure,
        .has_backend_witness = record.stage == .backend_measured_closure,
        .has_live_backend_witness = record.stage == .live_backend_execution_closure,
        .has_live_request_shell_witness = record.stage == .live_request_shell_closure,
        .has_isolated_route_execution_witness = record.stage == .isolated_route_execution_closure,
        .has_route_tensor_admission_witness = record.stage == .route_tensor_admission_closure,
        .has_router_runtime_object_witness = record.stage == .router_runtime_object_closure,
        .has_router_runtime_live_shell_witness = record.stage == .router_runtime_live_shell_closure,
        .has_route_tensor_ingress_witness = record.stage == .route_tensor_ingress_closure,
        .numerics_known = record.numerics_known,
        .effects_known = record.effects_known,
        .pressure_score = 0,
    };
    residue.pressure_score = computePressureScore(residue);
    try residues.append(alloc, residue);
}

fn buildBoard(alloc: std.mem.Allocator, residues: []const JoinedResidue, total_inputs: usize) !Board {
    var artifact_count: usize = 0;
    var ticket_count: usize = 0;
    var stub_count: usize = 0;
    var runtime_count: usize = 0;
    var performance_count: usize = 0;
    var backend_count: usize = 0;
    var live_backend_count: usize = 0;
    var live_request_count: usize = 0;
    var isolated_route_count: usize = 0;
    var route_tensor_admission_count: usize = 0;
    var router_runtime_object_count: usize = 0;
    var router_runtime_live_shell_count: usize = 0;
    var route_tensor_ingress_count: usize = 0;
    var numerics_unknown_count: usize = 0;
    var effects_unknown_count: usize = 0;
    var dominant_index: ?usize = null;

    for (residues, 0..) |residue, idx| {
        switch (residue.highest_stage) {
            .callsite_artifact_closure => artifact_count += 1,
            .isolated_runner_ticket_closure => ticket_count += 1,
            .execution_stub_closure => stub_count += 1,
            .runtime_execution_closure => runtime_count += 1,
            .bounded_performance_closure => performance_count += 1,
            .backend_measured_closure => backend_count += 1,
            .live_backend_execution_closure => live_backend_count += 1,
            .live_request_shell_closure => live_request_count += 1,
            .isolated_route_execution_closure => isolated_route_count += 1,
            .route_tensor_admission_closure => route_tensor_admission_count += 1,
            .router_runtime_object_closure => router_runtime_object_count += 1,
            .router_runtime_live_shell_closure => router_runtime_live_shell_count += 1,
            .route_tensor_ingress_closure => route_tensor_ingress_count += 1,
        }

        if (residue.numerics_known != null and !residue.numerics_known.?) numerics_unknown_count += 1;
        if (residue.effects_known != null and !residue.effects_known.?) effects_unknown_count += 1;

        if (dominant_index == null or residue.pressure_score > residues[dominant_index.?].pressure_score) {
            dominant_index = idx;
        }
    }

    const dominant_next_action: []const u8 = if (dominant_index) |idx|
        residues[idx].next_action
    else
        "none";

    const dominant_reason = if (dominant_index) |idx|
        try std.fmt.allocPrint(
            alloc,
            "Highest unresolved joined residue is model '{s}' on lane '{s}' at {s}; compress this seam by '{s}' before expanding language, policy, or new frontiers.",
            .{
                residues[idx].model_name,
                residues[idx].lane,
                @tagName(residues[idx].highest_stage),
                residues[idx].next_action,
            },
        )
    else
        try std.fmt.allocPrint(
            alloc,
            "No evidence inputs were supplied, so there is no lawful closure pressure to compress.",
            .{},
        );

    return .{
        .total_inputs = total_inputs,
        .joined_residues = residues.len,
        .callsite_artifact_residues = artifact_count,
        .isolated_runner_ticket_residues = ticket_count,
        .execution_stub_residues = stub_count,
        .runtime_execution_residues = runtime_count,
        .bounded_performance_residues = performance_count,
        .backend_measured_residues = backend_count,
        .live_backend_execution_residues = live_backend_count,
        .live_request_shell_residues = live_request_count,
        .isolated_route_execution_residues = isolated_route_count,
        .route_tensor_admission_residues = route_tensor_admission_count,
        .router_runtime_object_residues = router_runtime_object_count,
        .router_runtime_live_shell_residues = router_runtime_live_shell_count,
        .route_tensor_ingress_residues = route_tensor_ingress_count,
        .numerics_unknown_residues = numerics_unknown_count,
        .effects_unknown_residues = effects_unknown_count,
        .dominant_next_action = dominant_next_action,
        .dominant_reason = dominant_reason,
        .residues = residues,
    };
}

fn printHuman(board: Board) !void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    try stdout.writeAll("Evidence pressure board\n");
    try stdout.print("  total inputs: {d}\n", .{board.total_inputs});
    try stdout.print("  joined residues: {d}\n", .{board.joined_residues});
    try stdout.print(
        "  closure counts: artifact={d}, ticket={d}, stub={d}, runtime={d}, perf={d}, backend={d}, live={d}, request={d}, route_exec={d}, route_tensor={d}, router_runtime={d}, router_live_shell={d}, route_tensor_ingress={d}\n",
        .{
            board.callsite_artifact_residues,
            board.isolated_runner_ticket_residues,
            board.execution_stub_residues,
            board.runtime_execution_residues,
            board.bounded_performance_residues,
            board.backend_measured_residues,
            board.live_backend_execution_residues,
            board.live_request_shell_residues,
            board.isolated_route_execution_residues,
            board.route_tensor_admission_residues,
            board.router_runtime_object_residues,
            board.router_runtime_live_shell_residues,
            board.route_tensor_ingress_residues,
        },
    );
    try stdout.print(
        "  unknown contracts: numerics={d}, effects={d}\n",
        .{ board.numerics_unknown_residues, board.effects_unknown_residues },
    );
    try stdout.print("  dominant next action: {s}\n", .{board.dominant_next_action});
    try stdout.print("  dominant reason: {s}\n", .{board.dominant_reason});

    try stdout.writeAll("\nJoined residues:\n");
    for (board.residues) |residue| {
        try stdout.print(
            "  model={s} lane={s} stage={s} sources={d} pressure={d}\n",
            .{
                residue.model_name,
                residue.lane,
                @tagName(residue.highest_stage),
                residue.source_count,
                residue.pressure_score,
            },
        );
        try stdout.print(
            "    route_kind={s} next={s} artifact={any} ticket={any} stub={any} runtime={any} perf={any} backend={any} live={any} request={any} route_exec={any} route_tensor={any} router_runtime={any} router_live_shell={any} route_tensor_ingress={any}\n",
            .{
                residue.route_kind,
                residue.next_action,
                residue.has_artifact,
                residue.has_ticket,
                residue.has_stub_binding,
                residue.has_runtime_witness,
                residue.has_performance_witness,
                residue.has_backend_witness,
                residue.has_live_backend_witness,
                residue.has_live_request_shell_witness,
                residue.has_isolated_route_execution_witness,
                residue.has_route_tensor_admission_witness,
                residue.has_router_runtime_object_witness,
                residue.has_router_runtime_live_shell_witness,
                residue.has_route_tensor_ingress_witness,
            },
        );
        try stdout.print(
            "    numerics_known={any} effects_known={any}\n",
            .{ residue.numerics_known, residue.effects_known },
        );
    }
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var emit_json = false;
    var input_paths = std.ArrayList([]const u8){};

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
        if (std.mem.eql(u8, arg, "--input")) {
            i += 1;
            if (i >= args.len) return error.MissingInputPath;
            try input_paths.append(alloc, args[i]);
            continue;
        }
        return error.UnexpectedArgument;
    }

    if (input_paths.items.len == 0) return error.MissingInputPath;

    var residues = std.ArrayList(JoinedResidue){};
    for (input_paths.items) |path| {
        const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
        var parsed = try json.parseFromSlice(json.Value, alloc, text, .{});
        defer parsed.deinit();
        const record = try parseRecord(parsed.value);
        try joinRecord(&residues, record, alloc);
    }

    const board = try buildBoard(alloc, residues.items, input_paths.items.len);
    if (emit_json) {
        const stdout = std.fs.File.stdout().deprecatedWriter();
        try stdout.print("{f}\n", .{json.fmt(board, .{ .whitespace = .indent_2 })});
        return;
    }

    try printHuman(board);
}

test "joins packet and ticket into one higher closure residue" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const packet_text =
        \\{
        \\  "model_name": "Qwen/Qwen2.5-0.5B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;
    const ticket_text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;

    var packet_parsed = try json.parseFromSlice(json.Value, alloc, packet_text, .{});
    defer packet_parsed.deinit();
    var ticket_parsed = try json.parseFromSlice(json.Value, alloc, ticket_text, .{});
    defer ticket_parsed.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(packet_parsed.value), alloc);
    try joinRecord(&residues, try parseRecord(ticket_parsed.value), alloc);

    try std.testing.expectEqual(@as(usize, 1), residues.items.len);
    try std.testing.expectEqual(ClosureStage.isolated_runner_ticket_closure, residues.items[0].highest_stage);
    try std.testing.expectEqualStrings("bind_isolated_runner_stub", residues.items[0].next_action);
    try std.testing.expect(residues.items[0].has_artifact);
    try std.testing.expect(residues.items[0].has_ticket);
    try std.testing.expect(!residues.items[0].has_stub_binding);
    try std.testing.expect(!residues.items[0].has_runtime_witness);
    try std.testing.expect(!residues.items[0].has_performance_witness);
    try std.testing.expect(!residues.items[0].has_backend_witness);
    try std.testing.expect(!residues.items[0].has_live_backend_witness);
    try std.testing.expectEqual(@as(?bool, false), residues.items[0].numerics_known);
}

test "board counts separate residues and unknown contract pressure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const ticket_a =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Model/A",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"custom_a",
        \\  "numerics_known":false,
        \\  "effects_known":false,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    const packet_b =
        \\{
        \\  "model_name":"Model/B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "spec": {
        \\      "numerics_known": true,
        \\      "effects_known": true
        \\    }
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;

    var parsed_a = try json.parseFromSlice(json.Value, alloc, ticket_a, .{});
    defer parsed_a.deinit();
    var parsed_b = try json.parseFromSlice(json.Value, alloc, packet_b, .{});
    defer parsed_b.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_a.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_b.value), alloc);

    const board = try buildBoard(alloc, residues.items, 2);
    try std.testing.expectEqual(@as(usize, 2), board.joined_residues);
    try std.testing.expectEqual(@as(usize, 1), board.callsite_artifact_residues);
    try std.testing.expectEqual(@as(usize, 1), board.isolated_runner_ticket_residues);
    try std.testing.expectEqual(@as(usize, 0), board.execution_stub_residues);
    try std.testing.expectEqual(@as(usize, 0), board.runtime_execution_residues);
    try std.testing.expectEqual(@as(usize, 0), board.bounded_performance_residues);
    try std.testing.expectEqual(@as(usize, 0), board.backend_measured_residues);
    try std.testing.expectEqual(@as(usize, 1), board.numerics_unknown_residues);
    try std.testing.expectEqual(@as(usize, 1), board.effects_unknown_residues);
    try std.testing.expectEqualStrings("bind_isolated_runner_stub", board.dominant_next_action);
}

test "board promotes ticket residual into execution stub closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const packet_text =
        \\{
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "spec": {
        \\      "numerics_known": false,
        \\      "effects_known": true
        \\    }
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;
    const ticket_text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    const stub_text =
        \\{
        \\  "witness_kind":"stub_binding_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "execution_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_runtime_witness"
        \\}
    ;

    var parsed_packet = try json.parseFromSlice(json.Value, alloc, packet_text, .{});
    defer parsed_packet.deinit();
    var parsed_ticket = try json.parseFromSlice(json.Value, alloc, ticket_text, .{});
    defer parsed_ticket.deinit();
    var parsed_stub = try json.parseFromSlice(json.Value, alloc, stub_text, .{});
    defer parsed_stub.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_packet.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_ticket.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_stub.value), alloc);

    const board = try buildBoard(alloc, residues.items, 3);
    try std.testing.expectEqual(@as(usize, 1), board.joined_residues);
    try std.testing.expectEqual(@as(usize, 1), board.execution_stub_residues);
    try std.testing.expectEqualStrings("collect_isolated_stub_runtime_witness", board.dominant_next_action);
    try std.testing.expectEqual(ClosureStage.execution_stub_closure, board.residues[0].highest_stage);
    try std.testing.expect(board.residues[0].has_stub_binding);
    try std.testing.expect(!board.residues[0].has_runtime_witness);
    try std.testing.expect(!board.residues[0].has_performance_witness);
    try std.testing.expect(!board.residues[0].has_backend_witness);
}

test "board promotes execution residual into runtime closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const packet_text =
        \\{
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "spec": {
        \\      "numerics_known": false,
        \\      "effects_known": true
        \\    }
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;
    const ticket_text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    const stub_text =
        \\{
        \\  "witness_kind":"stub_binding_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "execution_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_runtime_witness"
        \\}
    ;
    const runtime_text =
        \\{
        \\  "witness_kind":"runtime_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "runtime_closure":true,
        \\  "invocation_ok":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_performance_witness"
        \\}
    ;

    var parsed_packet = try json.parseFromSlice(json.Value, alloc, packet_text, .{});
    defer parsed_packet.deinit();
    var parsed_ticket = try json.parseFromSlice(json.Value, alloc, ticket_text, .{});
    defer parsed_ticket.deinit();
    var parsed_stub = try json.parseFromSlice(json.Value, alloc, stub_text, .{});
    defer parsed_stub.deinit();
    var parsed_runtime = try json.parseFromSlice(json.Value, alloc, runtime_text, .{});
    defer parsed_runtime.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_packet.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_ticket.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_stub.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_runtime.value), alloc);

    const board = try buildBoard(alloc, residues.items, 4);
    try std.testing.expectEqual(@as(usize, 1), board.joined_residues);
    try std.testing.expectEqual(@as(usize, 1), board.runtime_execution_residues);
    try std.testing.expectEqualStrings("collect_isolated_stub_performance_witness", board.dominant_next_action);
    try std.testing.expectEqual(ClosureStage.runtime_execution_closure, board.residues[0].highest_stage);
    try std.testing.expect(board.residues[0].has_runtime_witness);
    try std.testing.expect(!board.residues[0].has_performance_witness);
    try std.testing.expect(!board.residues[0].has_backend_witness);
}

test "board promotes runtime residual into bounded performance closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const packet_text =
        \\{
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "spec": {
        \\      "numerics_known": false,
        \\      "effects_known": true
        \\    }
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;
    const ticket_text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    const stub_text =
        \\{
        \\  "witness_kind":"stub_binding_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "execution_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_runtime_witness"
        \\}
    ;
    const runtime_text =
        \\{
        \\  "witness_kind":"runtime_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "runtime_closure":true,
        \\  "invocation_ok":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_performance_witness"
        \\}
    ;
    const perf_text =
        \\{
        \\  "witness_kind":"performance_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "performance_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_backend_performance_witness"
        \\}
    ;

    var parsed_packet = try json.parseFromSlice(json.Value, alloc, packet_text, .{});
    defer parsed_packet.deinit();
    var parsed_ticket = try json.parseFromSlice(json.Value, alloc, ticket_text, .{});
    defer parsed_ticket.deinit();
    var parsed_stub = try json.parseFromSlice(json.Value, alloc, stub_text, .{});
    defer parsed_stub.deinit();
    var parsed_runtime = try json.parseFromSlice(json.Value, alloc, runtime_text, .{});
    defer parsed_runtime.deinit();
    var parsed_perf = try json.parseFromSlice(json.Value, alloc, perf_text, .{});
    defer parsed_perf.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_packet.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_ticket.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_stub.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_runtime.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_perf.value), alloc);

    const board = try buildBoard(alloc, residues.items, 5);
    try std.testing.expectEqual(@as(usize, 1), board.joined_residues);
    try std.testing.expectEqual(@as(usize, 1), board.bounded_performance_residues);
    try std.testing.expectEqualStrings("collect_backend_performance_witness", board.dominant_next_action);
    try std.testing.expectEqual(ClosureStage.bounded_performance_closure, board.residues[0].highest_stage);
    try std.testing.expect(board.residues[0].has_performance_witness);
    try std.testing.expect(!board.residues[0].has_backend_witness);
    try std.testing.expect(!board.residues[0].has_live_backend_witness);
}

test "board promotes bounded performance residual into backend measured closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const packet_text =
        \\{
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "spec": {
        \\      "numerics_known": false,
        \\      "effects_known": true
        \\    }
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;
    const ticket_text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    const stub_text =
        \\{
        \\  "witness_kind":"stub_binding_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "execution_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_runtime_witness"
        \\}
    ;
    const runtime_text =
        \\{
        \\  "witness_kind":"runtime_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "runtime_closure":true,
        \\  "invocation_ok":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_performance_witness"
        \\}
    ;
    const perf_text =
        \\{
        \\  "witness_kind":"performance_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "performance_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_backend_performance_witness"
        \\}
    ;
    const backend_text =
        \\{
        \\  "witness_kind":"backend_performance_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "selected_backend":"metal",
        \\  "selected_latency_ms":8.0,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_live_backend_execution_witness"
        \\}
    ;

    var parsed_packet = try json.parseFromSlice(json.Value, alloc, packet_text, .{});
    defer parsed_packet.deinit();
    var parsed_ticket = try json.parseFromSlice(json.Value, alloc, ticket_text, .{});
    defer parsed_ticket.deinit();
    var parsed_stub = try json.parseFromSlice(json.Value, alloc, stub_text, .{});
    defer parsed_stub.deinit();
    var parsed_runtime = try json.parseFromSlice(json.Value, alloc, runtime_text, .{});
    defer parsed_runtime.deinit();
    var parsed_perf = try json.parseFromSlice(json.Value, alloc, perf_text, .{});
    defer parsed_perf.deinit();
    var parsed_backend = try json.parseFromSlice(json.Value, alloc, backend_text, .{});
    defer parsed_backend.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_packet.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_ticket.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_stub.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_runtime.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_perf.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_backend.value), alloc);

    const board = try buildBoard(alloc, residues.items, 6);
    try std.testing.expectEqual(@as(usize, 1), board.joined_residues);
    try std.testing.expectEqual(@as(usize, 1), board.backend_measured_residues);
    try std.testing.expectEqualStrings("collect_live_backend_execution_witness", board.dominant_next_action);
    try std.testing.expectEqual(ClosureStage.backend_measured_closure, board.residues[0].highest_stage);
    try std.testing.expect(board.residues[0].has_backend_witness);
    try std.testing.expect(!board.residues[0].has_live_backend_witness);
}

test "board promotes backend measured residue into live backend execution closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const packet_text =
        \\{
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "spec": {
        \\      "numerics_known": false,
        \\      "effects_known": true
        \\    }
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true
        \\  }
        \\}
    ;
    const ticket_text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    const stub_text =
        \\{
        \\  "witness_kind":"stub_binding_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "execution_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_runtime_witness"
        \\}
    ;
    const runtime_text =
        \\{
        \\  "witness_kind":"runtime_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "runtime_closure":true,
        \\  "invocation_ok":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_isolated_stub_performance_witness"
        \\}
    ;
    const perf_text =
        \\{
        \\  "witness_kind":"performance_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "bound_stub_name":"isolated_stream_stub_v1",
        \\  "performance_closure":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_backend_performance_witness"
        \\}
    ;
    const backend_text =
        \\{
        \\  "witness_kind":"backend_performance_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "selected_backend":"metal",
        \\  "selected_latency_ms":8.0,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"collect_live_backend_execution_witness"
        \\}
    ;
    const live_text =
        \\{
        \\  "witness_kind":"live_backend_execution_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "runtime_family":"isolated_stream_runtime",
        \\  "performance_family":"bounded_stub_performance",
        \\  "live_backend_execution_closure":true,
        \\  "platform":"apple_silicon",
        \\  "selected_backend":"metal",
        \\  "vmfb_path":"router.vmfb",
        \\  "irpa_path":"weights.irpa",
        \\  "artifact_contact_closure":true,
        \\  "artifact_exists":true,
        \\  "vmfb_size_bytes":1024,
        \\  "artifact_sampled_bytes":128,
        \\  "artifact_sample_checksum":456,
        \\  "artifact_probe_latency_ns":11,
        \\  "init_latency_ns":12,
        \\  "forward_latency_ns":13,
        \\  "total_latency_ns":36,
        \\  "invocation_ok":false,
        \\  "blocked_by_route_contract":true,
        \\  "blocked_reason":"route requires isolated process/workspace boundary before ordinary dense forward",
        \\  "observed_event":"route_blocked_live",
        \\  "output_logits_len":0,
        \\  "past_seq":128,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"attach_live_request_shell_witness"
        \\}
    ;

    var parsed_packet = try json.parseFromSlice(json.Value, alloc, packet_text, .{});
    defer parsed_packet.deinit();
    var parsed_ticket = try json.parseFromSlice(json.Value, alloc, ticket_text, .{});
    defer parsed_ticket.deinit();
    var parsed_stub = try json.parseFromSlice(json.Value, alloc, stub_text, .{});
    defer parsed_stub.deinit();
    var parsed_runtime = try json.parseFromSlice(json.Value, alloc, runtime_text, .{});
    defer parsed_runtime.deinit();
    var parsed_perf = try json.parseFromSlice(json.Value, alloc, perf_text, .{});
    defer parsed_perf.deinit();
    var parsed_backend = try json.parseFromSlice(json.Value, alloc, backend_text, .{});
    defer parsed_backend.deinit();
    var parsed_live = try json.parseFromSlice(json.Value, alloc, live_text, .{});
    defer parsed_live.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_packet.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_ticket.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_stub.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_runtime.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_perf.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_backend.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_live.value), alloc);

    const board = try buildBoard(alloc, residues.items, 7);
    try std.testing.expectEqual(@as(usize, 1), board.live_backend_execution_residues);
    try std.testing.expectEqual(ClosureStage.live_backend_execution_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("attach_live_request_shell_witness", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_live_backend_witness);
}

test "board promotes live backend execution residue into live request shell closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const live_text =
        \\{
        \\  "witness_kind":"live_backend_execution_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "runner":"route_to_isolated_stream",
        \\  "runtime_family":"isolated_stream_runtime",
        \\  "performance_family":"bounded_stub_performance",
        \\  "live_backend_execution_closure":true,
        \\  "selected_backend":"metal",
        \\  "vmfb_path":"router.vmfb",
        \\  "irpa_path":"weights.irpa",
        \\  "invocation_ok":false,
        \\  "blocked_by_route_contract":true,
        \\  "observed_event":"route_blocked_live",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"attach_live_request_shell_witness"
        \\}
    ;
    const request_text =
        \\{
        \\  "witness_kind":"live_request_shell_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "endpoint_route":"/v1/chat/completions",
        \\  "pipeline_name":"llm-chat",
        \\  "selected_backend":"metal",
        \\  "request_shell_family":"raw_front_door_preflight",
        \\  "live_request_shell_closure":true,
        \\  "source_live_event":"route_blocked_live",
        \\  "token_count":1,
        \\  "request_ready":false,
        \\  "blocked":true,
        \\  "blocked_reason":"front door must route this lane through an isolated process/workspace boundary before admission",
        \\  "observed_event":"raw_front_door_blocked",
        \\  "alignment":"blocked_consistent",
        \\  "requires_route_tensor":false,
        \\  "requires_process_isolation":true,
        \\  "custom_op_admission_lane":true,
        \\  "needs_tokenization":false,
        \\  "route_top_k":0,
        \\  "route_sorted":false,
        \\  "route_uses_gather":false,
        \\  "route_uses_scatter":false,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"route_to_isolated_stream"
        \\}
    ;

    var parsed_live = try json.parseFromSlice(json.Value, alloc, live_text, .{});
    defer parsed_live.deinit();
    var parsed_request = try json.parseFromSlice(json.Value, alloc, request_text, .{});
    defer parsed_request.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_live.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_request.value), alloc);

    const board = try buildBoard(alloc, residues.items, 2);
    try std.testing.expectEqual(@as(usize, 1), board.live_request_shell_residues);
    try std.testing.expectEqual(ClosureStage.live_request_shell_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("route_to_isolated_stream", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_live_backend_witness);
    try std.testing.expect(board.residues[0].has_live_request_shell_witness);
}

test "board promotes live request shell residue into isolated route execution closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const request_text =
        \\{
        \\  "witness_kind":"live_request_shell_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "observed_event":"raw_front_door_blocked",
        \\  "alignment":"blocked_consistent",
        \\  "request_ready":false,
        \\  "blocked":true,
        \\  "requires_process_isolation":true,
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"route_to_isolated_stream"
        \\}
    ;
    const route_exec_text =
        \\{
        \\  "witness_kind":"isolated_route_execution_witness",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "lane":"custom_op_admission_lane",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "route_action":"route_to_isolated_stream",
        \\  "discriminant_preserved":true,
        \\  "request_truth_consistent":true,
        \\  "route_runner_consistent":true,
        \\  "numerics_preserved":false,
        \\  "effects_preserved":true,
        \\  "split_brain":false,
        \\  "observed_relation":"blocked_route_owns_live_runtime",
        \\  "route_reified":true,
        \\  "isolated_route_execution_closure":true,
        \\  "next_action":"promote_isolated_route_launch_meta"
        \\}
    ;

    var parsed_request = try json.parseFromSlice(json.Value, alloc, request_text, .{});
    defer parsed_request.deinit();
    var parsed_route_exec = try json.parseFromSlice(json.Value, alloc, route_exec_text, .{});
    defer parsed_route_exec.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed_request.value), alloc);
    try joinRecord(&residues, try parseRecord(parsed_route_exec.value), alloc);

    const board = try buildBoard(alloc, residues.items, 2);
    try std.testing.expectEqual(@as(usize, 1), board.isolated_route_execution_residues);
    try std.testing.expectEqual(ClosureStage.isolated_route_execution_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("promote_isolated_route_launch_meta", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_live_request_shell_witness);
    try std.testing.expect(board.residues[0].has_isolated_route_execution_witness);
}

test "board admits a frontier route tensor witness as its own closure rung" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const witness_text =
        \\{
        \\  "witness_kind":"route_tensor_admission_witness",
        \\  "model_name":"deepseek-ai/DeepSeek-V3",
        \\  "lane":"deepseek_noaux_sorted_true",
        \\  "route_kind":"named_frontier_lane",
        \\  "blocked_without_route_tensor":true,
        \\  "admitted_with_route_tensor":true,
        \\  "lawful_route_tensor_closure":true,
        \\  "next_action":"attach_router_topk_permute_runtime_object"
        \\}
    ;

    var parsed = try json.parseFromSlice(json.Value, alloc, witness_text, .{});
    defer parsed.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed.value), alloc);

    const board = try buildBoard(alloc, residues.items, 1);
    try std.testing.expectEqual(@as(usize, 1), board.route_tensor_admission_residues);
    try std.testing.expectEqual(ClosureStage.route_tensor_admission_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("attach_router_topk_permute_runtime_object", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_route_tensor_admission_witness);
}

test "board promotes router runtime object witness above route tensor admission" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const witness_text =
        \\{
        \\  "witness_kind":"router_topk_permute_runtime_object_witness",
        \\  "model_name":"deepseek-ai/DeepSeek-V3",
        \\  "lane":"deepseek_noaux_sorted_true",
        \\  "route_kind":"named_frontier_lane",
        \\  "reusable_runtime_closure":true,
        \\  "runtime_reused_on_second_pass":true,
        \\  "next_action":"promote_router_runtime_into_live_request_shell"
        \\}
    ;

    var parsed = try json.parseFromSlice(json.Value, alloc, witness_text, .{});
    defer parsed.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed.value), alloc);

    const board = try buildBoard(alloc, residues.items, 1);
    try std.testing.expectEqual(@as(usize, 1), board.router_runtime_object_residues);
    try std.testing.expectEqual(ClosureStage.router_runtime_object_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("promote_router_runtime_into_live_request_shell", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_router_runtime_object_witness);
}

test "board promotes router runtime live shell witness above router runtime object" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const witness_text =
        \\{
        \\  "witness_kind":"router_runtime_live_shell_witness",
        \\  "model_name":"deepseek-ai/DeepSeek-V3",
        \\  "lane":"deepseek_noaux_sorted_true",
        \\  "route_kind":"named_frontier_lane",
        \\  "live_shell_incarnation_closure":true,
        \\  "second_request_runtime_reused":true,
        \\  "next_action":"materialize_route_tensor_ingress_witness"
        \\}
    ;

    var parsed = try json.parseFromSlice(json.Value, alloc, witness_text, .{});
    defer parsed.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed.value), alloc);

    const board = try buildBoard(alloc, residues.items, 1);
    try std.testing.expectEqual(@as(usize, 1), board.router_runtime_live_shell_residues);
    try std.testing.expectEqual(ClosureStage.router_runtime_live_shell_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("materialize_route_tensor_ingress_witness", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_router_runtime_live_shell_witness);
}

test "board promotes route tensor ingress witness above router runtime live shell" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const witness_text =
        \\{
        \\  "witness_kind":"route_tensor_ingress_witness",
        \\  "model_name":"deepseek-ai/DeepSeek-V3",
        \\  "lane":"deepseek_noaux_sorted_true",
        \\  "route_kind":"named_frontier_lane",
        \\  "lawful_route_tensor_ingress_closure":true,
        \\  "next_action":"promote_route_tensor_ingress_into_shared_front_door"
        \\}
    ;

    var parsed = try json.parseFromSlice(json.Value, alloc, witness_text, .{});
    defer parsed.deinit();

    var residues = std.ArrayList(JoinedResidue){};
    try joinRecord(&residues, try parseRecord(parsed.value), alloc);

    const board = try buildBoard(alloc, residues.items, 1);
    try std.testing.expectEqual(@as(usize, 1), board.route_tensor_ingress_residues);
    try std.testing.expectEqual(ClosureStage.route_tensor_ingress_closure, board.residues[0].highest_stage);
    try std.testing.expectEqualStrings("promote_route_tensor_ingress_into_shared_front_door", board.dominant_next_action);
    try std.testing.expect(board.residues[0].has_route_tensor_ingress_witness);
}
