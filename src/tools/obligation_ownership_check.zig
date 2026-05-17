const std = @import("std");
const json = std.json;

const Residue = struct {
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    highest_stage: []const u8,
    next_action: []const u8,
    pressure_score: u32,
};

const Board = struct {
    kind: []const u8,
    dominant_next_action: []const u8,
    residues: []const Residue,
};

const OwnershipSpec = struct {
    owner_domain: []const u8,
    owner_object_family: []const u8,
    owner_closure_level: []const u8,
    owner_followup: []const u8,
};

const ObligationOwnershipWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "obligation_ownership_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    dominant_next_action: []const u8,
    owner_domain: []const u8,
    owner_object_family: []const u8,
    owner_closure_level: []const u8,
    unique_owner: bool,
    orphaned_action: bool,
    obligation_ownership_closure: bool,
    observed_relation: []const u8,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\obligation-ownership-check - assign a lawful owner to the dominant next action
        \\
        \\Usage:
        \\  obligation-ownership-check --board <evidence_board.json> [--witness-out <obligation_ownership_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Ensure that the system's dominant next action is owned by exactly one
        \\  object family or frontier lane, rather than floating as unowned language.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, board_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(board_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "obligation_ownership_witness.json" });
}

fn loadBoard(alloc: std.mem.Allocator, path: []const u8) !Board {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(Board, alloc, text, .{ .ignore_unknown_fields = true });
    return parsed.value;
}

fn lookupOwnership(action: []const u8) ?OwnershipSpec {
    if (std.mem.eql(u8, action, "bind_isolated_runner_stub")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "StubBindingWitness",
            .owner_closure_level = "live",
            .owner_followup = "collect_isolated_stub_runtime_witness",
        };
    }
    if (std.mem.eql(u8, action, "collect_isolated_stub_runtime_witness")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "RuntimeWitness",
            .owner_closure_level = "live",
            .owner_followup = "collect_isolated_stub_performance_witness",
        };
    }
    if (std.mem.eql(u8, action, "collect_isolated_stub_performance_witness")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "PerformanceWitness",
            .owner_closure_level = "live",
            .owner_followup = "collect_backend_performance_witness",
        };
    }
    if (std.mem.eql(u8, action, "collect_backend_performance_witness")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "BackendPerformanceWitness",
            .owner_closure_level = "live",
            .owner_followup = "collect_live_backend_execution_witness",
        };
    }
    if (std.mem.eql(u8, action, "collect_live_backend_execution_witness")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "LiveBackendExecutionWitness",
            .owner_closure_level = "live",
            .owner_followup = "attach_live_request_shell_witness",
        };
    }
    if (std.mem.eql(u8, action, "attach_live_request_shell_witness")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "LiveRequestShellWitness",
            .owner_closure_level = "live",
            .owner_followup = "route_to_isolated_stream",
        };
    }
    if (std.mem.eql(u8, action, "route_to_isolated_stream")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "IsolatedRouteExecutionWitness",
            .owner_closure_level = "live",
            .owner_followup = "promote_isolated_route_launch_meta",
        };
    }
    if (std.mem.eql(u8, action, "promote_isolated_route_launch_meta")) {
        return .{
            .owner_domain = "spine",
            .owner_object_family = "IsolatedRouteLaunchMeta",
            .owner_closure_level = "object_pending",
            .owner_followup = "materialize_isolated_route_launch_meta",
        };
    }
    if (std.mem.eql(u8, action, "promote_deepseek_sorted_true_intake_lane")) {
        return .{
            .owner_domain = "mandatory_frontier_moe",
            .owner_object_family = "RouteTensorAdmissionWitness",
            .owner_closure_level = "live",
            .owner_followup = "attach_router_topk_permute_runtime_object",
        };
    }
    if (std.mem.eql(u8, action, "derive_token_ids_or_supply_pretokenized_input")) {
        return .{
            .owner_domain = "front_door_dense",
            .owner_object_family = "TokenIdIngressWitness",
            .owner_closure_level = "object_pending",
            .owner_followup = "materialize_token_id_ingress_witness",
        };
    }
    if (std.mem.eql(u8, action, "attach_router_topk_permute_runtime_object")) {
        return .{
            .owner_domain = "mandatory_frontier_moe",
            .owner_object_family = "RouterTopKPermuteRuntimeObject",
            .owner_closure_level = "object_pending",
            .owner_followup = "materialize_router_topk_permute_runtime_object",
        };
    }
    if (std.mem.eql(u8, action, "promote_router_runtime_into_live_request_shell")) {
        return .{
            .owner_domain = "mandatory_frontier_moe",
            .owner_object_family = "RouterRuntimeLiveShellWitness",
            .owner_closure_level = "object_pending",
            .owner_followup = "materialize_router_runtime_live_shell_witness",
        };
    }
    if (std.mem.eql(u8, action, "materialize_route_tensor_ingress_witness")) {
        return .{
            .owner_domain = "mandatory_frontier_moe",
            .owner_object_family = "RouteTensorIngressWitness",
            .owner_closure_level = "object_pending",
            .owner_followup = "promote_route_tensor_ingress_into_shared_front_door",
        };
    }
    if (std.mem.eql(u8, action, "promote_route_tensor_ingress_into_shared_front_door")) {
        return .{
            .owner_domain = "shared_admission_spine",
            .owner_object_family = "AdmissionPlan",
            .owner_closure_level = "shared_live_object",
            .owner_followup = "materialize_shared_admission_plan",
        };
    }
    if (std.mem.eql(u8, action, "route_custom_op_through_admission_seam")) {
        return .{
            .owner_domain = "custom_op_frontier",
            .owner_object_family = "CustomOpAdmissionSeam",
            .owner_closure_level = "object_pending",
            .owner_followup = "materialize_custom_op_admission_seam",
        };
    }
    if (std.mem.eql(u8, action, "promote_dense_intake_to_live_shell")) {
        return .{
            .owner_domain = "dense_spine",
            .owner_object_family = "DenseIntakeLiveShellWitness",
            .owner_closure_level = "object_pending",
            .owner_followup = "materialize_dense_intake_live_shell_witness",
        };
    }
    return null;
}

fn findDominantResidue(board: Board) !Residue {
    var best: ?Residue = null;
    for (board.residues) |residue| {
        if (!std.mem.eql(u8, residue.next_action, board.dominant_next_action)) continue;
        if (best == null or residue.pressure_score > best.?.pressure_score) best = residue;
    }
    return best orelse error.DominantResidueNotFound;
}

fn buildWitness(board: Board) !ObligationOwnershipWitness {
    if (!std.mem.eql(u8, board.kind, "evidence_pressure_board")) {
        return error.ExpectedEvidencePressureBoard;
    }

    const residue = try findDominantResidue(board);
    const ownership = lookupOwnership(board.dominant_next_action);
    const orphaned = ownership == null;

    return .{
        .model_name = residue.model_name,
        .lane = residue.lane,
        .route_kind = residue.route_kind,
        .dominant_next_action = board.dominant_next_action,
        .owner_domain = if (ownership) |o| o.owner_domain else "unowned",
        .owner_object_family = if (ownership) |o| o.owner_object_family else "UnownedObligation",
        .owner_closure_level = if (ownership) |o| o.owner_closure_level else "unowned",
        .unique_owner = !orphaned,
        .orphaned_action = orphaned,
        .obligation_ownership_closure = !orphaned,
        .observed_relation = if (orphaned) "orphaned_dominant_obligation" else "dominant_obligation_owned",
        .next_action = if (ownership) |o| o.owner_followup else "register_obligation_owner",
    };
}

fn writeWitness(path: []const u8, witness: ObligationOwnershipWitness) !void {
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
    var board_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--board")) {
            i += 1;
            if (i >= args.len) return error.MissingBoardPath;
            board_path = args[i];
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

    const resolved_board_path = board_path orelse return error.MissingBoardPath;
    const board = try loadBoard(alloc, resolved_board_path);
    const witness = try buildWitness(board);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_board_path);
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
        "obligation ownership witness emitted\n  board={s}\n  witness={s}\n  action={s}\n  owner={s}\n  next_action={s}\n",
        .{
            resolved_board_path,
            witness_path,
            witness.dominant_next_action,
            witness.owner_object_family,
            witness.next_action,
        },
    );
}

test "owned dominant obligation maps to a lawful object family" {
    const board = Board{
        .kind = "evidence_pressure_board",
        .dominant_next_action = "promote_isolated_route_launch_meta",
        .residues = &.{
            .{
                .model_name = "Qwen/Qwen2.5-0.5B",
                .lane = "custom_op_admission_lane",
                .route_kind = "custom_op_bounded_lane",
                .highest_stage = "isolated_route_execution_closure",
                .next_action = "promote_isolated_route_launch_meta",
                .pressure_score = 95,
            },
        },
    };

    const witness = try buildWitness(board);
    try std.testing.expect(witness.obligation_ownership_closure);
    try std.testing.expect(!witness.orphaned_action);
    try std.testing.expectEqualStrings("IsolatedRouteLaunchMeta", witness.owner_object_family);
    try std.testing.expectEqualStrings("materialize_isolated_route_launch_meta", witness.next_action);
}

test "unknown dominant obligation is reported as orphaned" {
    const board = Board{
        .kind = "evidence_pressure_board",
        .dominant_next_action = "invent_new_cosmic_move",
        .residues = &.{
            .{
                .model_name = "Qwen/Qwen2.5-0.5B",
                .lane = "custom_op_admission_lane",
                .route_kind = "custom_op_bounded_lane",
                .highest_stage = "isolated_route_execution_closure",
                .next_action = "invent_new_cosmic_move",
                .pressure_score = 95,
            },
        },
    };

    const witness = try buildWitness(board);
    try std.testing.expect(!witness.obligation_ownership_closure);
    try std.testing.expect(witness.orphaned_action);
    try std.testing.expectEqualStrings("UnownedObligation", witness.owner_object_family);
    try std.testing.expectEqualStrings("register_obligation_owner", witness.next_action);
}

test "route tensor ingress promotion is owned by shared admission spine" {
    const board = Board{
        .kind = "evidence_pressure_board",
        .dominant_next_action = "promote_route_tensor_ingress_into_shared_front_door",
        .residues = &.{
            .{
                .model_name = "deepseek-ai/DeepSeek-V3",
                .lane = "deepseek_noaux_sorted_true",
                .route_kind = "named_frontier_lane",
                .highest_stage = "route_tensor_ingress_closure",
                .next_action = "promote_route_tensor_ingress_into_shared_front_door",
                .pressure_score = 96,
            },
        },
    };

    const witness = try buildWitness(board);
    try std.testing.expect(witness.obligation_ownership_closure);
    try std.testing.expectEqualStrings("AdmissionPlan", witness.owner_object_family);
    try std.testing.expectEqualStrings("materialize_shared_admission_plan", witness.next_action);
}
