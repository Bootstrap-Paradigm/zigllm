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
    dominant_reason: []const u8,
    residues: []const Residue,
};

const OwnershipWitness = struct {
    witness_kind: []const u8,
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

const EvidenceDigest = struct {
    version: []const u8 = "1.0",
    kind: []const u8 = "evidence_digest",
    object_family: []const u8 = "EvidenceDigest",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    highest_stage: []const u8,
    closure_pressure: u32,
    dominant_next_action: []const u8,
    owner_domain: []const u8,
    owner_object_family: []const u8,
    owner_closure_level: []const u8,
    deterministic_truth_complete: bool,
    sidecar_safe: bool,
    summary: []const u8,
    risk_summary: []const u8,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\evidence-digest - compress board + ownership into one deterministic sidecar-safe truth object
        \\
        \\Usage:
        \\  evidence-digest --board <evidence_board.json> --ownership <obligation_ownership_witness.json>
        \\      [--digest-out <evidence_digest.json>] [--json]
        \\
        \\Purpose:
        \\  Produce one bounded EvidenceDigest before any embedded LLM wording layer
        \\  is allowed to explain or summarize system state.
        \\
    , .{}) catch {};
}

fn defaultDigestPath(alloc: std.mem.Allocator, board_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(board_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "evidence_digest.json" });
}

fn loadBoard(alloc: std.mem.Allocator, path: []const u8) !Board {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(Board, alloc, text, .{ .ignore_unknown_fields = true });
    return parsed.value;
}

fn loadOwnership(alloc: std.mem.Allocator, path: []const u8) !OwnershipWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(OwnershipWitness, alloc, text, .{ .ignore_unknown_fields = true });
    return parsed.value;
}

fn findDominantResidue(board: Board) !Residue {
    var best: ?Residue = null;
    for (board.residues) |residue| {
        if (!std.mem.eql(u8, residue.next_action, board.dominant_next_action)) continue;
        if (best == null or residue.pressure_score > best.?.pressure_score) best = residue;
    }
    return best orelse error.DominantResidueNotFound;
}

fn buildDigest(alloc: std.mem.Allocator, board: Board, ownership: OwnershipWitness) !EvidenceDigest {
    if (!std.mem.eql(u8, board.kind, "evidence_pressure_board")) {
        return error.ExpectedEvidencePressureBoard;
    }
    if (!std.mem.eql(u8, ownership.witness_kind, "obligation_ownership_witness")) {
        return error.ExpectedObligationOwnershipWitness;
    }
    if (!std.mem.eql(u8, board.dominant_next_action, ownership.dominant_next_action)) {
        return error.BoardOwnershipActionMismatch;
    }

    const residue = try findDominantResidue(board);
    const summary = try std.fmt.allocPrint(
        alloc,
        "Deterministic evidence converged on one dominant seam: model '{s}' on lane '{s}' is currently bounded by stage '{s}', and the owned next move is '{s}' via object family '{s}'.",
        .{
            residue.model_name,
            residue.lane,
            residue.highest_stage,
            ownership.dominant_next_action,
            ownership.owner_object_family,
        },
    );
    const risk_summary = try std.fmt.allocPrint(
        alloc,
        "Closure pressure={d}. {s}",
        .{ residue.pressure_score, board.dominant_reason },
    );

    return .{
        .model_name = residue.model_name,
        .lane = residue.lane,
        .route_kind = residue.route_kind,
        .highest_stage = residue.highest_stage,
        .closure_pressure = residue.pressure_score,
        .dominant_next_action = ownership.dominant_next_action,
        .owner_domain = ownership.owner_domain,
        .owner_object_family = ownership.owner_object_family,
        .owner_closure_level = ownership.owner_closure_level,
        .deterministic_truth_complete = ownership.obligation_ownership_closure,
        .sidecar_safe = ownership.obligation_ownership_closure and !ownership.orphaned_action,
        .summary = summary,
        .risk_summary = risk_summary,
        .next_action = ownership.next_action,
    };
}

fn writeDigest(path: []const u8, digest: EvidenceDigest) !void {
    const file = try std.fs.cwd().createFile(path, .{ .truncate = true });
    defer file.close();
    const writer = file.deprecatedWriter();
    try writer.print("{f}\n", .{json.fmt(digest, .{ .whitespace = .indent_2 })});
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var board_path: ?[]const u8 = null;
    var ownership_path: ?[]const u8 = null;
    var digest_out: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--ownership")) {
            i += 1;
            if (i >= args.len) return error.MissingOwnershipPath;
            ownership_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--digest-out")) {
            i += 1;
            if (i >= args.len) return error.MissingDigestPath;
            digest_out = args[i];
            continue;
        }
        return error.UnexpectedArgument;
    }

    const resolved_board_path = board_path orelse return error.MissingBoardPath;
    const resolved_ownership_path = ownership_path orelse return error.MissingOwnershipPath;
    const board = try loadBoard(alloc, resolved_board_path);
    const ownership = try loadOwnership(alloc, resolved_ownership_path);
    const digest = try buildDigest(alloc, board, ownership);
    const digest_path = digest_out orelse try defaultDigestPath(alloc, resolved_board_path);
    try writeDigest(digest_path, digest);

    const stdout = std.fs.File.stdout().deprecatedWriter();
    if (emit_json) {
        try stdout.writeAll("{\"digest_path\":");
        try stdout.print("{f}", .{json.fmt(digest_path, .{})});
        try stdout.writeAll(",\"digest\":");
        try stdout.print("{f}", .{json.fmt(digest, .{ .whitespace = .indent_2 })});
        try stdout.writeAll("}\n");
        return;
    }

    try stdout.print(
        "evidence digest emitted\n  board={s}\n  ownership={s}\n  digest={s}\n  lane={s}\n  action={s}\n",
        .{
            resolved_board_path,
            resolved_ownership_path,
            digest_path,
            digest.lane,
            digest.dominant_next_action,
        },
    );
}

test "digest compresses board and ownership into sidecar-safe truth" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const board = Board{
        .kind = "evidence_pressure_board",
        .dominant_next_action = "promote_route_tensor_ingress_into_shared_front_door",
        .dominant_reason = "Highest unresolved joined residue is route tensor ingress; compress shared admission before widening language.",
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
    const ownership = OwnershipWitness{
        .witness_kind = "obligation_ownership_witness",
        .model_name = "deepseek-ai/DeepSeek-V3",
        .lane = "deepseek_noaux_sorted_true",
        .route_kind = "named_frontier_lane",
        .dominant_next_action = "promote_route_tensor_ingress_into_shared_front_door",
        .owner_domain = "shared_admission_spine",
        .owner_object_family = "AdmissionPlan",
        .owner_closure_level = "shared_live_object",
        .unique_owner = true,
        .orphaned_action = false,
        .obligation_ownership_closure = true,
        .observed_relation = "dominant_obligation_owned",
        .next_action = "materialize_shared_admission_plan",
    };

    const digest = try buildDigest(alloc, board, ownership);
    try std.testing.expect(digest.deterministic_truth_complete);
    try std.testing.expect(digest.sidecar_safe);
    try std.testing.expectEqualStrings("AdmissionPlan", digest.owner_object_family);
    try std.testing.expectEqualStrings("materialize_shared_admission_plan", digest.next_action);
}
