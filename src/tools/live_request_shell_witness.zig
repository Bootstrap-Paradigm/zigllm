const std = @import("std");
const json = std.json;
const iree_root = @import("iree_root");
const manifest_mod = iree_root.manifest;
const backend_mod = iree_root.backend;
const pipeline_mod = iree_root.pipeline;
const endpoint_mod = iree_root.endpoint;

const LiveBackendExecutionWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    selected_backend: []const u8,
    vmfb_path: []const u8,
    irpa_path: []const u8,
    invocation_ok: bool,
    blocked_by_route_contract: bool,
    blocked_reason: ?[]const u8 = null,
    observed_event: []const u8,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const RequestShellObservation = struct {
    request_ready: bool,
    blocked: bool,
    blocked_reason: ?[]const u8 = null,
    observed_event: []const u8,
    alignment: []const u8,
    requires_route_tensor: bool,
    requires_process_isolation: bool,
    custom_op_admission_lane: bool,
    needs_tokenization: bool,
    route_top_k: u32,
    route_sorted: bool,
    route_uses_gather: bool,
    route_uses_scatter: bool,
    next_action: []const u8,
};

const LiveRequestShellWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "live_request_shell_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    endpoint_route: []const u8,
    pipeline_name: []const u8,
    selected_backend: []const u8,
    request_shell_family: []const u8 = "raw_front_door_preflight",
    live_request_shell_closure: bool = true,
    source_live_event: []const u8,
    source_live_blocked_reason: ?[]const u8 = null,
    token_count: usize,
    raw_text_present: bool = false,
    has_token_ids: bool = true,
    request_ready: bool,
    blocked: bool,
    blocked_reason: ?[]const u8 = null,
    observed_event: []const u8,
    alignment: []const u8,
    requires_route_tensor: bool,
    requires_process_isolation: bool,
    custom_op_admission_lane: bool,
    needs_tokenization: bool,
    route_top_k: u32,
    route_sorted: bool,
    route_uses_gather: bool,
    route_uses_scatter: bool,
    numerics_known: bool,
    effects_known: bool,
    truth_source: []const u8 = "raw_front_door_plus_live_backend_shell",
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\live-request-shell-witness - promote live backend-shell truth into the raw request/front-door surface
        \\
        \\Usage:
        \\  live-request-shell-witness --live-backend <live_backend_execution_witness.json> --manifest <manifest.json>
        \\      [--token-count N] [--witness-out <live_request_shell_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Take a route truth that already touched the live backend shell and force it to
        \\  survive one layer higher as a raw front-door preflight object.
        \\  The current honest target is bounded:
        \\    raw token ids enter the front door,
        \\    and the front door emits a machine-readable ready/block decision
        \\    consistent with the live backend shell.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, live_backend_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(live_backend_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "live_request_shell_witness.json" });
}

fn loadLiveBackendWitness(alloc: std.mem.Allocator, path: []const u8) !LiveBackendExecutionWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(LiveBackendExecutionWitness, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn buildPipeline(witness: LiveBackendExecutionWitness, manifest: manifest_mod.Manifest) pipeline_mod.PipelineDef {
    return .{
        .name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .stages_buf = .{
            .{
                .name = "llm",
                .kind = .vmfb,
                .vmfb_path = witness.vmfb_path,
                .irpa_path = witness.irpa_path,
                .loop_max = 2048,
                .loop_until_eos = true,
                .route = backend_mod.RouteWitness.fromManifestRoute(manifest.route),
            },
            .{ .name = "", .kind = .passthrough },
            .{ .name = "", .kind = .passthrough },
            .{ .name = "", .kind = .passthrough },
        },
        .stage_count = 1,
        .output_format = .logits,
    };
}

fn deriveObservation(
    prep: endpoint_mod.FrontDoorPreparation,
    live: LiveBackendExecutionWitness,
) RequestShellObservation {
    return switch (prep) {
        .ready => .{
            .request_ready = true,
            .blocked = false,
            .observed_event = "raw_front_door_ready",
            .alignment = if (live.blocked_by_route_contract)
                "front_door_wider_than_live_shell"
            else
                "ready_consistent",
            .requires_route_tensor = false,
            .requires_process_isolation = false,
            .custom_op_admission_lane = false,
            .needs_tokenization = false,
            .route_top_k = 0,
            .route_sorted = false,
            .route_uses_gather = false,
            .route_uses_scatter = false,
            .next_action = if (live.blocked_by_route_contract)
                "investigate_route_contract_split_brain"
            else if (!live.numerics_known)
                "prove_request_shell_numerics_contract"
            else
                "promote_request_shell_execution_path",
        },
        .blocked => |blocked| .{
            .request_ready = false,
            .blocked = true,
            .blocked_reason = blocked.reason,
            .observed_event = "raw_front_door_blocked",
            .alignment = if (live.blocked_by_route_contract)
                "blocked_consistent"
            else
                "front_door_stricter_than_live_shell",
            .requires_route_tensor = blocked.requires_route_tensor,
            .requires_process_isolation = blocked.requires_process_isolation,
            .custom_op_admission_lane = blocked.custom_op_admission_lane,
            .needs_tokenization = blocked.needs_tokenization,
            .route_top_k = blocked.route_top_k,
            .route_sorted = blocked.route_sorted,
            .route_uses_gather = blocked.route_uses_gather,
            .route_uses_scatter = blocked.route_uses_scatter,
            .next_action = if (live.blocked_by_route_contract)
                blocked.next_action
            else
                "investigate_route_contract_split_brain",
        },
    };
}

fn buildWitness(
    alloc: std.mem.Allocator,
    live: LiveBackendExecutionWitness,
    manifest: manifest_mod.Manifest,
    token_count: usize,
) !LiveRequestShellWitness {
    if (!std.mem.eql(u8, live.witness_kind, "live_backend_execution_witness")) {
        return error.ExpectedLiveBackendExecutionWitness;
    }
    if (!live.blocked_by_route_contract) return error.LiveWitnessAlreadyAdmitted;
    if (!std.mem.eql(u8, live.next_action, "attach_live_request_shell_witness")) {
        return error.LiveWitnessNotReadyForRequestShellPromotion;
    }
    if (!std.mem.eql(u8, manifest.route.lane, live.lane)) return error.RouteLaneMismatch;
    if (token_count == 0) return error.TokenCountMustBePositive;

    const def = buildPipeline(live, manifest);
    const tokens = try alloc.alloc(i64, token_count);
    for (tokens, 0..) |*token, idx| token.* = @intCast(idx + 1);

    const prep = try endpoint_mod.prepareRawFrontDoorForPipeline(def, endpoint_mod.CHAT_ENDPOINT, .{
        .token_ids = tokens,
    });
    const observation = deriveObservation(prep, live);

    return .{
        .model_name = live.model_name,
        .lane = live.lane,
        .route_kind = live.route_kind,
        .endpoint_route = endpoint_mod.CHAT_ENDPOINT.route,
        .pipeline_name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .selected_backend = live.selected_backend,
        .source_live_event = live.observed_event,
        .source_live_blocked_reason = live.blocked_reason,
        .token_count = token_count,
        .request_ready = observation.request_ready,
        .blocked = observation.blocked,
        .blocked_reason = observation.blocked_reason,
        .observed_event = observation.observed_event,
        .alignment = observation.alignment,
        .requires_route_tensor = observation.requires_route_tensor,
        .requires_process_isolation = observation.requires_process_isolation,
        .custom_op_admission_lane = observation.custom_op_admission_lane,
        .needs_tokenization = observation.needs_tokenization,
        .route_top_k = observation.route_top_k,
        .route_sorted = observation.route_sorted,
        .route_uses_gather = observation.route_uses_gather,
        .route_uses_scatter = observation.route_uses_scatter,
        .numerics_known = live.numerics_known,
        .effects_known = live.effects_known,
        .next_action = observation.next_action,
    };
}

fn writeWitness(path: []const u8, witness: LiveRequestShellWitness) !void {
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
    var live_backend_path: ?[]const u8 = null;
    var manifest_path: ?[]const u8 = null;
    var token_count: usize = 1;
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
            live_backend_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--manifest")) {
            i += 1;
            if (i >= args.len) return error.MissingManifestPath;
            manifest_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--token-count")) {
            i += 1;
            if (i >= args.len) return error.MissingTokenCount;
            token_count = try std.fmt.parseInt(usize, args[i], 10);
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

    const resolved_live_backend_path = live_backend_path orelse return error.MissingLiveBackendWitnessPath;
    const resolved_manifest_path = manifest_path orelse return error.MissingManifestPath;

    const live = try loadLiveBackendWitness(alloc, resolved_live_backend_path);
    const parsed_manifest = try manifest_mod.loadManifest(alloc, resolved_manifest_path);
    const manifest = parsed_manifest.value;
    const witness = try buildWitness(alloc, live, manifest, token_count);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_live_backend_path);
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
        "live request shell witness emitted\n  live_backend={s}\n  manifest={s}\n  witness={s}\n  event={s}\n  next_action={s}\n",
        .{
            resolved_live_backend_path,
            resolved_manifest_path,
            witness_path,
            witness.observed_event,
            witness.next_action,
        },
    );
}

test "buildWitness promotes custom-op live refusal into raw front-door blocked witness" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const live = LiveBackendExecutionWitness{
        .witness_kind = "live_backend_execution_witness",
        .model_name = "qwen2.5-0.5b",
        .lane = "custom_op_admission_lane",
        .route_kind = "bounded_frontier",
        .selected_backend = "metal",
        .vmfb_path = "model.vmfb",
        .irpa_path = "weights.irpa",
        .invocation_ok = false,
        .blocked_by_route_contract = true,
        .blocked_reason = "route requires isolated process/workspace boundary before ordinary dense forward",
        .observed_event = "route_blocked_live",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "attach_live_request_shell_witness",
    };

    const parsed = try json.parseFromSlice(manifest_mod.Manifest, alloc,
        \\{
        \\  "model": {
        \\    "name": "qwen2.5-0.5b",
        \\    "num_layers": 24,
        \\    "vocab_size": 151936,
        \\    "num_kv_heads": 2,
        \\    "head_dim": 64
        \\  },
        \\  "route": {
        \\    "lane": "custom_op_admission_lane",
        \\    "kind": "custom_op_bounded_lane",
        \\    "intake_kind": "custom_op_bounded_lane",
        \\    "maturity": "Object solved, system pending",
        \\    "ordinary_compile_allowed": false,
        \\    "reason": "custom op requires isolated process/workspace boundary before ordinary compile",
        \\    "next_action": "route_to_isolated_stream",
        \\    "requires_process_isolation": true,
        \\    "custom_op_admission_lane": true
        \\  }
        \\}
    , .{ .ignore_unknown_fields = true });

    const witness = try buildWitness(alloc, live, parsed.value, 3);
    try std.testing.expect(witness.live_request_shell_closure);
    try std.testing.expect(witness.blocked);
    try std.testing.expect(!witness.request_ready);
    try std.testing.expectEqualStrings("raw_front_door_blocked", witness.observed_event);
    try std.testing.expectEqualStrings("blocked_consistent", witness.alignment);
    try std.testing.expectEqualStrings("route_to_isolated_stream", witness.next_action);
    try std.testing.expect(witness.requires_process_isolation);
    try std.testing.expect(witness.custom_op_admission_lane);
}

test "buildWitness rejects live witness that is not ready for request shell promotion" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const live = LiveBackendExecutionWitness{
        .witness_kind = "live_backend_execution_witness",
        .model_name = "qwen2.5-0.5b",
        .lane = "dense_mainline",
        .route_kind = "dense_mainline",
        .selected_backend = "metal",
        .vmfb_path = "model.vmfb",
        .irpa_path = "weights.irpa",
        .invocation_ok = true,
        .blocked_by_route_contract = false,
        .observed_event = "forward_invocation_ok",
        .numerics_known = false,
        .effects_known = true,
        .next_action = "prove_backend_numerics_contract",
    };

    const parsed = try json.parseFromSlice(manifest_mod.Manifest, alloc,
        \\{
        \\  "model": {
        \\    "name": "qwen2.5-0.5b",
        \\    "num_layers": 24,
        \\    "vocab_size": 151936,
        \\    "num_kv_heads": 2,
        \\    "head_dim": 64
        \\  },
        \\  "route": {
        \\    "lane": "dense_mainline",
        \\    "kind": "dense_mainline",
        \\    "ordinary_compile_allowed": true
        \\  }
        \\}
    , .{ .ignore_unknown_fields = true });

    try std.testing.expectError(error.LiveWitnessAlreadyAdmitted, buildWitness(alloc, live, parsed.value, 1));
}
