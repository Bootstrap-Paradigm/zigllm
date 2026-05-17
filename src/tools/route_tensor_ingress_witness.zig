const std = @import("std");
const json = std.json;
const iree_root = @import("iree_root");
const manifest_mod = iree_root.manifest;
const backend_mod = iree_root.backend;
const admission_mod = iree_root.admission;
const pipeline_mod = iree_root.pipeline;
const endpoint_mod = iree_root.endpoint;

const RouterRuntimeLiveShellWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    endpoint_route: []const u8,
    pipeline_name: []const u8,
    token_count: usize,
    num_experts: u32,
    route_top_k: u32,
    route_sorted: bool,
    raw_front_door_ready: bool,
    route_tensor_shape_ok: bool,
    first_request_path_closure: bool,
    second_request_runtime_reused: bool,
    live_shell_incarnation_closure: bool,
    observed_relation: []const u8,
    next_action: []const u8,
};

const RouteTensorIngressWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "route_tensor_ingress_witness",
    object_family: []const u8 = "RouteTensorIngressWitness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    endpoint_route: []const u8,
    pipeline_name: []const u8,
    token_count: usize,
    num_experts: u32,
    route_top_k: u32,
    route_sorted: bool,
    blocked_without_route_tensor: bool,
    shared_admission_result: []const u8,
    raw_front_door_ready: bool,
    route_tensor_shape_ok: bool,
    live_shell_entered: bool,
    requires_debug_frontier_field: bool,
    lawful_route_tensor_ingress_closure: bool,
    observed_relation: []const u8,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\route-tensor-ingress-witness - prove route tensor ingress is a shared admission object, not an isolated MoE island
        \\
        \\Usage:
        \\  route-tensor-ingress-witness --live-shell <router_runtime_live_shell_witness.json> --manifest <manifest.json>
        \\      [--witness-out <route_tensor_ingress_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Reify the MoE merge seam:
        \\  lawful route tensor ingress must enter the same AdmissionPlan surface,
        \\  and that shared admission must reach the already-live router request shell
        \\  without debug-only frontier fields.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, live_shell_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(live_shell_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "route_tensor_ingress_witness.json" });
}

fn loadLiveShellWitness(alloc: std.mem.Allocator, path: []const u8) !RouterRuntimeLiveShellWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(RouterRuntimeLiveShellWitness, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn buildPipeline(manifest: manifest_mod.Manifest) pipeline_mod.PipelineDef {
    return .{
        .name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .stages_buf = .{
            .{
                .name = "router",
                .kind = .vmfb,
                .vmfb_path = "router.vmfb",
                .irpa_path = "weights.irpa",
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

fn synthesizeTokens(alloc: std.mem.Allocator, token_count: usize) ![]i64 {
    const tokens = try alloc.alloc(i64, token_count);
    for (tokens, 0..) |*token, idx| token.* = @intCast(idx + 1);
    return tokens;
}

fn synthesizeRouteTensor(
    alloc: std.mem.Allocator,
    token_count: usize,
    num_experts: u32,
) !endpoint_mod.RouteTensor {
    const len = token_count * num_experts;
    const logits = try alloc.alloc(f32, len);
    for (0..token_count) |token_idx| {
        for (0..num_experts) |expert_idx| {
            const flat_idx = token_idx * num_experts + expert_idx;
            logits[flat_idx] = @as(f32, @floatFromInt((expert_idx % num_experts) + 1)) +
                @as(f32, @floatFromInt(token_idx)) * 0.01;
        }
    }
    return .{
        .logits = logits,
        .num_experts = num_experts,
    };
}

fn buildWitness(
    alloc: std.mem.Allocator,
    live_shell: RouterRuntimeLiveShellWitness,
    manifest: manifest_mod.Manifest,
) !RouteTensorIngressWitness {
    if (!std.mem.eql(u8, live_shell.witness_kind, "router_runtime_live_shell_witness")) {
        return error.ExpectedRouterRuntimeLiveShellWitness;
    }
    if (!live_shell.live_shell_incarnation_closure) return error.LiveShellClosureMissing;
    if (!std.mem.eql(u8, live_shell.next_action, "materialize_route_tensor_ingress_witness")) {
        return error.LiveShellNotReadyForIngressWitness;
    }
    if (!std.mem.eql(u8, live_shell.lane, manifest.route.lane)) return error.RouteLaneMismatch;

    const route = backend_mod.RouteWitness.fromManifestRoute(manifest.route);
    const def = buildPipeline(manifest);
    var executor = pipeline_mod.PipelineExecutor.init(alloc, def);
    defer executor.deinit();
    try executor.loadBackends();

    const tokens = try synthesizeTokens(alloc, live_shell.token_count);
    defer alloc.free(tokens);
    const route_tensor = try synthesizeRouteTensor(alloc, live_shell.token_count, live_shell.num_experts);
    defer alloc.free(route_tensor.logits);

    const blocked_plan = try admission_mod.planFrontDoor(route, .{
        .has_token_ids = true,
        .token_count = tokens.len,
    });
    const blocked_without_route_tensor = switch (blocked_plan) {
        .blocked => |blocked| blocked.missing_requirement == .route_tensor,
        else => false,
    };

    const admitted_plan = try admission_mod.planFrontDoor(route, .{
        .has_token_ids = true,
        .token_count = tokens.len,
        .route_tensor = route_tensor,
    });
    const shared_admission_result = switch (admitted_plan) {
        .moe_route_tensor => "moe_route_tensor",
        .ordinary_dense => "ordinary_dense",
        .custom_op_isolated => "custom_op_isolated",
        .blocked => "blocked",
    };

    const prepared = try endpoint_mod.prepareRawFrontDoorForPipeline(def, endpoint_mod.CHAT_ENDPOINT, .{
        .token_ids = tokens,
        .route_tensor = route_tensor,
    });
    const initial = switch (prepared) {
        .ready => |stage_output| stage_output,
        .blocked => return error.ExpectedReadyFrontDoorPreparation,
    };
    const output = try executor.run(initial);
    const live_route_witness = output.route_witness orelse return error.ExpectedRouteWitness;

    const lawful =
        blocked_without_route_tensor and
        std.mem.eql(u8, shared_admission_result, "moe_route_tensor") and
        route_tensor.logits.len == live_shell.token_count * @as(usize, live_shell.num_experts) and
        live_route_witness.path_closure;

    return .{
        .model_name = live_shell.model_name,
        .lane = live_shell.lane,
        .route_kind = live_shell.route_kind,
        .endpoint_route = live_shell.endpoint_route,
        .pipeline_name = live_shell.pipeline_name,
        .token_count = live_shell.token_count,
        .num_experts = live_shell.num_experts,
        .route_top_k = live_shell.route_top_k,
        .route_sorted = live_shell.route_sorted,
        .blocked_without_route_tensor = blocked_without_route_tensor,
        .shared_admission_result = shared_admission_result,
        .raw_front_door_ready = true,
        .route_tensor_shape_ok = route_tensor.logits.len == live_shell.token_count * @as(usize, live_shell.num_experts),
        .live_shell_entered = live_route_witness.path_closure,
        .requires_debug_frontier_field = false,
        .lawful_route_tensor_ingress_closure = lawful,
        .observed_relation = if (lawful)
            "lawful_route_tensor_ingress_enters_shared_admission_and_live_shell"
        else
            "route_tensor_ingress_split_brain",
        .next_action = if (lawful)
            "promote_route_tensor_ingress_into_shared_front_door"
        else
            "repair_route_tensor_ingress_split_brain",
    };
}

fn writeWitness(path: []const u8, witness: RouteTensorIngressWitness) !void {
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
    var live_shell_path: ?[]const u8 = null;
    var manifest_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--live-shell")) {
            i += 1;
            if (i >= args.len) return error.MissingLiveShellPath;
            live_shell_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--manifest")) {
            i += 1;
            if (i >= args.len) return error.MissingManifestPath;
            manifest_path = args[i];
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

    const resolved_live_shell_path = live_shell_path orelse return error.MissingLiveShellPath;
    const resolved_manifest_path = manifest_path orelse return error.MissingManifestPath;

    const live_shell = try loadLiveShellWitness(alloc, resolved_live_shell_path);
    const parsed_manifest = try manifest_mod.loadManifest(alloc, resolved_manifest_path);
    const manifest = parsed_manifest.value;
    const witness = try buildWitness(alloc, live_shell, manifest);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_live_shell_path);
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
        "route tensor ingress witness emitted\n  live_shell={s}\n  manifest={s}\n  witness={s}\n  lane={s}\n  relation={s}\n  next_action={s}\n",
        .{
            resolved_live_shell_path,
            resolved_manifest_path,
            witness_path,
            witness.lane,
            witness.observed_relation,
            witness.next_action,
        },
    );
}

test "lawful route tensor ingress enters shared admission and live shell" {
    const alloc = std.testing.allocator;
    const live_shell = RouterRuntimeLiveShellWitness{
        .witness_kind = "router_runtime_live_shell_witness",
        .model_name = "deepseek-ai/DeepSeek-V3",
        .lane = "deepseek_noaux_sorted_true",
        .route_kind = "named_frontier_lane",
        .endpoint_route = endpoint_mod.CHAT_ENDPOINT.route,
        .pipeline_name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .token_count = 2,
        .num_experts = 6,
        .route_top_k = 4,
        .route_sorted = true,
        .raw_front_door_ready = true,
        .route_tensor_shape_ok = true,
        .first_request_path_closure = true,
        .second_request_runtime_reused = true,
        .live_shell_incarnation_closure = true,
        .observed_relation = "reusable_router_runtime_survives_live_request_shell",
        .next_action = "materialize_route_tensor_ingress_witness",
    };
    const manifest = manifest_mod.Manifest{
        .model = .{ .name = "deepseek-ai/DeepSeek-V3" },
        .route = .{
            .lane = "deepseek_noaux_sorted_true",
            .kind = "named_frontier_lane",
            .intake_kind = "named_frontier_lane",
            .maturity = "Object solved, system pending",
            .ordinary_compile_allowed = false,
            .reason = "bounded router/topk/permute runtime object still missing",
            .next_action = "promote_deepseek_sorted_true_intake_lane",
            .requires_router_runtime_object = true,
            .route_local_witness_attached = true,
            .router = .{
                .enabled = true,
                .top_k = 4,
                .sorted = true,
                .uses_gather = true,
                .uses_scatter = true,
                .historical_workaround_exists = true,
                .ordinary_import_ok = false,
                .runtime_object_attached = true,
            },
        },
    };

    const witness = try buildWitness(alloc, live_shell, manifest);
    try std.testing.expect(witness.blocked_without_route_tensor);
    try std.testing.expectEqualStrings("moe_route_tensor", witness.shared_admission_result);
    try std.testing.expect(witness.raw_front_door_ready);
    try std.testing.expect(witness.live_shell_entered);
    try std.testing.expect(!witness.requires_debug_frontier_field);
    try std.testing.expect(witness.lawful_route_tensor_ingress_closure);
    try std.testing.expectEqualStrings("promote_route_tensor_ingress_into_shared_front_door", witness.next_action);
}
