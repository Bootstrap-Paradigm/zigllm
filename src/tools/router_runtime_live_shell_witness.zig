const std = @import("std");
const json = std.json;
const iree_root = @import("iree_root");
const manifest_mod = iree_root.manifest;
const backend_mod = iree_root.backend;
const pipeline_mod = iree_root.pipeline;
const endpoint_mod = iree_root.endpoint;

const RouterTopKPermuteRuntimeObjectWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    token_count: usize,
    num_experts: u32,
    route_top_k: u32,
    route_sorted: bool,
    route_uses_gather: bool,
    route_uses_scatter: bool,
    route_local_object_materialized: bool,
    bounded_runtime_initialized: bool,
    first_path_closure: bool,
    first_performance_closure: bool,
    first_routed_entries: u32,
    first_max_entries_per_expert: u32,
    runtime_reused_on_second_pass: bool,
    reusable_runtime_closure: bool,
    observed_relation: []const u8,
    next_action: []const u8,
};

const RouterRuntimeLiveShellWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "router_runtime_live_shell_witness",
    object_family: []const u8 = "router_runtime_live_shell_witness",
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

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\router-runtime-live-shell-witness - prove a reusable router runtime survives the live request shell
        \\
        \\Usage:
        \\  router-runtime-live-shell-witness --runtime-object <router_topk_permute_runtime_object_witness.json> --manifest <manifest.json>
        \\      [--witness-out <router_runtime_live_shell_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Reify the step after the first runtime organ:
        \\  the router runtime must survive raw front-door preparation, pipeline execution,
        \\  and reuse across a second request-shaped pass.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, runtime_object_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(runtime_object_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "router_runtime_live_shell_witness.json" });
}

fn loadRuntimeObjectWitness(alloc: std.mem.Allocator, path: []const u8) !RouterTopKPermuteRuntimeObjectWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(RouterTopKPermuteRuntimeObjectWitness, alloc, text, .{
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
    runtime_object: RouterTopKPermuteRuntimeObjectWitness,
    manifest: manifest_mod.Manifest,
) !RouterRuntimeLiveShellWitness {
    if (!std.mem.eql(u8, runtime_object.witness_kind, "router_topk_permute_runtime_object_witness")) {
        return error.ExpectedRouterRuntimeObjectWitness;
    }
    if (!runtime_object.reusable_runtime_closure) return error.RuntimeObjectNotReusable;
    if (!std.mem.eql(u8, runtime_object.next_action, "promote_router_runtime_into_live_request_shell")) {
        return error.RuntimeObjectNotReadyForLiveShell;
    }
    if (!std.mem.eql(u8, manifest.route.lane, runtime_object.lane)) return error.RouteLaneMismatch;

    const def = buildPipeline(manifest);
    var executor = pipeline_mod.PipelineExecutor.init(alloc, def);
    defer executor.deinit();
    try executor.loadBackends();

    const tokens = try synthesizeTokens(alloc, runtime_object.token_count);
    defer alloc.free(tokens);
    const route_tensor = try synthesizeRouteTensor(alloc, runtime_object.token_count, runtime_object.num_experts);
    defer alloc.free(route_tensor.logits);

    const prepared = try endpoint_mod.prepareRawFrontDoorForPipeline(def, endpoint_mod.CHAT_ENDPOINT, .{
        .token_ids = tokens,
        .route_tensor = route_tensor,
    });
    const initial = switch (prepared) {
        .ready => |stage_output| stage_output,
        .blocked => return error.ExpectedReadyFrontDoorPreparation,
    };

    const first_output = try executor.run(initial);
    const first_route_witness = first_output.route_witness orelse return error.ExpectedRouteWitness;
    const second_output = try executor.run(initial);
    const second_route_witness = second_output.route_witness orelse return error.ExpectedRouteWitness;

    const live_shell_closure =
        first_route_witness.path_closure and
        second_route_witness.runtime_reused;

    return .{
        .model_name = runtime_object.model_name,
        .lane = runtime_object.lane,
        .route_kind = runtime_object.route_kind,
        .endpoint_route = endpoint_mod.CHAT_ENDPOINT.route,
        .pipeline_name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .token_count = runtime_object.token_count,
        .num_experts = runtime_object.num_experts,
        .route_top_k = runtime_object.route_top_k,
        .route_sorted = runtime_object.route_sorted,
        .raw_front_door_ready = true,
        .route_tensor_shape_ok = route_tensor.logits.len == runtime_object.token_count * @as(usize, runtime_object.num_experts),
        .first_request_path_closure = first_route_witness.path_closure,
        .second_request_runtime_reused = second_route_witness.runtime_reused,
        .live_shell_incarnation_closure = live_shell_closure,
        .observed_relation = if (live_shell_closure)
            "reusable_router_runtime_survives_live_request_shell"
        else
            "router_runtime_live_shell_split_brain",
        .next_action = if (live_shell_closure)
            "materialize_route_tensor_ingress_witness"
        else
            "repair_router_runtime_live_shell_split_brain",
    };
}

fn writeWitness(path: []const u8, witness: RouterRuntimeLiveShellWitness) !void {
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
    var runtime_object_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--runtime-object")) {
            i += 1;
            if (i >= args.len) return error.MissingRuntimeObjectPath;
            runtime_object_path = args[i];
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

    const resolved_runtime_object_path = runtime_object_path orelse return error.MissingRuntimeObjectPath;
    const resolved_manifest_path = manifest_path orelse return error.MissingManifestPath;

    const runtime_object = try loadRuntimeObjectWitness(alloc, resolved_runtime_object_path);
    const parsed_manifest = try manifest_mod.loadManifest(alloc, resolved_manifest_path);
    const manifest = parsed_manifest.value;
    const witness = try buildWitness(alloc, runtime_object, manifest);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_runtime_object_path);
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
        "router runtime live shell witness emitted\n  runtime_object={s}\n  manifest={s}\n  witness={s}\n  lane={s}\n  relation={s}\n  next_action={s}\n",
        .{
            resolved_runtime_object_path,
            resolved_manifest_path,
            witness_path,
            witness.lane,
            witness.observed_relation,
            witness.next_action,
        },
    );
}

test "reusable router runtime survives live request shell" {
    const allocator = std.testing.allocator;
    const runtime_object = RouterTopKPermuteRuntimeObjectWitness{
        .witness_kind = "router_topk_permute_runtime_object_witness",
        .model_name = "deepseek-ai/DeepSeek-V3",
        .lane = "deepseek_noaux_sorted_true",
        .route_kind = "named_frontier_lane",
        .token_count = 2,
        .num_experts = 6,
        .route_top_k = 4,
        .route_sorted = true,
        .route_uses_gather = true,
        .route_uses_scatter = true,
        .route_local_object_materialized = true,
        .bounded_runtime_initialized = true,
        .first_path_closure = true,
        .first_performance_closure = false,
        .first_routed_entries = 8,
        .first_max_entries_per_expert = 2,
        .runtime_reused_on_second_pass = true,
        .reusable_runtime_closure = true,
        .observed_relation = "admitted_frontier_owns_reusable_router_runtime",
        .next_action = "promote_router_runtime_into_live_request_shell",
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
                .runtime_object_attached = false,
            },
        },
    };

    const witness = try buildWitness(allocator, runtime_object, manifest);
    try std.testing.expect(witness.raw_front_door_ready);
    try std.testing.expect(witness.route_tensor_shape_ok);
    try std.testing.expect(witness.first_request_path_closure);
    try std.testing.expect(witness.second_request_runtime_reused);
    try std.testing.expect(witness.live_shell_incarnation_closure);
    try std.testing.expectEqualStrings("reusable_router_runtime_survives_live_request_shell", witness.observed_relation);
    try std.testing.expectEqualStrings("materialize_route_tensor_ingress_witness", witness.next_action);
}

test "runtime object witness must already be reusable" {
    const allocator = std.testing.allocator;
    const runtime_object = RouterTopKPermuteRuntimeObjectWitness{
        .witness_kind = "router_topk_permute_runtime_object_witness",
        .model_name = "deepseek-ai/DeepSeek-V3",
        .lane = "deepseek_noaux_sorted_true",
        .route_kind = "named_frontier_lane",
        .token_count = 2,
        .num_experts = 6,
        .route_top_k = 4,
        .route_sorted = true,
        .route_uses_gather = true,
        .route_uses_scatter = true,
        .route_local_object_materialized = true,
        .bounded_runtime_initialized = true,
        .first_path_closure = true,
        .first_performance_closure = false,
        .first_routed_entries = 8,
        .first_max_entries_per_expert = 2,
        .runtime_reused_on_second_pass = false,
        .reusable_runtime_closure = false,
        .observed_relation = "router_runtime_split_brain",
        .next_action = "repair_router_runtime_split_brain",
    };
    const manifest = manifest_mod.Manifest{
        .model = .{ .name = "deepseek-ai/DeepSeek-V3" },
        .route = .{
            .lane = "deepseek_noaux_sorted_true",
            .kind = "named_frontier_lane",
            .requires_router_runtime_object = true,
            .router = .{
                .enabled = true,
                .top_k = 4,
                .sorted = true,
                .uses_gather = true,
                .uses_scatter = true,
                .historical_workaround_exists = true,
            },
        },
    };

    try std.testing.expectError(error.RuntimeObjectNotReusable, buildWitness(allocator, runtime_object, manifest));
}
