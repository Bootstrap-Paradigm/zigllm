const std = @import("std");
const json = std.json;
const iree_root = @import("iree_root");
const manifest_mod = iree_root.manifest;
const backend_mod = iree_root.backend;
const pipeline_mod = iree_root.pipeline;
const endpoint_mod = iree_root.endpoint;

const RouteTensorAdmissionWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "route_tensor_admission_witness",
    admission_family: []const u8 = "frontier_route_tensor_completion",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    endpoint_route: []const u8,
    pipeline_name: []const u8,
    token_count: usize,
    num_experts: u32,
    route_top_k: u32,
    route_sorted: bool,
    route_uses_gather: bool,
    route_uses_scatter: bool,
    blocked_without_route_tensor: bool,
    admitted_with_route_tensor: bool,
    blocked_next_action: []const u8,
    route_tensor_shape_ok: bool,
    route_local_workaround_exists: bool,
    route_local_object_materializable: bool,
    lawful_route_tensor_closure: bool,
    observed_relation: []const u8,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\route-tensor-admission-witness - prove a frontier lane is blocked until a lawful route tensor exists
        \\
        \\Usage:
        \\  route-tensor-admission-witness --manifest <manifest.json> --token-count N --num-experts N
        \\      [--witness-out <route_tensor_admission_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Reify the MoE/router frontier as one bounded admission truth:
        \\  the same front door is blocked without a lawful route tensor and ready with one.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, manifest_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(manifest_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "route_tensor_admission_witness.json" });
}

fn buildPipeline(route: manifest_mod.Manifest.Route) pipeline_mod.PipelineDef {
    return .{
        .name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .stages_buf = .{
            .{
                .name = "router",
                .kind = .vmfb,
                .vmfb_path = "router.vmfb",
                .irpa_path = "weights.irpa",
                .route = backend_mod.RouteWitness.fromManifestRoute(route),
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
    for (logits, 0..) |*logit, idx| {
        logit.* = @floatFromInt((idx % num_experts) + 1);
    }
    return .{
        .logits = logits,
        .num_experts = num_experts,
    };
}

fn buildWitness(
    alloc: std.mem.Allocator,
    manifest: manifest_mod.Manifest,
    token_count: usize,
    num_experts: u32,
) !RouteTensorAdmissionWitness {
    if (token_count == 0) return error.TokenCountMustBePositive;
    if (num_experts == 0) return error.NumExpertsMustBePositive;
    if (!manifest.route.requires_router_runtime_object) return error.ManifestRouteDoesNotRequireRouteTensor;
    if (!manifest.route.router.enabled) return error.ManifestRouteHasNoRouterFrontier;
    if (num_experts < manifest.route.router.top_k) return error.NumExpertsBelowTopK;

    const def = buildPipeline(manifest.route);
    const tokens = try synthesizeTokens(alloc, token_count);
    defer alloc.free(tokens);

    const blocked_prep = try endpoint_mod.prepareRawFrontDoorForPipeline(def, endpoint_mod.CHAT_ENDPOINT, .{
        .token_ids = tokens,
    });
    const blocked = switch (blocked_prep) {
        .blocked => |value| value,
        .ready => return error.ExpectedBlockedWithoutRouteTensor,
    };

    const route_tensor = try synthesizeRouteTensor(alloc, token_count, num_experts);
    defer alloc.free(route_tensor.logits);
    const admitted_prep = try endpoint_mod.prepareRawFrontDoorForPipeline(def, endpoint_mod.CHAT_ENDPOINT, .{
        .token_ids = tokens,
        .route_tensor = route_tensor,
    });
    const admitted = switch (admitted_prep) {
        .ready => |stage_output| stage_output,
        .blocked => return error.ExpectedReadyWithRouteTensor,
    };

    const route_local = try backend_mod.RouteWitness.fromManifestRoute(manifest.route).router.materialize(manifest.route.lane);

    const lawful =
        blocked.requires_route_tensor and
        std.mem.eql(u8, blocked.next_action, "promote_deepseek_sorted_true_intake_lane") and
        admitted.shape[1] == token_count and
        admitted.shape[2] == num_experts;

    return .{
        .model_name = manifest.model.name,
        .lane = manifest.route.lane,
        .route_kind = manifest.route.kind,
        .endpoint_route = endpoint_mod.CHAT_ENDPOINT.route,
        .pipeline_name = endpoint_mod.CHAT_ENDPOINT.pipeline_name,
        .token_count = token_count,
        .num_experts = num_experts,
        .route_top_k = manifest.route.router.top_k,
        .route_sorted = manifest.route.router.sorted,
        .route_uses_gather = manifest.route.router.uses_gather,
        .route_uses_scatter = manifest.route.router.uses_scatter,
        .blocked_without_route_tensor = true,
        .admitted_with_route_tensor = true,
        .blocked_next_action = blocked.next_action,
        .route_tensor_shape_ok = route_tensor.logits.len == token_count * num_experts,
        .route_local_workaround_exists = manifest.route.router.historical_workaround_exists,
        .route_local_object_materializable = route_local.canAttachBoundedHostShim(),
        .lawful_route_tensor_closure = lawful,
        .observed_relation = if (lawful)
            "blocked_until_route_tensor_then_ready"
        else
            "frontier_route_tensor_split_brain",
        .next_action = if (lawful)
            "attach_router_topk_permute_runtime_object"
        else
            "repair_route_tensor_admission_split_brain",
    };
}

fn writeWitness(path: []const u8, witness: RouteTensorAdmissionWitness) !void {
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
    var manifest_path: ?[]const u8 = null;
    var witness_out: ?[]const u8 = null;
    var token_count: ?usize = null;
    var num_experts: ?u32 = null;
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
        if (std.mem.eql(u8, arg, "--num-experts")) {
            i += 1;
            if (i >= args.len) return error.MissingNumExperts;
            num_experts = try std.fmt.parseInt(u32, args[i], 10);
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

    const resolved_manifest_path = manifest_path orelse return error.MissingManifestPath;
    const resolved_token_count = token_count orelse return error.MissingTokenCount;
    const resolved_num_experts = num_experts orelse return error.MissingNumExperts;

    const parsed_manifest = try manifest_mod.loadManifest(alloc, resolved_manifest_path);
    const manifest = parsed_manifest.value;
    const witness = try buildWitness(alloc, manifest, resolved_token_count, resolved_num_experts);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_manifest_path);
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
        "route tensor admission witness emitted\n  manifest={s}\n  witness={s}\n  lane={s}\n  relation={s}\n  next_action={s}\n",
        .{
            resolved_manifest_path,
            witness_path,
            witness.lane,
            witness.observed_relation,
            witness.next_action,
        },
    );
}

test "frontier lane is blocked without route tensor and ready with lawful route tensor" {
    const allocator = std.testing.allocator;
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

    const witness = try buildWitness(allocator, manifest, 2, 6);
    try std.testing.expect(witness.lawful_route_tensor_closure);
    try std.testing.expect(witness.blocked_without_route_tensor);
    try std.testing.expect(witness.admitted_with_route_tensor);
    try std.testing.expect(witness.route_tensor_shape_ok);
    try std.testing.expect(witness.route_local_object_materializable);
    try std.testing.expectEqualStrings("blocked_until_route_tensor_then_ready", witness.observed_relation);
    try std.testing.expectEqualStrings("attach_router_topk_permute_runtime_object", witness.next_action);
}

test "num experts must satisfy top-k" {
    const allocator = std.testing.allocator;
    const manifest = manifest_mod.Manifest{
        .model = .{ .name = "deepseek-ai/DeepSeek-V3" },
        .route = .{
            .lane = "deepseek_noaux_sorted_true",
            .kind = "named_frontier_lane",
            .next_action = "promote_deepseek_sorted_true_intake_lane",
            .requires_router_runtime_object = true,
            .router = .{
                .enabled = true,
                .top_k = 8,
                .sorted = true,
                .uses_gather = true,
                .uses_scatter = true,
                .historical_workaround_exists = true,
                .ordinary_import_ok = false,
            },
        },
    };

    try std.testing.expectError(error.NumExpertsBelowTopK, buildWitness(allocator, manifest, 2, 4));
}
