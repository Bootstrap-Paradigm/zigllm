const std = @import("std");
const json = std.json;
const iree_root = @import("iree_root");
const manifest_mod = iree_root.manifest;
const backend_mod = iree_root.backend;

const RouterTopKPermuteRuntimeObjectWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "router_topk_permute_runtime_object_witness",
    object_family: []const u8 = "router_topk_permute_runtime_object",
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

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\router-topk-permute-runtime-object-witness - materialize the first reusable MoE router runtime object
        \\
        \\Usage:
        \\  router-topk-permute-runtime-object-witness --manifest <manifest.json> --token-count N --num-experts N
        \\      [--witness-out <router_topk_permute_runtime_object_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Prove that the admitted frontier no longer owns only a route tensor law,
        \\  but also a bounded reusable runtime object for router/topk/permute.
        \\
    , .{}) catch {};
}

fn defaultWitnessPath(alloc: std.mem.Allocator, manifest_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(manifest_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "router_topk_permute_runtime_object_witness.json" });
}

fn synthesizeTokens(alloc: std.mem.Allocator, token_count: usize) ![]i64 {
    const tokens = try alloc.alloc(i64, token_count);
    for (tokens, 0..) |*token, idx| token.* = @intCast(idx + 1);
    return tokens;
}

fn synthesizeRouteLogits(
    alloc: std.mem.Allocator,
    token_count: usize,
    num_experts: u32,
) ![]f32 {
    const len = token_count * num_experts;
    const logits = try alloc.alloc(f32, len);
    for (0..token_count) |token_idx| {
        for (0..num_experts) |expert_idx| {
            const flat_idx = token_idx * num_experts + expert_idx;
            logits[flat_idx] = @as(f32, @floatFromInt((expert_idx % num_experts) + 1)) +
                @as(f32, @floatFromInt(token_idx)) * 0.01;
        }
    }
    return logits;
}

fn buildConfig(manifest: manifest_mod.Manifest) backend_mod.IreeConfig {
    return .{
        .vmfb_path = "router.vmfb",
        .irpa_path = "weights.irpa",
        .device = "local-task",
        .num_layers = manifest.model.num_layers,
        .num_kv_heads = manifest.model.num_kv_heads,
        .head_dim = manifest.model.head_dim,
        .vocab_size = manifest.model.vocab_size,
        .past_seq = 0,
        .route = backend_mod.RouteWitness.fromManifestRoute(manifest.route),
    };
}

fn buildWitness(
    alloc: std.mem.Allocator,
    manifest: manifest_mod.Manifest,
    token_count: usize,
    num_experts: u32,
) !RouterTopKPermuteRuntimeObjectWitness {
    if (token_count == 0) return error.TokenCountMustBePositive;
    if (num_experts == 0) return error.NumExpertsMustBePositive;
    if (!manifest.route.requires_router_runtime_object) return error.ManifestRouteDoesNotRequireRouteTensor;
    if (!manifest.route.router.enabled) return error.ManifestRouteHasNoRouterFrontier;
    if (num_experts < manifest.route.router.top_k) return error.NumExpertsBelowTopK;

    const route_obj = try backend_mod.RouteWitness.fromManifestRoute(manifest.route).materializeRouterObject();
    const tokens = try synthesizeTokens(alloc, token_count);
    defer alloc.free(tokens);
    const route_logits = try synthesizeRouteLogits(alloc, token_count, num_experts);
    defer alloc.free(route_logits);

    var backend = try backend_mod.IreeBackend.init(alloc, buildConfig(manifest));
    defer backend.deinit();

    const first = try backend.forwardRouterFrontier(tokens, 0, num_experts, route_logits);
    const first_witness = first.route_witness orelse return error.MissingRouteWitness;

    const second = try backend.forwardRouterFrontier(tokens, 0, num_experts, route_logits);
    const second_witness = second.route_witness orelse return error.MissingRouteWitness;

    const reusable =
        route_obj.canAttachBoundedHostShim() and
        first_witness.path_closure and
        second_witness.runtime_reused;

    return .{
        .model_name = manifest.model.name,
        .lane = manifest.route.lane,
        .route_kind = manifest.route.kind,
        .token_count = token_count,
        .num_experts = num_experts,
        .route_top_k = manifest.route.router.top_k,
        .route_sorted = manifest.route.router.sorted,
        .route_uses_gather = manifest.route.router.uses_gather,
        .route_uses_scatter = manifest.route.router.uses_scatter,
        .route_local_object_materialized = true,
        .bounded_runtime_initialized = true,
        .first_path_closure = first_witness.path_closure,
        .first_performance_closure = first_witness.performance_closure,
        .first_routed_entries = first_witness.routed_entries,
        .first_max_entries_per_expert = first_witness.max_entries_per_expert,
        .runtime_reused_on_second_pass = second_witness.runtime_reused,
        .reusable_runtime_closure = reusable,
        .observed_relation = if (reusable)
            "admitted_frontier_owns_reusable_router_runtime"
        else
            "router_runtime_split_brain",
        .next_action = if (reusable)
            "promote_router_runtime_into_live_request_shell"
        else
            "repair_router_runtime_split_brain",
    };
}

fn writeWitness(path: []const u8, witness: RouterTopKPermuteRuntimeObjectWitness) !void {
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
        "router runtime object witness emitted\n  manifest={s}\n  witness={s}\n  lane={s}\n  relation={s}\n  next_action={s}\n",
        .{
            resolved_manifest_path,
            witness_path,
            witness.lane,
            witness.observed_relation,
            witness.next_action,
        },
    );
}

test "router runtime object becomes reusable on second pass" {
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
    try std.testing.expect(witness.route_local_object_materialized);
    try std.testing.expect(witness.bounded_runtime_initialized);
    try std.testing.expect(witness.first_path_closure);
    try std.testing.expect(!witness.first_performance_closure);
    try std.testing.expect(witness.runtime_reused_on_second_pass);
    try std.testing.expect(witness.reusable_runtime_closure);
    try std.testing.expectEqualStrings("admitted_frontier_owns_reusable_router_runtime", witness.observed_relation);
    try std.testing.expectEqualStrings("promote_router_runtime_into_live_request_shell", witness.next_action);
}

test "num experts must satisfy top-k for runtime object witness" {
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
