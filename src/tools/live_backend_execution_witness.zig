const std = @import("std");
const json = std.json;
const iree_backend = @import("iree_backend");

const BackendPerformanceWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    runtime_family: []const u8,
    performance_family: []const u8,
    backend_performance_closure: bool,
    platform: []const u8,
    selected_backend: []const u8,
    selected_latency_ms: f32,
    vmfb_path: []const u8,
    kernel_backend: []const u8,
    kernel_reason: []const u8,
    kernel_estimated_speedup: f32,
    latency_source: []const u8,
    past_seq: u32,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const ManifestSubset = struct {
    model: Model = .{},
    route: Route = .{},

    const Model = struct {
        num_layers: u32 = 0,
        num_kv_heads: u32 = 0,
        head_dim: u32 = 0,
        vocab_size: u32 = 0,
    };

    const Route = struct {
        lane: []const u8 = "dense_mainline",
        kind: []const u8 = "dense_mainline",
        intake_kind: []const u8 = "dense_mainline",
        maturity: []const u8 = "Solved",
        ordinary_compile_allowed: bool = true,
        next_action: []const u8 = "compile_dense_mainline",
        requires_router_runtime_object: bool = false,
        requires_process_isolation: bool = false,
        custom_op_admission_lane: bool = false,
        route_local_witness_attached: bool = false,
        router: Router = .{},

        const Router = struct {
            enabled: bool = false,
            top_k: u32 = 0,
            sorted: bool = false,
            uses_gather: bool = false,
            uses_scatter: bool = false,
            historical_workaround_exists: bool = false,
            ordinary_import_ok: bool = true,
            runtime_object_attached: bool = false,
        };
    };
};

const ArtifactProbe = struct {
    exists: bool,
    size_bytes: u64,
    sampled_bytes: usize,
    sample_checksum: u64,
    probe_latency_ns: u64,
};

const LiveExecutionObservation = struct {
    artifact: ArtifactProbe,
    init_latency_ns: u64,
    forward_latency_ns: u64,
    total_latency_ns: u64,
    invocation_ok: bool,
    blocked_by_route_contract: bool,
    blocked_reason: ?[]const u8 = null,
    observed_event: []const u8,
    output_logits_len: usize,
    next_action: []const u8,
};

const LiveBackendExecutionWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "live_backend_execution_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    runtime_family: []const u8,
    performance_family: []const u8,
    live_execution_family: []const u8 = "iree_backend_shell",
    live_backend_execution_closure: bool = true,
    platform: []const u8,
    selected_backend: []const u8,
    vmfb_path: []const u8,
    irpa_path: []const u8,
    artifact_contact_closure: bool,
    artifact_exists: bool,
    vmfb_size_bytes: u64,
    artifact_sampled_bytes: usize,
    artifact_sample_checksum: u64,
    artifact_probe_latency_ns: u64,
    init_latency_ns: u64,
    forward_latency_ns: u64,
    total_latency_ns: u64,
    invocation_ok: bool,
    blocked_by_route_contract: bool,
    blocked_reason: ?[]const u8 = null,
    observed_event: []const u8,
    output_logits_len: usize,
    past_seq: u32,
    numerics_known: bool,
    effects_known: bool,
    truth_source: []const u8 = "live_backend_shell_plus_artifact_contact",
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\live-backend-execution-witness - touch a real backend artifact and run one bounded live backend-shell step
        \\
        \\Usage:
        \\  live-backend-execution-witness --backend-performance <backend_performance_witness.json> --manifest <manifest.json>
        \\      [--irpa-path <weights.irpa>] [--token-count N] [--witness-out <live_backend_execution_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Promote backend-measured closure into live backend execution closure.
        \\  This tool does not claim backend numerics or full hardware performance.
        \\  It proves one stronger fact:
        \\    the system touched the selected artifact and exercised the live backend shell,
        \\    either by a bounded forward call or by a typed live refusal.
        \\
    , .{}) catch {};
}

fn hashBytes(bytes: []const u8) u64 {
    var state: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        state ^= @as(u64, b);
        state *%= 0x100000001b3;
    }
    return state;
}

fn saturatingElapsed(start_ns: i128, end_ns: i128) u64 {
    const delta = end_ns - start_ns;
    if (delta <= 0) return 1;
    return std.math.cast(u64, delta) orelse std.math.maxInt(u64);
}

fn parseRouteKind(kind: []const u8) iree_backend.RouteWitness.Kind {
    if (std.mem.eql(u8, kind, "dense_mainline")) return .dense_mainline;
    if (std.mem.eql(u8, kind, "named_frontier_lane")) return .named_frontier_lane;
    if (std.mem.eql(u8, kind, "bounded_frontier")) return .bounded_frontier;
    if (std.mem.eql(u8, kind, "custom_op_bounded_lane")) return .bounded_frontier;
    return .unknown;
}

fn loadBackendPerformanceWitness(alloc: std.mem.Allocator, path: []const u8) !BackendPerformanceWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(BackendPerformanceWitness, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn loadManifestSubset(alloc: std.mem.Allocator, path: []const u8) !ManifestSubset {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(ManifestSubset, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn openFileMaybeAbsolute(path: []const u8) !std.fs.File {
    if (std.fs.path.isAbsolute(path)) return std.fs.openFileAbsolute(path, .{});
    return std.fs.cwd().openFile(path, .{});
}

fn probeArtifact(path: []const u8) !ArtifactProbe {
    const start = std.time.nanoTimestamp();
    var file = try openFileMaybeAbsolute(path);
    defer file.close();

    const stat = try file.stat();
    var buffer: [4096]u8 = undefined;
    const sample_len_u64 = @min(@as(u64, buffer.len), stat.size);
    const sample_len: usize = @intCast(sample_len_u64);
    const read_n = if (sample_len > 0) try file.readAll(buffer[0..sample_len]) else 0;
    const end = std.time.nanoTimestamp();

    return .{
        .exists = true,
        .size_bytes = stat.size,
        .sampled_bytes = read_n,
        .sample_checksum = hashBytes(buffer[0..read_n]),
        .probe_latency_ns = saturatingElapsed(start, end),
    };
}

fn buildConfig(
    witness: BackendPerformanceWitness,
    manifest: ManifestSubset,
    irpa_path: []const u8,
) !iree_backend.IreeConfig {
    if (!std.mem.eql(u8, manifest.route.lane, witness.lane)) return error.RouteLaneMismatch;

    return .{
        .vmfb_path = witness.vmfb_path,
        .irpa_path = irpa_path,
        .device = witness.selected_backend,
        .num_layers = manifest.model.num_layers,
        .num_kv_heads = manifest.model.num_kv_heads,
        .head_dim = manifest.model.head_dim,
        .vocab_size = manifest.model.vocab_size,
        .past_seq = witness.past_seq,
        .route = .{
            .lane = manifest.route.lane,
            .kind = parseRouteKind(manifest.route.kind),
            .intake_kind = manifest.route.intake_kind,
            .maturity = manifest.route.maturity,
            .ordinary_dense_runtime_allowed = manifest.route.ordinary_compile_allowed,
            .next_action = manifest.route.next_action,
            .requires_router_runtime_object = manifest.route.requires_router_runtime_object,
            .requires_process_isolation = manifest.route.requires_process_isolation,
            .custom_op_admission_lane = manifest.route.custom_op_admission_lane,
            .route_local_witness_attached = manifest.route.route_local_witness_attached,
            .router = .{
                .enabled = manifest.route.router.enabled,
                .top_k = manifest.route.router.top_k,
                .sorted = manifest.route.router.sorted,
                .uses_gather = manifest.route.router.uses_gather,
                .uses_scatter = manifest.route.router.uses_scatter,
                .historical_workaround_exists = manifest.route.router.historical_workaround_exists,
                .ordinary_import_ok = manifest.route.router.ordinary_import_ok,
                .runtime_object_attached = manifest.route.router.runtime_object_attached,
            },
        },
    };
}

fn deriveNextAction(blocked_by_route_contract: bool, numerics_known: bool) []const u8 {
    if (blocked_by_route_contract) return "attach_live_request_shell_witness";
    if (!numerics_known) return "prove_backend_numerics_contract";
    return "promote_live_backend_request_path";
}

fn collectLiveExecution(
    alloc: std.mem.Allocator,
    witness: BackendPerformanceWitness,
    manifest: ManifestSubset,
    irpa_path: []const u8,
    token_count: usize,
) !LiveExecutionObservation {
    if (token_count == 0) return error.TokenCountMustBePositive;

    const artifact = try probeArtifact(witness.vmfb_path);
    const config = try buildConfig(witness, manifest, irpa_path);

    const init_start = std.time.nanoTimestamp();
    var backend = try iree_backend.IreeBackend.init(alloc, config);
    defer backend.deinit();
    const init_end = std.time.nanoTimestamp();

    const input_ids = try alloc.alloc(i64, token_count);
    defer alloc.free(input_ids);
    @memset(input_ids, 1);

    const forward_start = std.time.nanoTimestamp();
    const result = backend.forward(input_ids, 0, &[_][]const f32{}) catch |err| switch (err) {
        error.RouteBlocked => {
            const forward_end = std.time.nanoTimestamp();
            const init_latency_ns = saturatingElapsed(init_start, init_end);
            const forward_latency_ns = saturatingElapsed(forward_start, forward_end);
            return .{
                .artifact = artifact,
                .init_latency_ns = init_latency_ns,
                .forward_latency_ns = forward_latency_ns,
                .total_latency_ns = artifact.probe_latency_ns + init_latency_ns + forward_latency_ns,
                .invocation_ok = false,
                .blocked_by_route_contract = true,
                .blocked_reason = config.route.blockedReason(),
                .observed_event = "route_blocked_live",
                .output_logits_len = 0,
                .next_action = deriveNextAction(true, witness.numerics_known),
            };
        },
        else => return err,
    };
    const forward_end = std.time.nanoTimestamp();

    const init_latency_ns = saturatingElapsed(init_start, init_end);
    const forward_latency_ns = saturatingElapsed(forward_start, forward_end);
    return .{
        .artifact = artifact,
        .init_latency_ns = init_latency_ns,
        .forward_latency_ns = forward_latency_ns,
        .total_latency_ns = artifact.probe_latency_ns + init_latency_ns + forward_latency_ns,
        .invocation_ok = true,
        .blocked_by_route_contract = false,
        .observed_event = "forward_invocation_ok",
        .output_logits_len = result.logits.len,
        .next_action = deriveNextAction(false, witness.numerics_known),
    };
}

fn buildWitness(
    alloc: std.mem.Allocator,
    perf: BackendPerformanceWitness,
    manifest: ManifestSubset,
    irpa_path: []const u8,
    token_count: usize,
) !LiveBackendExecutionWitness {
    if (!std.mem.eql(u8, perf.witness_kind, "backend_performance_witness")) {
        return error.UnsupportedWitnessKind;
    }
    if (!perf.backend_performance_closure) return error.BackendPerformanceClosureRequired;
    if (!std.mem.eql(u8, perf.next_action, "collect_live_backend_execution_witness")) {
        return error.BackendWitnessNotReadyForLiveExecution;
    }

    const observation = try collectLiveExecution(alloc, perf, manifest, irpa_path, token_count);
    return .{
        .model_name = perf.model_name,
        .lane = perf.lane,
        .route_kind = perf.route_kind,
        .runner = perf.runner,
        .runtime_family = perf.runtime_family,
        .performance_family = perf.performance_family,
        .platform = perf.platform,
        .selected_backend = perf.selected_backend,
        .vmfb_path = perf.vmfb_path,
        .irpa_path = irpa_path,
        .artifact_contact_closure = observation.artifact.exists,
        .artifact_exists = observation.artifact.exists,
        .vmfb_size_bytes = observation.artifact.size_bytes,
        .artifact_sampled_bytes = observation.artifact.sampled_bytes,
        .artifact_sample_checksum = observation.artifact.sample_checksum,
        .artifact_probe_latency_ns = observation.artifact.probe_latency_ns,
        .init_latency_ns = observation.init_latency_ns,
        .forward_latency_ns = observation.forward_latency_ns,
        .total_latency_ns = observation.total_latency_ns,
        .invocation_ok = observation.invocation_ok,
        .blocked_by_route_contract = observation.blocked_by_route_contract,
        .blocked_reason = observation.blocked_reason,
        .observed_event = observation.observed_event,
        .output_logits_len = observation.output_logits_len,
        .past_seq = perf.past_seq,
        .numerics_known = perf.numerics_known,
        .effects_known = perf.effects_known,
        .next_action = observation.next_action,
    };
}

fn defaultWitnessPath(alloc: std.mem.Allocator, backend_perf_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(backend_perf_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "live_backend_execution_witness.json" });
}

fn writeWitness(path: []const u8, witness: LiveBackendExecutionWitness) !void {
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
    var backend_perf_path: ?[]const u8 = null;
    var manifest_path: ?[]const u8 = null;
    var irpa_path: []const u8 = "weights.irpa";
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
        if (std.mem.eql(u8, arg, "--backend-performance")) {
            i += 1;
            if (i >= args.len) return error.MissingBackendPerformanceWitnessPath;
            backend_perf_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--manifest")) {
            i += 1;
            if (i >= args.len) return error.MissingManifestPath;
            manifest_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--irpa-path")) {
            i += 1;
            if (i >= args.len) return error.MissingIrpaPath;
            irpa_path = args[i];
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

    const resolved_backend_perf_path = backend_perf_path orelse return error.MissingBackendPerformanceWitnessPath;
    const resolved_manifest_path = manifest_path orelse return error.MissingManifestPath;

    const perf = try loadBackendPerformanceWitness(alloc, resolved_backend_perf_path);
    const manifest = try loadManifestSubset(alloc, resolved_manifest_path);
    const witness = try buildWitness(alloc, perf, manifest, irpa_path, token_count);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_backend_perf_path);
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
        "live backend execution witness emitted\n  backend_witness={s}\n  manifest={s}\n  witness={s}\n  event={s}\n  total_latency_ns={d}\n",
        .{
            resolved_backend_perf_path,
            resolved_manifest_path,
            witness_path,
            witness.observed_event,
            witness.total_latency_ns,
        },
    );
}

test "buildWitness touches artifact and performs dense live forward shell" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(.{ .sub_path = "model.vmfb", .data = "vmfb-bytes" });
    const vmfb_path = try tmp.dir.realpathAlloc(alloc, "model.vmfb");
    try tmp.dir.writeFile(.{ .sub_path = "weights.irpa", .data = "irpa" });
    const irpa_path = try tmp.dir.realpathAlloc(alloc, "weights.irpa");

    const perf = BackendPerformanceWitness{
        .witness_kind = "backend_performance_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "dense_mainline",
        .route_kind = "dense_mainline",
        .runner = "route_to_isolated_stream",
        .runtime_family = "isolated_stream_runtime",
        .performance_family = "bounded_stub_performance",
        .backend_performance_closure = true,
        .platform = "apple_silicon",
        .selected_backend = "metal",
        .selected_latency_ms = 8.0,
        .vmfb_path = vmfb_path,
        .kernel_backend = "apple_metal",
        .kernel_reason = "attention specialized",
        .kernel_estimated_speedup = 2.0,
        .latency_source = "manifest_cost_measurements",
        .past_seq = 128,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_live_backend_execution_witness",
    };

    const manifest = ManifestSubset{
        .model = .{
            .num_layers = 24,
            .num_kv_heads = 2,
            .head_dim = 64,
            .vocab_size = 32000,
        },
        .route = .{
            .lane = "dense_mainline",
            .kind = "dense_mainline",
            .intake_kind = "dense_mainline",
            .maturity = "Solved",
            .ordinary_compile_allowed = true,
            .next_action = "compile_dense_mainline",
        },
    };

    const witness = try buildWitness(alloc, perf, manifest, irpa_path, 1);
    try std.testing.expect(witness.live_backend_execution_closure);
    try std.testing.expect(witness.artifact_contact_closure);
    try std.testing.expect(witness.artifact_exists);
    try std.testing.expect(witness.vmfb_size_bytes >= 1);
    try std.testing.expectEqualStrings("forward_invocation_ok", witness.observed_event);
    try std.testing.expect(witness.invocation_ok);
    try std.testing.expect(!witness.blocked_by_route_contract);
    try std.testing.expect(witness.total_latency_ns >= witness.init_latency_ns);
    try std.testing.expectEqualStrings("prove_backend_numerics_contract", witness.next_action);
}

test "buildWitness treats typed live refusal as live backend closure" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(.{ .sub_path = "router.vmfb", .data = "router-bytes" });
    const vmfb_path = try tmp.dir.realpathAlloc(alloc, "router.vmfb");
    try tmp.dir.writeFile(.{ .sub_path = "weights.irpa", .data = "irpa" });
    const irpa_path = try tmp.dir.realpathAlloc(alloc, "weights.irpa");

    const perf = BackendPerformanceWitness{
        .witness_kind = "backend_performance_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .runtime_family = "isolated_stream_runtime",
        .performance_family = "bounded_stub_performance",
        .backend_performance_closure = true,
        .platform = "apple_silicon",
        .selected_backend = "metal",
        .selected_latency_ms = 8.0,
        .vmfb_path = vmfb_path,
        .kernel_backend = "apple_metal",
        .kernel_reason = "attention specialized",
        .kernel_estimated_speedup = 2.0,
        .latency_source = "manifest_cost_measurements",
        .past_seq = 128,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_live_backend_execution_witness",
    };

    const manifest = ManifestSubset{
        .model = .{
            .num_layers = 24,
            .num_kv_heads = 2,
            .head_dim = 64,
            .vocab_size = 32000,
        },
        .route = .{
            .lane = "custom_op_admission_lane",
            .kind = "bounded_frontier",
            .intake_kind = "custom_op_bounded_lane",
            .maturity = "Object solved, system pending",
            .ordinary_compile_allowed = false,
            .next_action = "route_to_isolated_stream",
            .requires_process_isolation = true,
            .custom_op_admission_lane = true,
        },
    };

    const witness = try buildWitness(alloc, perf, manifest, irpa_path, 1);
    try std.testing.expect(witness.live_backend_execution_closure);
    try std.testing.expect(witness.artifact_contact_closure);
    try std.testing.expectEqualStrings("route_blocked_live", witness.observed_event);
    try std.testing.expect(!witness.invocation_ok);
    try std.testing.expect(witness.blocked_by_route_contract);
    try std.testing.expect(witness.blocked_reason != null);
    try std.testing.expectEqualStrings("attach_live_request_shell_witness", witness.next_action);
}

test "buildWitness rejects backend witness not ready for live execution" {
    const perf = BackendPerformanceWitness{
        .witness_kind = "backend_performance_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "dense_mainline",
        .route_kind = "dense_mainline",
        .runner = "route_to_isolated_stream",
        .runtime_family = "isolated_stream_runtime",
        .performance_family = "bounded_stub_performance",
        .backend_performance_closure = true,
        .platform = "apple_silicon",
        .selected_backend = "metal",
        .selected_latency_ms = 8.0,
        .vmfb_path = "model.vmfb",
        .kernel_backend = "apple_metal",
        .kernel_reason = "attention specialized",
        .kernel_estimated_speedup = 2.0,
        .latency_source = "manifest_cost_measurements",
        .past_seq = 128,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "prove_backend_numerics_contract",
    };
    const manifest = ManifestSubset{};
    try std.testing.expectError(
        error.BackendWitnessNotReadyForLiveExecution,
        buildWitness(std.testing.allocator, perf, manifest, "weights.irpa", 1),
    );
}
