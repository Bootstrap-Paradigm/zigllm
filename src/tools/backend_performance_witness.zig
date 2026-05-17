const std = @import("std");
const json = std.json;
const manifest_mod = @import("manifest");
const kernel_select = @import("kernel_select");

const Manifest = manifest_mod.Manifest;

const PerformanceWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    bound_stub_name: []const u8,
    binding_family: []const u8,
    runtime_family: []const u8,
    performance_family: []const u8,
    performance_closure: bool,
    sample_count: usize,
    bytes_touched_per_invocation: usize,
    total_bytes_touched: usize,
    min_latency_ns: u64,
    median_latency_ns: u64,
    max_latency_ns: u64,
    mean_latency_ns: u64,
    latency_span_ns: u64,
    aggregate_checksum: u64,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const BackendPerformanceWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "backend_performance_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    runtime_family: []const u8,
    performance_family: []const u8,
    backend_performance_closure: bool = true,
    platform: []const u8,
    selected_backend: []const u8,
    selected_latency_ms: f32,
    vmfb_path: []const u8,
    kernel_backend: []const u8,
    kernel_reason: []const u8,
    kernel_estimated_speedup: f32,
    latency_source: []const u8 = "manifest_cost_measurements",
    past_seq: u32,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8 = "collect_live_backend_execution_witness",
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\backend-performance-witness - bind bounded performance evidence to real backend measurements
        \\
        \\Usage:
        \\  backend-performance-witness --performance <performance_witness.json> --manifest <manifest.json> [--past-seq N] [--witness-out <backend_performance_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Promote bounded performance closure into backend-measured closure by
        \\  attaching real manifest cost entries and kernel selection facts. This
        \\  is measured backend truth, not yet live request execution truth.
        \\
    , .{}) catch {};
}

fn loadPerformanceWitness(alloc: std.mem.Allocator, path: []const u8) !PerformanceWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(PerformanceWitness, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn parsePlatform(name: []const u8) kernel_select.Platform {
    if (std.mem.eql(u8, name, "apple_silicon") or std.mem.eql(u8, name, "metal")) return .apple_silicon;
    if (std.mem.eql(u8, name, "nvidia_cuda") or std.mem.eql(u8, name, "cuda")) return .nvidia_cuda;
    if (std.mem.eql(u8, name, "amd_rocm") or std.mem.eql(u8, name, "rocm")) return .amd_rocm;
    if (std.mem.eql(u8, name, "intel_cpu")) return .intel_cpu;
    if (std.mem.eql(u8, name, "arm_cpu")) return .arm_cpu;
    return .generic;
}

fn selectKernelChoice(platform: kernel_select.Platform) kernel_select.KernelChoice {
    const choices = kernel_select.selectKernels(platform);
    for (choices) |choice| {
        if (choice.op == .attention) return choice;
    }
    return .{
        .op = .attention,
        .backend = .iree_codegen,
        .reason = "No specialized backend kernel choice found",
        .estimated_speedup = 1.0,
    };
}

fn defaultWitnessPath(alloc: std.mem.Allocator, performance_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(performance_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "backend_performance_witness.json" });
}

fn writeWitness(path: []const u8, witness: BackendPerformanceWitness) !void {
    const file = try std.fs.cwd().createFile(path, .{ .truncate = true });
    defer file.close();
    const writer = file.deprecatedWriter();
    try writer.print("{f}\n", .{json.fmt(witness, .{ .whitespace = .indent_2 })});
}

fn buildWitness(perf: PerformanceWitness, manifest: Manifest, past_seq: u32) !BackendPerformanceWitness {
    if (!std.mem.eql(u8, perf.witness_kind, "performance_witness")) return error.UnsupportedWitnessKind;
    if (!perf.performance_closure) return error.PerformanceClosureRequired;
    if (!std.mem.eql(u8, perf.next_action, "collect_backend_performance_witness")) {
        return error.PerformanceWitnessNotReadyForBackendBinding;
    }

    const best = manifest_mod.selectBestBackend(manifest, past_seq);
    if (best.latency_ms == std.math.inf(f32)) return error.NoBackendCostMeasurements;
    const vmfb_path = manifest_mod.selectVmfb(manifest, best.backend, past_seq) orelse return error.MissingVmfbPath;

    const platform = parsePlatform(manifest.deployment.platform);
    const kernel_choice = selectKernelChoice(platform);

    return .{
        .model_name = perf.model_name,
        .lane = perf.lane,
        .route_kind = perf.route_kind,
        .runner = perf.runner,
        .runtime_family = perf.runtime_family,
        .performance_family = perf.performance_family,
        .platform = manifest.deployment.platform,
        .selected_backend = best.backend,
        .selected_latency_ms = best.latency_ms,
        .vmfb_path = vmfb_path,
        .kernel_backend = @tagName(kernel_choice.backend),
        .kernel_reason = kernel_choice.reason,
        .kernel_estimated_speedup = kernel_choice.estimated_speedup,
        .past_seq = past_seq,
        .numerics_known = perf.numerics_known,
        .effects_known = perf.effects_known,
    };
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var performance_path: ?[]const u8 = null;
    var manifest_path: ?[]const u8 = null;
    var witness_out: ?[]const u8 = null;
    var past_seq: u32 = 128;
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
        if (std.mem.eql(u8, arg, "--performance")) {
            i += 1;
            if (i >= args.len) return error.MissingPerformanceWitnessPath;
            performance_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--manifest")) {
            i += 1;
            if (i >= args.len) return error.MissingManifestPath;
            manifest_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, arg, "--past-seq")) {
            i += 1;
            if (i >= args.len) return error.MissingPastSeq;
            past_seq = try std.fmt.parseInt(u32, args[i], 10);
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

    const resolved_perf_path = performance_path orelse return error.MissingPerformanceWitnessPath;
    const resolved_manifest_path = manifest_path orelse return error.MissingManifestPath;

    const perf = try loadPerformanceWitness(alloc, resolved_perf_path);
    const parsed_manifest = try manifest_mod.loadManifest(alloc, resolved_manifest_path);
    defer parsed_manifest.deinit();

    const witness = try buildWitness(perf, parsed_manifest.value, past_seq);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_perf_path);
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
        "backend performance witness emitted\n  perf={s}\n  manifest={s}\n  witness={s}\n  backend={s}\n  latency_ms={d:.3}\n",
        .{
            resolved_perf_path,
            resolved_manifest_path,
            witness_path,
            witness.selected_backend,
            witness.selected_latency_ms,
        },
    );
}

test "buildWitness binds bounded performance to manifest-backed backend choice" {
    const perf = PerformanceWitness{
        .witness_kind = "performance_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .bound_stub_name = "isolated_stream_stub_v1",
        .binding_family = "stream_isolation",
        .runtime_family = "isolated_stream_runtime",
        .performance_family = "bounded_stub_performance",
        .performance_closure = true,
        .sample_count = 7,
        .bytes_touched_per_invocation = 4096,
        .total_bytes_touched = 28672,
        .min_latency_ns = 10,
        .median_latency_ns = 20,
        .max_latency_ns = 30,
        .mean_latency_ns = 20,
        .latency_span_ns = 20,
        .aggregate_checksum = 123,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_backend_performance_witness",
    };

    const entries = [_]Manifest.CostEntry{
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 12.0, .vmfb_path = "cpu_128.vmfb" },
        .{ .backend = "metal", .past_seq = 128, .latency_ms = 8.0, .vmfb_path = "metal_128.vmfb" },
    };
    const manifest = Manifest{
        .deployment = .{ .platform = "apple_silicon" },
        .cost_measurements = &entries,
    };

    const witness = try buildWitness(perf, manifest, 128);
    try std.testing.expectEqualStrings("backend_performance_witness", witness.witness_kind);
    try std.testing.expect(witness.backend_performance_closure);
    try std.testing.expectEqualStrings("metal", witness.selected_backend);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), witness.selected_latency_ms, 0.001);
    try std.testing.expectEqualStrings("metal_128.vmfb", witness.vmfb_path);
    try std.testing.expectEqualStrings("collect_live_backend_execution_witness", witness.next_action);
}

test "buildWitness rejects performance witness not ready for backend binding" {
    const perf = PerformanceWitness{
        .witness_kind = "performance_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .bound_stub_name = "isolated_stream_stub_v1",
        .binding_family = "stream_isolation",
        .runtime_family = "isolated_stream_runtime",
        .performance_family = "bounded_stub_performance",
        .performance_closure = true,
        .sample_count = 7,
        .bytes_touched_per_invocation = 4096,
        .total_bytes_touched = 28672,
        .min_latency_ns = 10,
        .median_latency_ns = 20,
        .max_latency_ns = 30,
        .mean_latency_ns = 20,
        .latency_span_ns = 20,
        .aggregate_checksum = 123,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "some_other_action",
    };

    const manifest = Manifest{};
    try std.testing.expectError(error.PerformanceWitnessNotReadyForBackendBinding, buildWitness(perf, manifest, 128));
}
