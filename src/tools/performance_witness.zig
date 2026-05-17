const std = @import("std");
const json = std.json;

const RuntimeWitness = struct {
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
    invocation_ok: bool,
    runtime_closure: bool,
    observed_output_tag: []const u8,
    output_checksum: u64,
    bytes_touched: usize,
    latency_ns: u64,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const PerformanceSpec = struct {
    sample_count: usize,
    next_action: []const u8 = "collect_backend_performance_witness",
};

const PerformanceWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "performance_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    bound_stub_name: []const u8,
    binding_family: []const u8,
    runtime_family: []const u8,
    performance_family: []const u8 = "bounded_stub_performance",
    performance_closure: bool = true,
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

const PerformanceObservation = struct {
    sample_count: usize,
    min_latency_ns: u64,
    median_latency_ns: u64,
    max_latency_ns: u64,
    mean_latency_ns: u64,
    latency_span_ns: u64,
    aggregate_checksum: u64,
    total_bytes_touched: usize,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\performance-witness - collect bounded performance evidence from a runtime witness
        \\
        \\Usage:
        \\  performance-witness --runtime <runtime_witness.json> [--witness-out <performance_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Promote runtime closure into bounded performance closure by repeating
        \\  the same stub execution and recording a small latency surface. This is
        \\  still not backend performance closure.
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

fn mix(state: u64, x: u64) u64 {
    var s = state ^ x ^ 0x9e3779b97f4a7c15;
    s *%= 0xff51afd7ed558ccd;
    s ^= s >> 33;
    s *%= 0xc4ceb9fe1a85ec53;
    s ^= s >> 33;
    return s;
}

fn selectPerformanceSpec(runtime_family: []const u8) !PerformanceSpec {
    if (std.mem.eql(u8, runtime_family, "isolated_stream_runtime")) {
        return .{ .sample_count = 7 };
    }
    if (std.mem.eql(u8, runtime_family, "isolated_process_runtime")) {
        return .{ .sample_count = 5 };
    }
    return error.UnknownRuntimeFamily;
}

fn executeBoundedStub(runtime: RuntimeWitness) struct { checksum: u64, latency_ns: u64 } {
    var scratch: [128]u8 = [_]u8{0} ** 128;
    var checksum = mix(
        mix(hashBytes(runtime.model_name), hashBytes(runtime.custom_op_name)),
        hashBytes(runtime.bound_stub_name),
    );
    checksum = mix(checksum, runtime.output_checksum);

    const start = std.time.nanoTimestamp();
    var touched: usize = 0;
    while (touched < runtime.bytes_touched) : (touched += 1) {
        const idx = touched % scratch.len;
        checksum = mix(checksum, @as(u64, touched) ^ hashBytes(runtime.runner));
        scratch[idx] ^=
            @as(u8, @truncate((checksum >> @as(u6, @intCast((touched % 8) * 8))) & 0xff));
        checksum = mix(checksum, @as(u64, scratch[idx]));
    }
    const end = std.time.nanoTimestamp();
    const elapsed_i = end - start;
    const elapsed: u64 = if (elapsed_i <= 0) 1 else @intCast(elapsed_i);

    return .{
        .checksum = checksum,
        .latency_ns = elapsed,
    };
}

fn sortLatencies(values: []u64) void {
    var i: usize = 1;
    while (i < values.len) : (i += 1) {
        const key = values[i];
        var j = i;
        while (j > 0 and values[j - 1] > key) {
            values[j] = values[j - 1];
            j -= 1;
        }
        values[j] = key;
    }
}

fn collectPerformance(runtime: RuntimeWitness) !PerformanceObservation {
    const spec = try selectPerformanceSpec(runtime.runtime_family);
    var latencies_buf: [16]u64 = [_]u64{0} ** 16;
    if (spec.sample_count > latencies_buf.len) return error.SampleCountTooLarge;

    var aggregate_checksum = runtime.output_checksum;
    var total_latency: u128 = 0;

    for (0..spec.sample_count) |idx| {
        const result = executeBoundedStub(runtime);
        latencies_buf[idx] = result.latency_ns;
        total_latency += result.latency_ns;
        aggregate_checksum = mix(aggregate_checksum, result.checksum ^ @as(u64, idx));
    }

    const latencies = latencies_buf[0..spec.sample_count];
    sortLatencies(latencies);
    const min_latency = latencies[0];
    const max_latency = latencies[latencies.len - 1];
    const median_latency = latencies[latencies.len / 2];
    const mean_latency: u64 = @intCast(total_latency / spec.sample_count);

    return .{
        .sample_count = spec.sample_count,
        .min_latency_ns = min_latency,
        .median_latency_ns = median_latency,
        .max_latency_ns = max_latency,
        .mean_latency_ns = mean_latency,
        .latency_span_ns = max_latency - min_latency,
        .aggregate_checksum = aggregate_checksum,
        .total_bytes_touched = runtime.bytes_touched * spec.sample_count,
        .next_action = spec.next_action,
    };
}

fn buildWitness(runtime: RuntimeWitness) !PerformanceWitness {
    if (!std.mem.eql(u8, runtime.witness_kind, "runtime_witness")) {
        return error.UnsupportedWitnessKind;
    }
    if (!runtime.runtime_closure or !runtime.invocation_ok) {
        return error.RuntimeClosureRequired;
    }
    if (!std.mem.eql(u8, runtime.next_action, "collect_isolated_stub_performance_witness")) {
        return error.RuntimeWitnessNotReadyForPerformanceCollection;
    }

    const observation = try collectPerformance(runtime);
    return .{
        .model_name = runtime.model_name,
        .lane = runtime.lane,
        .route_kind = runtime.route_kind,
        .runner = runtime.runner,
        .admitted_mode = runtime.admitted_mode,
        .custom_op_name = runtime.custom_op_name,
        .bound_stub_name = runtime.bound_stub_name,
        .binding_family = runtime.binding_family,
        .runtime_family = runtime.runtime_family,
        .sample_count = observation.sample_count,
        .bytes_touched_per_invocation = runtime.bytes_touched,
        .total_bytes_touched = observation.total_bytes_touched,
        .min_latency_ns = observation.min_latency_ns,
        .median_latency_ns = observation.median_latency_ns,
        .max_latency_ns = observation.max_latency_ns,
        .mean_latency_ns = observation.mean_latency_ns,
        .latency_span_ns = observation.latency_span_ns,
        .aggregate_checksum = observation.aggregate_checksum,
        .numerics_known = runtime.numerics_known,
        .effects_known = runtime.effects_known,
        .next_action = observation.next_action,
    };
}

fn loadRuntimeWitness(alloc: std.mem.Allocator, path: []const u8) !RuntimeWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(RuntimeWitness, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn defaultWitnessPath(alloc: std.mem.Allocator, runtime_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(runtime_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "performance_witness.json" });
}

fn writeWitness(path: []const u8, witness: PerformanceWitness) !void {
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
    var runtime_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--runtime")) {
            i += 1;
            if (i >= args.len) return error.MissingRuntimeWitnessPath;
            runtime_path = args[i];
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

    const resolved_runtime_path = runtime_path orelse return error.MissingRuntimeWitnessPath;
    const runtime_witness = try loadRuntimeWitness(alloc, resolved_runtime_path);
    const witness = try buildWitness(runtime_witness);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_runtime_path);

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
        "performance witness emitted\n  runtime={s}\n  witness={s}\n  samples={d}\n  median_ns={d}\n",
        .{
            resolved_runtime_path,
            witness_path,
            witness.sample_count,
            witness.median_latency_ns,
        },
    );
}

test "buildWitness collects bounded performance closure" {
    const runtime = RuntimeWitness{
        .witness_kind = "runtime_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .bound_stub_name = "isolated_stream_stub_v1",
        .binding_family = "stream_isolation",
        .runtime_family = "isolated_stream_runtime",
        .invocation_ok = true,
        .runtime_closure = true,
        .observed_output_tag = "stream_stub_invocation_ok",
        .output_checksum = 12345,
        .bytes_touched = 4096,
        .latency_ns = 50,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_isolated_stub_performance_witness",
    };

    const witness = try buildWitness(runtime);
    try std.testing.expectEqualStrings("performance_witness", witness.witness_kind);
    try std.testing.expect(witness.performance_closure);
    try std.testing.expectEqualStrings("bounded_stub_performance", witness.performance_family);
    try std.testing.expectEqual(@as(usize, 7), witness.sample_count);
    try std.testing.expectEqualStrings("collect_backend_performance_witness", witness.next_action);
    try std.testing.expect(witness.min_latency_ns > 0);
    try std.testing.expect(witness.min_latency_ns <= witness.median_latency_ns);
    try std.testing.expect(witness.median_latency_ns <= witness.max_latency_ns);
}

test "buildWitness rejects runtime witness not ready for performance collection" {
    const runtime = RuntimeWitness{
        .witness_kind = "runtime_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .bound_stub_name = "isolated_stream_stub_v1",
        .binding_family = "stream_isolation",
        .runtime_family = "isolated_stream_runtime",
        .invocation_ok = true,
        .runtime_closure = true,
        .observed_output_tag = "stream_stub_invocation_ok",
        .output_checksum = 12345,
        .bytes_touched = 4096,
        .latency_ns = 50,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "some_other_action",
    };

    try std.testing.expectError(error.RuntimeWitnessNotReadyForPerformanceCollection, buildWitness(runtime));
}
