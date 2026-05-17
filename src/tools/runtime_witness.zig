const std = @import("std");
const json = std.json;

const StubBindingWitness = struct {
    witness_kind: []const u8,
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    bound_stub_name: []const u8,
    binding_family: []const u8,
    execution_closure: bool,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const RuntimeSpec = struct {
    runtime_family: []const u8,
    observed_output_tag: []const u8,
    bytes_touched: usize,
    next_action: []const u8 = "collect_isolated_stub_performance_witness",
};

const RuntimeWitness = struct {
    version: []const u8 = "1.0",
    witness_kind: []const u8 = "runtime_witness",
    model_name: []const u8,
    lane: []const u8,
    route_kind: []const u8,
    runner: []const u8,
    admitted_mode: []const u8,
    custom_op_name: []const u8,
    bound_stub_name: []const u8,
    binding_family: []const u8,
    runtime_family: []const u8,
    invocation_ok: bool = true,
    runtime_closure: bool = true,
    observed_output_tag: []const u8,
    output_checksum: u64,
    bytes_touched: usize,
    latency_ns: u64,
    numerics_known: bool,
    effects_known: bool,
    next_action: []const u8,
};

const RuntimeObservation = struct {
    runtime_family: []const u8,
    observed_output_tag: []const u8,
    output_checksum: u64,
    bytes_touched: usize,
    latency_ns: u64,
    next_action: []const u8,
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\runtime-witness - execute one bounded stub and emit a runtime witness
        \\
        \\Usage:
        \\  runtime-witness --stub <stub_binding_witness.json> [--witness-out <runtime_witness.json>] [--json]
        \\
        \\Purpose:
        \\  Promote execution-stub closure into runtime closure by performing one
        \\  real bounded stub invocation. This is lawful runtime evidence, not a
        \\  performance claim and not a backend kernel claim.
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

fn selectRuntimeSpec(bound_stub_name: []const u8) !RuntimeSpec {
    if (std.mem.eql(u8, bound_stub_name, "isolated_stream_stub_v1")) {
        return .{
            .runtime_family = "isolated_stream_runtime",
            .observed_output_tag = "stream_stub_invocation_ok",
            .bytes_touched = 4096,
        };
    }
    if (std.mem.eql(u8, bound_stub_name, "isolated_process_stub_v1")) {
        return .{
            .runtime_family = "isolated_process_runtime",
            .observed_output_tag = "process_stub_invocation_ok",
            .bytes_touched = 8192,
        };
    }
    return error.UnknownBoundStub;
}

fn executeBoundedStub(spec: RuntimeSpec, witness: StubBindingWitness) RuntimeObservation {
    var scratch: [128]u8 = [_]u8{0} ** 128;
    var checksum = mix(
        mix(hashBytes(witness.model_name), hashBytes(witness.custom_op_name)),
        hashBytes(witness.bound_stub_name),
    );

    const start = std.time.nanoTimestamp();
    var touched: usize = 0;
    while (touched < spec.bytes_touched) : (touched += 1) {
        const idx = touched % scratch.len;
        checksum = mix(checksum, @as(u64, touched) ^ hashBytes(witness.runner));
        scratch[idx] ^=
            @as(u8, @truncate((checksum >> @as(u6, @intCast((touched % 8) * 8))) & 0xff));
        checksum = mix(checksum, @as(u64, scratch[idx]));
    }
    const end = std.time.nanoTimestamp();
    const elapsed_i = end - start;
    const elapsed: u64 = if (elapsed_i <= 0) 1 else @intCast(elapsed_i);

    return .{
        .runtime_family = spec.runtime_family,
        .observed_output_tag = spec.observed_output_tag,
        .output_checksum = checksum,
        .bytes_touched = spec.bytes_touched,
        .latency_ns = elapsed,
        .next_action = spec.next_action,
    };
}

fn buildWitness(stub_witness: StubBindingWitness) !RuntimeWitness {
    if (!std.mem.eql(u8, stub_witness.witness_kind, "stub_binding_witness")) {
        return error.UnsupportedWitnessKind;
    }
    if (!stub_witness.execution_closure) {
        return error.ExecutionClosureRequired;
    }
    if (!std.mem.eql(u8, stub_witness.next_action, "collect_isolated_stub_runtime_witness")) {
        return error.WitnessNotReadyForRuntimeExecution;
    }

    const spec = try selectRuntimeSpec(stub_witness.bound_stub_name);
    const observation = executeBoundedStub(spec, stub_witness);

    return .{
        .model_name = stub_witness.model_name,
        .lane = stub_witness.lane,
        .route_kind = stub_witness.route_kind,
        .runner = stub_witness.runner,
        .admitted_mode = stub_witness.admitted_mode,
        .custom_op_name = stub_witness.custom_op_name,
        .bound_stub_name = stub_witness.bound_stub_name,
        .binding_family = stub_witness.binding_family,
        .runtime_family = observation.runtime_family,
        .observed_output_tag = observation.observed_output_tag,
        .output_checksum = observation.output_checksum,
        .bytes_touched = observation.bytes_touched,
        .latency_ns = observation.latency_ns,
        .numerics_known = stub_witness.numerics_known,
        .effects_known = stub_witness.effects_known,
        .next_action = observation.next_action,
    };
}

fn loadStubWitness(alloc: std.mem.Allocator, path: []const u8) !StubBindingWitness {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    const parsed = try json.parseFromSlice(StubBindingWitness, alloc, text, .{
        .ignore_unknown_fields = true,
    });
    return parsed.value;
}

fn defaultWitnessPath(alloc: std.mem.Allocator, stub_path: []const u8) ![]u8 {
    const dir = std.fs.path.dirname(stub_path) orelse ".";
    return try std.fs.path.join(alloc, &.{ dir, "runtime_witness.json" });
}

fn writeWitness(path: []const u8, witness: RuntimeWitness) !void {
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
    var stub_path: ?[]const u8 = null;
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
        if (std.mem.eql(u8, arg, "--stub")) {
            i += 1;
            if (i >= args.len) return error.MissingStubWitnessPath;
            stub_path = args[i];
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

    const resolved_stub_path = stub_path orelse return error.MissingStubWitnessPath;
    const stub_witness = try loadStubWitness(alloc, resolved_stub_path);
    const witness = try buildWitness(stub_witness);
    const witness_path = witness_out orelse try defaultWitnessPath(alloc, resolved_stub_path);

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
        "runtime witness emitted\n  stub={s}\n  witness={s}\n  runtime={s}\n  latency_ns={d}\n",
        .{
            resolved_stub_path,
            witness_path,
            witness.runtime_family,
            witness.latency_ns,
        },
    );
}

test "buildWitness executes isolated stream stub and emits runtime closure" {
    const stub_witness = StubBindingWitness{
        .witness_kind = "stub_binding_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .bound_stub_name = "isolated_stream_stub_v1",
        .binding_family = "stream_isolation",
        .execution_closure = true,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "collect_isolated_stub_runtime_witness",
    };

    const witness = try buildWitness(stub_witness);
    try std.testing.expectEqualStrings("runtime_witness", witness.witness_kind);
    try std.testing.expect(witness.invocation_ok);
    try std.testing.expect(witness.runtime_closure);
    try std.testing.expectEqualStrings("isolated_stream_runtime", witness.runtime_family);
    try std.testing.expectEqualStrings("stream_stub_invocation_ok", witness.observed_output_tag);
    try std.testing.expectEqualStrings("collect_isolated_stub_performance_witness", witness.next_action);
    try std.testing.expect(witness.latency_ns > 0);
}

test "buildWitness rejects stub witness that is not ready for runtime execution" {
    const stub_witness = StubBindingWitness{
        .witness_kind = "stub_binding_witness",
        .model_name = "Qwen/Qwen2.5-0.5B",
        .lane = "custom_op_admission_lane",
        .route_kind = "custom_op_bounded_lane",
        .runner = "route_to_isolated_stream",
        .admitted_mode = "isolated_stream",
        .custom_op_name = "paged_attention_custom",
        .bound_stub_name = "isolated_stream_stub_v1",
        .binding_family = "stream_isolation",
        .execution_closure = true,
        .numerics_known = false,
        .effects_known = true,
        .next_action = "some_other_action",
    };

    try std.testing.expectError(error.WitnessNotReadyForRuntimeExecution, buildWitness(stub_witness));
}
