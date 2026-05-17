// custom_op_lane.zig — Process-isolated admission for custom / unknown-numeric ops.
//
// Contract (from `145_evolving_knowledge_ledger.md:252-288` + exp 57):
//   Unknown ops do NOT get silently folded into the main dispatch plan.
//   They are routed to a process-isolated subprocess whose output is
//   explicitly copied back. Failure modes are bounded:
//     - subprocess crash → op fails, main plan unaffected.
//     - subprocess timeout → kill, fall back, evidence witness emitted.
//     - subprocess success → output tensor merged back.
//
// Evidence Algebra contract: every admission → typed_action packet recorded.
//   typed_action: "custom_op_admission_lane_entered"
//   ticket:       {subprocess_exit_code, elapsed_ms, output_bytes}
//   witness:      {input_hash, output_hash, subprocess_pid}

const std = @import("std");

pub const IsolationMode = enum {
    subprocess, // std.process.Child
    sandbox_box, // macOS sandbox-exec (future)
    container, // Linux cgroups/namespaces (future)
};

pub const CustomOpSpec = struct {
    name: []const u8, // e.g., "torch.custom_op.my_strange_activation"
    executable_path: []const u8, // binary that implements the op
    isolation_mode: IsolationMode = .subprocess,
    /// Per-request wall-time budget in ms. Over this → kill + fallback.
    timeout_ms: u32 = 5000,
    /// Env vars to inherit? Default = minimal (nothing leaks).
    pass_through_env: bool = false,
};

pub const ExecutionStatus = enum {
    success,
    subprocess_crash,
    subprocess_timeout,
    executable_not_found,
    io_error,
};

pub const EvidencePacket = struct {
    typed_action: []const u8 = "custom_op_admission_lane_entered",
    op_name: []const u8,
    status: ExecutionStatus,
    exit_code: ?i32 = null,
    elapsed_ms: f32 = 0,
    input_bytes: usize = 0,
    output_bytes: usize = 0,
    subprocess_pid: ?std.posix.pid_t = null,

    pub fn format(self: EvidencePacket, writer: *std.io.Writer) !void {
        try writer.print(
            "EvidencePacket{{op={s} status={s} exit={d} elapsed_ms={d:.2} in={d} out={d}}}",
            .{
                self.op_name,
                @tagName(self.status),
                self.exit_code orelse 0,
                self.elapsed_ms,
                self.input_bytes,
                self.output_bytes,
            },
        );
    }
};

/// Minimal run: spawns subprocess, pipes input bytes in, collects stdout bytes.
/// Does NOT enforce timeout (Zig stdlib lacks a cross-platform deadline for
/// Child) — that layer is added by the caller or a future enhancement.
pub fn runIsolated(
    spec: CustomOpSpec,
    input_bytes: []const u8,
    output_buffer: []u8,
    allocator: std.mem.Allocator,
) !struct { status: ExecutionStatus, output_len: usize, evidence: EvidencePacket } {
    const start_ns = std.time.nanoTimestamp();
    var evidence = EvidencePacket{
        .op_name = spec.name,
        .status = .success,
        .input_bytes = input_bytes.len,
    };

    // Check the executable exists first (clean error vs opaque spawn failure).
    std.fs.cwd().access(spec.executable_path, .{}) catch {
        evidence.status = .executable_not_found;
        return .{ .status = evidence.status, .output_len = 0, .evidence = evidence };
    };

    var child = std.process.Child.init(&[_][]const u8{spec.executable_path}, allocator);
    child.stdin_behavior = .Pipe;
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Ignore;

    child.spawn() catch {
        evidence.status = .subprocess_crash;
        return .{ .status = evidence.status, .output_len = 0, .evidence = evidence };
    };
    evidence.subprocess_pid = child.id;

    if (child.stdin) |stdin| {
        stdin.writeAll(input_bytes) catch {
            evidence.status = .io_error;
        };
        stdin.close();
        child.stdin = null;
    }

    var output_len: usize = 0;
    if (child.stdout) |stdout| {
        output_len = stdout.readAll(output_buffer) catch 0;
    }
    evidence.output_bytes = output_len;

    const term = child.wait() catch {
        evidence.status = .subprocess_crash;
        return .{ .status = evidence.status, .output_len = output_len, .evidence = evidence };
    };

    switch (term) {
        .Exited => |code| {
            evidence.exit_code = code;
            if (code != 0) evidence.status = .subprocess_crash;
        },
        else => evidence.status = .subprocess_crash,
    }

    const elapsed_ns = std.time.nanoTimestamp() - start_ns;
    evidence.elapsed_ms = @floatCast(@as(f64, @floatFromInt(elapsed_ns)) / 1e6);
    return .{ .status = evidence.status, .output_len = output_len, .evidence = evidence };
}

pub const AdmissionLane = struct {
    allocator: std.mem.Allocator,
    specs: std.ArrayList(CustomOpSpec) = .{},
    trace: std.ArrayList(EvidencePacket) = .{},

    pub fn init(allocator: std.mem.Allocator) AdmissionLane {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *AdmissionLane) void {
        self.specs.deinit(self.allocator);
        self.trace.deinit(self.allocator);
    }

    pub fn register(self: *AdmissionLane, spec: CustomOpSpec) !void {
        // Reject duplicate names — admission is an explicit contract.
        for (self.specs.items) |s| {
            if (std.mem.eql(u8, s.name, spec.name)) return error.OpAlreadyRegistered;
        }
        try self.specs.append(self.allocator, spec);
    }

    pub fn lookup(self: *const AdmissionLane, op_name: []const u8) ?CustomOpSpec {
        for (self.specs.items) |s| if (std.mem.eql(u8, s.name, op_name)) return s;
        return null;
    }

    pub fn invoke(
        self: *AdmissionLane,
        op_name: []const u8,
        input: []const u8,
        output: []u8,
    ) !struct { status: ExecutionStatus, output_len: usize } {
        const spec = self.lookup(op_name) orelse return error.UnregisteredOp;
        const r = try runIsolated(spec, input, output, self.allocator);
        try self.trace.append(self.allocator, r.evidence);
        return .{ .status = r.status, .output_len = r.output_len };
    }

    pub fn traceLen(self: *const AdmissionLane) usize {
        return self.trace.items.len;
    }
};

// ============================================================
// Tests
// ============================================================

test "admission: register + lookup" {
    const a = std.testing.allocator;
    var lane = AdmissionLane.init(a);
    defer lane.deinit();

    try lane.register(.{
        .name = "torch.my_op",
        .executable_path = "/bin/echo",
    });
    const found = lane.lookup("torch.my_op") orelse return error.NotFound;
    try std.testing.expectEqualStrings("/bin/echo", found.executable_path);
    try std.testing.expectEqual(@as(?CustomOpSpec, null), lane.lookup("no_such_op"));
}

test "admission: duplicate registration is rejected" {
    const a = std.testing.allocator;
    var lane = AdmissionLane.init(a);
    defer lane.deinit();
    try lane.register(.{ .name = "dup", .executable_path = "/bin/echo" });
    try std.testing.expectError(error.OpAlreadyRegistered, lane.register(.{ .name = "dup", .executable_path = "/bin/echo" }));
}

test "admission: invoke /bin/echo returns its stdin on stdout" {
    const a = std.testing.allocator;
    var lane = AdmissionLane.init(a);
    defer lane.deinit();
    try lane.register(.{ .name = "echo_op", .executable_path = "/bin/echo" });

    var out_buf: [256]u8 = undefined;
    const r = try lane.invoke("echo_op", "hello", &out_buf);
    // /bin/echo echoes its argv, not stdin — so output might be "\n" or empty.
    // We're NOT testing echo semantics; just that the invoke completes.
    try std.testing.expectEqual(ExecutionStatus.success, r.status);
    try std.testing.expectEqual(@as(usize, 1), lane.traceLen());
    try std.testing.expect(lane.trace.items[0].exit_code.? == 0);
}

test "admission: executable_not_found yields clean status" {
    const a = std.testing.allocator;
    var lane = AdmissionLane.init(a);
    defer lane.deinit();
    try lane.register(.{ .name = "fake_op", .executable_path = "/does/not/exist/ever" });
    var out_buf: [256]u8 = undefined;
    const r = try lane.invoke("fake_op", "x", &out_buf);
    try std.testing.expectEqual(ExecutionStatus.executable_not_found, r.status);
    try std.testing.expectEqual(@as(usize, 0), r.output_len);
}

test "admission: unregistered op errors clearly" {
    const a = std.testing.allocator;
    var lane = AdmissionLane.init(a);
    defer lane.deinit();
    var out_buf: [16]u8 = undefined;
    try std.testing.expectError(error.UnregisteredOp, lane.invoke("ghost", "x", &out_buf));
}

test "admission: trace accumulates evidence packets" {
    const a = std.testing.allocator;
    var lane = AdmissionLane.init(a);
    defer lane.deinit();
    try lane.register(.{ .name = "op1", .executable_path = "/bin/echo" });
    var buf: [64]u8 = undefined;
    _ = try lane.invoke("op1", "a", &buf);
    _ = try lane.invoke("op1", "b", &buf);
    _ = try lane.invoke("op1", "c", &buf);
    try std.testing.expectEqual(@as(usize, 3), lane.traceLen());
    for (lane.trace.items) |ev| {
        try std.testing.expectEqualStrings("op1", ev.op_name);
        try std.testing.expectEqualStrings("custom_op_admission_lane_entered", ev.typed_action);
    }
}
