// tools/echo_custom_op.zig — Reference custom op subprocess.
//
// Standalone binary: reads one TensorFrame from stdin, writes it back on stdout
// (identity op). Used to validate the admission lane's IPC round-trip on real
// tensor data, not just echo byte streams.
//
// Build:   zig build-exe src/tools/echo_custom_op.zig
// Invoke:  admission.AdmissionLane registers with executable_path = <path>.

const std = @import("std");
// tensor_ipc is injected as a module by build.zig (see buildEchoCustomOp).
const ipc = @import("tensor_ipc");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const stdin = std.fs.File{ .handle = std.posix.STDIN_FILENO };
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Read entire stdin as one buffer (expected to contain one or more frames).
    const input = try stdin.readToEndAlloc(allocator, 1 << 24);
    defer allocator.free(input);

    // Parse first frame, echo to stdout.
    const r = ipc.readFrame(input) catch |e| {
        std.debug.print("echo_custom_op: frame parse error {s}\n", .{@errorName(e)});
        std.posix.exit(2);
    };
    const n = try ipc.writeFrame(r.frame, stdout.deprecatedWriter());
    _ = n;
}

// Tests below cover the internal echo logic (doesn't spawn a subprocess).

test "echo_custom_op: writes the frame it reads" {
    var in_buf: [128]u8 = undefined;
    var out_buf: [128]u8 = undefined;
    const frame = ipc.TensorFrame{
        .dtype = .f32,
        .rank = 2,
        .dims = .{ 2, 3, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 24,
    };
    var fbs_in = std.io.fixedBufferStream(&in_buf);
    _ = try ipc.writeFrame(frame, fbs_in.writer());

    // Simulate what main() does: read frame, write it back.
    const r = try ipc.readFrame(fbs_in.getWritten());

    var fbs_out = std.io.fixedBufferStream(&out_buf);
    _ = try ipc.writeFrame(r.frame, fbs_out.writer());

    // Round-trip is byte-identical.
    try std.testing.expectEqualSlices(u8, fbs_in.getWritten(), fbs_out.getWritten());
}
