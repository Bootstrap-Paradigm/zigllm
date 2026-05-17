// test_ipc_e2e.zig — Real IPC round-trip through echo_custom_op subprocess.
//
// Pre-requisite: `zig build echo-custom-op` has produced zig-out/bin/echo-custom-op.
// This test spawns the subprocess via AdmissionLane, sends a TensorFrame,
// reads the echo'd frame back, and verifies bit-identical round-trip.

const std = @import("std");
const ipc = @import("admission/tensor_ipc.zig");
const admission = @import("admission/custom_op_lane.zig");

fn findEchoBinary(allocator: std.mem.Allocator) !?[]u8 {
    // Prefer installed zig-out/bin/echo-custom-op; fall back to .zig-cache.
    const candidates = [_][]const u8{
        "zig-out/bin/echo-custom-op",
    };
    for (candidates) |p| {
        if (std.fs.cwd().access(p, .{})) {
            return try allocator.dupe(u8, p);
        } else |_| {}
    }
    // Search .zig-cache for the built artifact.
    var cache_dir = std.fs.cwd().openDir(".zig-cache/o", .{ .iterate = true }) catch return null;
    defer cache_dir.close();
    var it = cache_dir.iterate();
    while (try it.next()) |ent| {
        if (ent.kind != .directory) continue;
        var subpath_buf: [512]u8 = undefined;
        const subpath = try std.fmt.bufPrint(&subpath_buf, ".zig-cache/o/{s}/echo-custom-op", .{ent.name});
        if (std.fs.cwd().access(subpath, .{})) {
            return try allocator.dupe(u8, subpath);
        } else |_| {}
    }
    return null;
}

test "IPC e2e: echo_custom_op round-trips a TensorFrame identically" {
    const a = std.testing.allocator;
    const bin_or_null = try findEchoBinary(a);
    const bin = bin_or_null orelse {
        // Skip if binary wasn't built in this cache. `zig build echo-custom-op`
        // from the repo root makes this test active.
        return error.SkipZigTest;
    };
    defer a.free(bin);

    var lane = admission.AdmissionLane.init(a);
    defer lane.deinit();
    try lane.register(.{
        .name = "echo_tensor",
        .executable_path = bin,
    });

    // Build input: a small f32 [2,3] tensor with distinct byte pattern.
    const input_payload = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 };
    const input_frame = ipc.TensorFrame{
        .dtype = .f32,
        .rank = 2,
        .dims = .{ 2, 3, 0, 0, 0, 0 },
        .data = &input_payload,
    };
    var input_buf: [512]u8 = undefined;
    var input_fbs = std.io.fixedBufferStream(&input_buf);
    const written = try ipc.writeFrame(input_frame, input_fbs.writer());
    const input_bytes = input_buf[0..written];

    var output_buf: [512]u8 = undefined;
    const result = try lane.invoke("echo_tensor", input_bytes, &output_buf);
    try std.testing.expectEqual(admission.ExecutionStatus.success, result.status);
    try std.testing.expect(result.output_len >= written);

    // Parse output frame.
    const r = try ipc.readFrame(output_buf[0..result.output_len]);
    try std.testing.expectEqual(input_frame.dtype, r.frame.dtype);
    try std.testing.expectEqual(input_frame.rank, r.frame.rank);
    for (0..input_frame.rank) |i| {
        try std.testing.expectEqual(input_frame.dims[i], r.frame.dims[i]);
    }
    try std.testing.expectEqualSlices(u8, &input_payload, r.frame.data);
}

test "IPC e2e: echo_custom_op handles q4_k blocked frame" {
    const a = std.testing.allocator;
    const bin_or_null = try findEchoBinary(a);
    const bin = bin_or_null orelse return error.SkipZigTest;
    defer a.free(bin);

    var lane = admission.AdmissionLane.init(a);
    defer lane.deinit();
    try lane.register(.{ .name = "echo_blk", .executable_path = bin });

    // Synthetic q4_k payload: 256 bytes representing 4 super-blocks of 64
    // elements × 4 bits + metadata (size is implementation-specific; here
    // we just verify the framing transports arbitrary bytes).
    var payload: [256]u8 = undefined;
    for (&payload, 0..) |*b, i| b.* = @truncate(i);
    const frame = ipc.TensorFrame{
        .dtype = .q4_k,
        .rank = 1,
        .dims = .{ 512, 0, 0, 0, 0, 0 }, // 512 logical elements
        .data = &payload,
    };
    var in_buf: [1024]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&in_buf);
    const n = try ipc.writeFrame(frame, fbs.writer());

    var out_buf: [1024]u8 = undefined;
    const res = try lane.invoke("echo_blk", in_buf[0..n], &out_buf);
    try std.testing.expectEqual(admission.ExecutionStatus.success, res.status);

    const r = try ipc.readFrame(out_buf[0..res.output_len]);
    try std.testing.expectEqual(ipc.IpcDtype.q4_k, r.frame.dtype);
    try std.testing.expectEqualSlices(u8, &payload, r.frame.data);
}
