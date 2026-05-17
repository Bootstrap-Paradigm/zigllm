const std = @import("std");
const testing = std.testing;
const rl = @import("runtime/request_lease.zig");

fn alignForward(value: usize, comptime alignment: usize) usize {
    return (value + (alignment - 1)) & ~(alignment - 1);
}

test "scratch witness records aligned byte requirements explicitly" {
    var witness: rl.RequestScratchWitness = .{};
    try witness.reserveBytes(1, 3);
    try witness.reserveSlice(u32, 2);
    try witness.reserveBatch(f64, 2);

    const after_bytes = 3;
    const after_u32 = alignForward(after_bytes, @alignOf(u32)) + 2 * @sizeOf(u32);
    const expected = alignForward(after_u32, @alignOf(f64)) + 2 * @sizeOf(f64);

    try testing.expectEqual(expected, witness.required_bytes);
    try testing.expectEqual(@as(usize, @alignOf(f64)), witness.max_alignment);
}

test "scratch lease rejects undersized and misaligned backing" {
    var witness: rl.RequestScratchWitness = .{};
    try witness.reserveSlice(u32, 4);
    try witness.reserveBatch(u64, 2);

    var too_small: [31]u8 align(16) = undefined;
    try testing.expectError(
        error.ScratchTooSmall,
        rl.RequestScratchLease.acquire(witness, too_small[0..]),
    );

    var backing: [64]u8 align(16) = undefined;
    try testing.expectError(
        error.ScratchMisaligned,
        rl.RequestScratchLease.acquire(witness, backing[1..]),
    );
}

test "scratch lease reuses the same typed windows after reset" {
    var witness: rl.RequestScratchWitness = .{};
    try witness.reserveSlice(u16, 3);
    try witness.reserveBatch(u32, 4);
    try witness.reserveSlice(f32, 2);

    var backing: [128]u8 align(16) = undefined;
    var lease = try rl.RequestScratchLease.acquire(witness, backing[0..]);

    const words_1 = try lease.claimSlice(u16, 3);
    var batch_1 = try lease.claimBatch(u32, 4);
    const floats_1 = try lease.claimSlice(f32, 2);

    words_1[0] = 11;
    try batch_1.appendSlice(&.{ 21, 34 });
    floats_1[0] = 1.5;

    const words_ptr = @intFromPtr(words_1.ptr);
    const batch_ptr = @intFromPtr(batch_1.storage.ptr);
    const floats_ptr = @intFromPtr(floats_1.ptr);

    try testing.expectEqual(@as(usize, 0), words_ptr & (@alignOf(u16) - 1));
    try testing.expectEqual(@as(usize, 0), batch_ptr & (@alignOf(u32) - 1));
    try testing.expectEqual(@as(usize, 0), floats_ptr & (@alignOf(f32) - 1));
    try testing.expectEqual(witness.required_bytes, lease.usedBytes());
    try testing.expectEqual(@as(usize, 0), lease.remainingBytes());
    try testing.expectError(error.ScratchTooSmall, lease.claimBytes(1, 1));

    lease.reset();

    const words_2 = try lease.claimSlice(u16, 3);
    var batch_2 = try lease.claimBatch(u32, 4);
    const floats_2 = try lease.claimSlice(f32, 2);

    try testing.expectEqual(words_ptr, @intFromPtr(words_2.ptr));
    try testing.expectEqual(batch_ptr, @intFromPtr(batch_2.storage.ptr));
    try testing.expectEqual(floats_ptr, @intFromPtr(floats_2.ptr));
    try testing.expectEqual(@as(u16, 11), words_2[0]);
    try testing.expectEqual(@as(f32, 1.5), floats_2[0]);

    try batch_2.appendSlice(&.{ 55, 89 });
    try testing.expectEqualSlices(u32, &.{ 55, 89 }, batch_2.written());
}

test "request batch lease is fixed-capacity and allocator-free" {
    try testing.expect(!@hasField(rl.RequestScratchLease, "allocator"));
    try testing.expect(!@hasField(rl.RequestBatchLease(u32), "allocator"));

    var witness: rl.RequestScratchWitness = .{};
    try witness.reserveBatch(u32, 3);

    var backing: [32]u8 align(8) = undefined;
    var lease = try rl.RequestScratchLease.acquire(witness, backing[0..]);
    var batch = try lease.claimBatch(u32, 3);

    try batch.append(7);
    try batch.append(11);
    try batch.appendSlice(&.{13});
    try testing.expectEqual(@as(usize, 3), batch.capacity());
    try testing.expectEqual(@as(usize, 0), batch.remaining());
    try testing.expectEqualSlices(u32, &.{ 7, 11, 13 }, batch.written());
    try testing.expectError(error.BatchCapacityExceeded, batch.append(17));

    batch.reset();
    try testing.expectEqual(@as(usize, 0), batch.written().len);
    try batch.appendSlice(&.{ 19, 23 });
    try testing.expectEqualSlices(u32, &.{ 19, 23 }, batch.written());
}
