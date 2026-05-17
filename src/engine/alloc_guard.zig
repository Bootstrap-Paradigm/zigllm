// alloc_guard.zig — wrapping allocator that counts every alloc/free/resize.
//
// Used in tests and in debug mode to prove that hot paths (decode loop,
// scheduler tick) do NOT allocate on the Zig side.
//
// Usage:
//   var guard = AllocGuard.init(parent_alloc);
//   const counted = guard.allocator();
//   // ... do setup with counted, allocate scratch buffers ...
//   const base = guard.stats();
//   // ... run hot path, e.g. engine.decodeOne(...) ...
//   const after = guard.stats();
//   try std.testing.expectEqual(base.alloc_count, after.alloc_count);
//   // ↑ asserts no allocations happened in the hot path.

const std = @import("std");

pub const Stats = struct {
    alloc_count: u64 = 0,
    free_count: u64 = 0,
    resize_count: u64 = 0,
    total_bytes_alloc: u64 = 0,
};

pub const AllocGuard = struct {
    parent: std.mem.Allocator,
    counters: Stats = .{},

    pub fn init(parent: std.mem.Allocator) AllocGuard {
        return .{ .parent = parent };
    }

    pub fn allocator(self: *AllocGuard) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    pub fn stats(self: *const AllocGuard) Stats {
        return self.counters;
    }

    pub fn reset(self: *AllocGuard) void {
        self.counters = .{};
    }

    fn allocFn(ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *AllocGuard = @ptrCast(@alignCast(ptr));
        self.counters.alloc_count += 1;
        self.counters.total_bytes_alloc += len;
        return self.parent.vtable.alloc(self.parent.ptr, len, alignment, ret_addr);
    }

    fn resizeFn(ptr: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *AllocGuard = @ptrCast(@alignCast(ptr));
        self.counters.resize_count += 1;
        return self.parent.vtable.resize(self.parent.ptr, buf, alignment, new_len, ret_addr);
    }

    fn remapFn(ptr: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *AllocGuard = @ptrCast(@alignCast(ptr));
        self.counters.resize_count += 1;
        return self.parent.vtable.remap(self.parent.ptr, buf, alignment, new_len, ret_addr);
    }

    fn freeFn(ptr: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *AllocGuard = @ptrCast(@alignCast(ptr));
        self.counters.free_count += 1;
        self.parent.vtable.free(self.parent.ptr, buf, alignment, ret_addr);
    }
};

test "AllocGuard counts allocs and frees" {
    var guard = AllocGuard.init(std.testing.allocator);
    const a = guard.allocator();

    try std.testing.expectEqual(@as(u64, 0), guard.stats().alloc_count);

    const buf = try a.alloc(u8, 64);
    try std.testing.expectEqual(@as(u64, 1), guard.stats().alloc_count);
    try std.testing.expectEqual(@as(u64, 64), guard.stats().total_bytes_alloc);

    const buf2 = try a.alloc(u8, 128);
    try std.testing.expectEqual(@as(u64, 2), guard.stats().alloc_count);

    a.free(buf);
    a.free(buf2);
    try std.testing.expectEqual(@as(u64, 2), guard.stats().free_count);
}

test "AllocGuard reset clears counters" {
    var guard = AllocGuard.init(std.testing.allocator);
    const a = guard.allocator();
    const buf = try a.alloc(u8, 32);
    defer a.free(buf);
    try std.testing.expect(guard.stats().alloc_count > 0);

    guard.reset();
    try std.testing.expectEqual(@as(u64, 0), guard.stats().alloc_count);
}
