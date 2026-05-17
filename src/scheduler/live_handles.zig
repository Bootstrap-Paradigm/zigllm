// live_handles.zig — debug-only leak detector for SessionHandle.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis D. Closes the third bug
// class from session_handle.zig's header comment (the follow-up that
// the original landing deferred):
//
//   3. **Missing destroy (leak).** A caller acquires a handle via
//      `Scheduler.acquireSession*` and then forgets `h.destroy()`.
//      The wrapped SessionHandle on the stack goes out of scope; the
//      pool slot never gets released; the seq_id stays "used" until
//      the Scheduler itself tears down. Silent in production — slow
//      resource exhaustion under load.
//
// Design:
//   - Zig has no destructors, so we can't catch the leak at the
//     handle site (RAII-style) the way C++ or Rust would.
//   - Instead, we register every acquire against a Scheduler-owned
//     set, and unregister on destroy. At `Scheduler.deinit` time we
//     assert the set is empty. Any leak crashes the test / dev run
//     with the list of leaked ids.
//
//   - The set is guarded by `std.debug.runtime_safety`. In release
//     builds the struct has no fields, no allocations happen, and
//     every method is a comptime no-op. The compiler strips the
//     field entirely.
//
// Why a separate module (not inlined in scheduler.zig):
//   - scheduler.zig pulls in engine / llama.cpp / batch builder /
//     spill worker. Testing a leak-detector there means linking
//     libllama, which `zig build test-properties` explicitly does
//     not do.
//   - This module is pure Zig + std. Tests live next to it and run
//     with the rest of the property suite.
//
// Concurrency:
//   - Single-threaded by assumption (matches Scheduler contract).
//   - If the scheduler ever goes multi-threaded, acquire/release
//     must be wrapped in the scheduler mutex — same as the pool.

const std = @import("std");

/// Mirrors `session.zig:SessionId`. Kept local to avoid a transitive
/// dependency on the `engine` module (same reason session_handle.zig
/// re-declares it).
pub const SessionId = u64;

/// Debug-only set of currently-live session ids. In release mode the
/// struct is zero-sized and all methods compile to nothing.
pub const LiveHandles = struct {
    const Self = @This();

    // The map is ONLY present under runtime safety. We use
    // `if (std.debug.runtime_safety) Map else void` as a zero-sized
    // placeholder so release builds carry no state.
    const enabled = std.debug.runtime_safety;
    const Map = std.AutoHashMapUnmanaged(SessionId, void);
    const Storage = if (enabled) Map else void;

    storage: Storage = if (enabled) .{} else {},

    /// Record that `id` is now live. Caller guarantees uniqueness;
    /// duplicate registration (same id twice without an intervening
    /// release) is a bug and panics.
    pub fn acquire(self: *Self, alloc: std.mem.Allocator, id: SessionId) !void {
        if (!enabled) return;
        const gop = try self.storage.getOrPut(alloc, id);
        if (gop.found_existing) {
            std.debug.panic(
                "LiveHandles.acquire: id {d} already live (double-acquire)",
                .{id},
            );
        }
        gop.value_ptr.* = {};
    }

    /// Record that `id` is destroyed. No-op on release, and no-op in
    /// debug if the id was never registered (matches `destroySession`
    /// tolerating unknown ids — the pool's own lookup guards that).
    pub fn release(self: *Self, id: SessionId) void {
        if (!enabled) return;
        _ = self.storage.remove(id);
    }

    /// Number of live ids (debug only). Returns 0 in release.
    pub fn count(self: *const Self) u32 {
        if (!enabled) return 0;
        return self.storage.count();
    }

    /// Panic if any ids are still live. Call from `Scheduler.deinit`
    /// AFTER normal cleanup paths have run. On release builds this is
    /// a comptime no-op.
    pub fn assertEmpty(self: *const Self) void {
        if (!enabled) return;
        if (self.storage.count() == 0) return;

        // Build a list of leaked ids for the panic message. Bounded
        // print — scheduler caps at a few thousand sessions, but we
        // cut off at 32 to keep the message readable.
        var buf: [512]u8 = undefined;
        var stream = std.io.fixedBufferStream(&buf);
        const w = stream.writer();
        w.print("leaked session ids:", .{}) catch {};
        var it = self.storage.keyIterator();
        var n: u32 = 0;
        while (it.next()) |k| : (n += 1) {
            if (n == 32) {
                w.print(" ... ({d} total)", .{self.storage.count()}) catch {};
                break;
            }
            w.print(" {d}", .{k.*}) catch {};
        }
        std.debug.panic("LiveHandles.assertEmpty: {s}", .{stream.getWritten()});
    }

    /// Release-time teardown. Frees the hashmap in debug, no-op in
    /// release. Does NOT assert emptiness — callers that want the
    /// leak panic must call `assertEmpty()` first.
    pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
        if (!enabled) return;
        self.storage.deinit(alloc);
    }
};

// ---------------------------------------------------------------
// Tests — pure Zig, no llama / engine / scheduler dependency.
// ---------------------------------------------------------------

const testing = std.testing;

test "empty after init" {
    var lh = LiveHandles{};
    defer lh.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 0), lh.count());
    // assertEmpty must NOT panic.
    lh.assertEmpty();
}

test "acquire then release: count round-trips to zero" {
    var lh = LiveHandles{};
    defer lh.deinit(testing.allocator);

    try lh.acquire(testing.allocator, 1);
    try lh.acquire(testing.allocator, 2);
    try lh.acquire(testing.allocator, 3);
    try testing.expectEqual(@as(u32, if (LiveHandles.enabled) 3 else 0), lh.count());

    lh.release(1);
    lh.release(2);
    lh.release(3);
    try testing.expectEqual(@as(u32, 0), lh.count());
    lh.assertEmpty();
}

test "release of unknown id is a no-op" {
    var lh = LiveHandles{};
    defer lh.deinit(testing.allocator);
    lh.release(999);
    lh.release(0);
    try testing.expectEqual(@as(u32, 0), lh.count());
}

test "acquire-without-release leaves count nonzero in debug (leak signal)" {
    // This test models the exact bug `Scheduler.deinit` is meant to
    // catch: a caller did `acquireSession` but never `destroy`.
    //
    // We can't easily catch `assertEmpty`'s panic from a Zig test on
    // 0.15.2 (no std.testing.expectPanic yet — see
    // https://github.com/ziglang/zig/issues/1356). So we verify the
    // state guard: count() > 0, which is exactly what `assertEmpty`
    // branches on before panicking. Same invariant, no process kill.
    var lh = LiveHandles{};
    defer lh.deinit(testing.allocator);

    try lh.acquire(testing.allocator, 42);
    // Intentional leak — no release.
    if (LiveHandles.enabled) {
        try testing.expectEqual(@as(u32, 1), lh.count());
        // assertEmpty WOULD panic here; we do not call it.
    } else {
        try testing.expectEqual(@as(u32, 0), lh.count());
    }

    // Clean up for the test allocator's leak checker.
    lh.release(42);
    lh.assertEmpty();
}

test "double-acquire panics are gated by enabled flag" {
    // Verifies the symmetric bug: acquire called twice for the same
    // id without a release in between. Same caveat about panic
    // capture — we only exercise the happy-path entry.
    var lh = LiveHandles{};
    defer lh.deinit(testing.allocator);

    try lh.acquire(testing.allocator, 7);
    if (LiveHandles.enabled) {
        try testing.expectEqual(@as(u32, 1), lh.count());
        // A second acquire(7) would panic; we do not trigger it here.
    }
    lh.release(7);
}

test "release build: struct is zero-sized and all ops no-op" {
    // Compile-time check that release builds carry no state. The
    // `enabled` flag is `std.debug.runtime_safety`, which is true in
    // Debug/ReleaseSafe and false in ReleaseFast/ReleaseSmall. Under
    // the test runner we're in Debug, so enabled == true; the check
    // below is a structural assertion that the storage field
    // collapses to void when disabled.
    if (!LiveHandles.enabled) {
        try testing.expectEqual(@as(usize, 0), @sizeOf(LiveHandles));
    } else {
        // Under debug, the map carries at least a few words.
        try testing.expect(@sizeOf(LiveHandles) > 0);
    }
}
