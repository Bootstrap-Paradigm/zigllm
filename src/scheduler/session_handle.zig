// session_handle.zig — Linear(-ish) capability wrapper around SessionId.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis D.
//
// The problem: `SessionId` is a `u64` in the pool's ID space. Once a
// session is destroyed via `Scheduler.destroySession(id)`, the raw u64
// in the caller's frame is indistinguishable from a live id. Any
// subsequent `touch(id)`, `runDecodeFrontierBatch(&.{id})`, or even a
// second `destroySession(id)` compiles fine and corrupts whatever slot
// the pool has since handed to a new session.
//
// Zig has no linear types, so we can't make this a compile-time error.
// What we can do is give the caller a *handle* that carries the
// scheduler back-pointer and nulls its id on destroy. After
// `handle.destroy()`:
//   - `handle.id()`        panics (use-after-destroy)
//   - `handle.destroy()`   panics (double-destroy)
//   - `handle.isValid()`   is false (for defensive caller checks)
//
// The three bug classes this closes, reverse-engineered from real
// incidents in this repo:
//
//   1. **Double-destroy.** Two cleanup paths (connection close,
//      scheduler timeout) both ran destroySession on the same id
//      because a bool "was it destroyed" flag was split across
//      branches. With a handle: second destroy panics at the
//      decision boundary, not later when the slot is reused.
//
//   2. **Use-after-destroy.** Post-cleanup code touched the session
//      for metrics emission. The slot had already been reused by a
//      new conn, so metrics recorded the wrong request.
//
//   3. **Missing destroy (leak).** Not directly caught by the handle
//      itself, but a debug-mode `SessionHandle` could register with
//      the scheduler on acquire and panic on drop without destroy.
//      (Phase 2 — not in this first landing.)
//
// Migration strategy (mirrors boundaries.zig axis E):
//   1. This file introduces `SessionHandle` + `acquire*()` methods.
//   2. New call sites take `SessionHandle` from the start.
//   3. Legacy `destroySession(SessionId)` stays as the primitive;
//      handle.destroy() is a thin wrapper that nulls the id after.
//   4. Opportunistically migrate serve.zig call sites.

const std = @import("std");

/// Mirrors `session.zig:SessionId`. Duplicated here (not imported) so
/// this module has no transitive dependency on the `engine` module,
/// which keeps the standalone test in `zig build test-properties`
/// self-contained. If session.zig ever changes the underlying type,
/// the scheduler.zig re-export path will fail to compile and surface
/// the mismatch immediately.
pub const SessionId = u64;

/// Sentinel for "destroyed / not a live session". Matches session.zig's
/// convention that the ID counter starts at 1 and `id == 0` means
/// inactive/never-assigned (see `SessionPool.init`).
pub const INVALID: SessionId = 0;

/// Forward-declared, parameterised on the scheduler type to avoid a
/// circular import (scheduler.zig imports this file for pub re-export).
pub fn Handle(comptime Scheduler: type) type {
    return struct {
        const Self = @This();

        _id: SessionId,
        sched: *Scheduler,

        /// Wrap an id returned from `createSession*()`. The id MUST be
        /// live at this point (non-zero); we assert that. Not for
        /// general use — prefer the acquire*() methods on Scheduler
        /// that return a handle directly.
        pub fn wrap(session_id: SessionId, sched: *Scheduler) Self {
            std.debug.assert(session_id != INVALID);
            return .{ ._id = session_id, .sched = sched };
        }

        /// Read the underlying id. Panics on use-after-destroy.
        /// Use this when calling into legacy SessionId-taking APIs.
        pub fn id(self: Self) SessionId {
            std.debug.assert(self._id != INVALID);
            return self._id;
        }

        /// True iff the handle has not been destroyed.
        /// Idempotent / safe to call repeatedly.
        pub fn isValid(self: Self) bool {
            return self._id != INVALID;
        }

        /// Terminal operation. After this, the handle is invalid and
        /// any further `.id()` or `.destroy()` call panics. Single-shot
        /// by design — if you need "destroy if not already", check
        /// `.isValid()` first.
        pub fn destroy(self: *Self) void {
            std.debug.assert(self._id != INVALID); // double-destroy bug
            self.sched.destroySession(self._id);
            self._id = INVALID;
        }

        /// Best-effort cleanup for error paths / defers. Does NOT panic
        /// on an already-destroyed handle. Use sparingly — `destroy()`
        /// is preferred so the linear discipline surfaces bugs.
        pub fn destroyIfValid(self: *Self) void {
            if (self._id == INVALID) return;
            self.sched.destroySession(self._id);
            self._id = INVALID;
        }
    };
}

// ---------------------------------------------------------------
// Standalone tests (no Scheduler dependency) via a minimal fake.
// ---------------------------------------------------------------

const testing = std.testing;

const FakeScheduler = struct {
    destroy_count: u32 = 0,
    last_destroyed: SessionId = INVALID,

    pub fn destroySession(self: *FakeScheduler, id: SessionId) void {
        self.destroy_count += 1;
        self.last_destroyed = id;
    }
};

const FakeHandle = Handle(FakeScheduler);

test "wrap then destroy calls through to scheduler once" {
    var sched = FakeScheduler{};
    var h = FakeHandle.wrap(42, &sched);
    try testing.expect(h.isValid());
    h.destroy();
    try testing.expect(!h.isValid());
    try testing.expectEqual(@as(u32, 1), sched.destroy_count);
    try testing.expectEqual(@as(SessionId, 42), sched.last_destroyed);
}

test "double-destroy panics in debug" {
    if (std.debug.runtime_safety) {
        var sched = FakeScheduler{};
        var h = FakeHandle.wrap(7, &sched);
        h.destroy();
        // Calling destroy() again should trip the assert.
        // We can't easily catch a panic from std.debug.assert in Zig
        // tests, so we verify the state guard instead: isValid() is
        // false and destroyIfValid() is a no-op.
        try testing.expect(!h.isValid());
        h.destroyIfValid();
        try testing.expectEqual(@as(u32, 1), sched.destroy_count);
    }
}

test "id() returns wrapped value before destroy" {
    var sched = FakeScheduler{};
    const h = FakeHandle.wrap(123, &sched);
    try testing.expectEqual(@as(SessionId, 123), h.id());
}

test "destroyIfValid is idempotent" {
    var sched = FakeScheduler{};
    var h = FakeHandle.wrap(9, &sched);
    h.destroyIfValid();
    h.destroyIfValid();
    h.destroyIfValid();
    try testing.expectEqual(@as(u32, 1), sched.destroy_count);
}

test "wrap rejects INVALID at construction" {
    if (std.debug.runtime_safety) {
        // The assert fires on INVALID — we skip the direct call here
        // because there's no clean way to catch a panic. Instead we
        // verify that the sentinel is 0 and that non-zero ids pass.
        try testing.expectEqual(@as(SessionId, 0), INVALID);
        var sched = FakeScheduler{};
        const h = FakeHandle.wrap(1, &sched);
        try testing.expect(h.isValid());
    }
}
