// concurrency_gate_prop_test.zig — property-based stress tests for the
// `ConcurrencyGate` primitive in `embed_lifecycle_spec.zig`.
//
// Scope:
//
//   `ConcurrencyGate` is a plain counted semaphore (mutex + condvar) with a
//   monotonic token, a debug-assert against double-release, and a `close()`
//   that wakes every waiter with `error.GateClosed`. The existing coverage in
//   `embed_lifecycle_spec.zig` has ~3 single-threaded cases. This file adds
//   property + concurrency torture on top of that, driven by real OS threads.
//
// Design principles (kept deterministic despite scheduler non-determinism):
//
//   1. Every multi-thread test carries its own wall-clock watchdog that
//      fails the test via a sticky atomic flag (and prints a diagnostic).
//      The watchdog also calls `gate.close()` as a last-resort unblocker so
//      we never leave threads hanging past the join.
//   2. Assertions about ordering are statistical ("no starvation — all K
//      waiters eventually resume"), never strict ("waiter #3 resumes before
//      #4"), because condvar semantics give no such guarantee.
//   3. `testing.allocator` is used so any leak from test plumbing fails.
//
// What each test proves is documented inline above the `test` block.

const std = @import("std");
const testing = std.testing;

const embed_spec = @import("embed_lifecycle_spec");
const ConcurrencyGate = embed_spec.ConcurrencyGate;
const ConcurrencyPermit = embed_spec.ConcurrencyPermit;

// ---------------------------------------------------------------------------
// Test helpers.
// ---------------------------------------------------------------------------

/// Watchdog wraps a timeout-bounded block: if the block doesn't call `done()`
/// before the deadline, the watchdog sets `failed = true` AND calls
/// `gate.close()` so any blocked thread unblocks with `error.GateClosed`.
///
/// Pattern:
///     var wd = Watchdog.start(&gate, 2 * std.time.ns_per_s);
///     defer wd.join();
///     ... do work ...
///     wd.done();
///
/// After `wd.join()`, read `wd.firedFailure()` to decide whether to fail.
const Watchdog = struct {
    gate: *ConcurrencyGate,
    deadline_ns: u64,
    done_ev: std.Thread.ResetEvent = .{},
    failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    fn start(gate: *ConcurrencyGate, timeout_ns: u64) Watchdog {
        return .{ .gate = gate, .deadline_ns = timeout_ns };
    }

    fn spawn(self: *Watchdog) !void {
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn run(self: *Watchdog) void {
        self.done_ev.timedWait(self.deadline_ns) catch {
            // Timeout — force close + flag failure.
            self.failed.store(true, .release);
            self.gate.close();
        };
    }

    fn done(self: *Watchdog) void {
        self.done_ev.set();
    }

    fn join(self: *Watchdog) void {
        if (self.thread) |t| {
            // If nobody called done(), set it now so watchdog thread joins.
            // (Caller decides success/fail via firedFailure.)
            self.done_ev.set();
            t.join();
            self.thread = null;
        }
    }

    fn firedFailure(self: *Watchdog) bool {
        return self.failed.load(.acquire);
    }
};

// ---------------------------------------------------------------------------
// 1. INVARIANT: in_flight never exceeds max_concurrent.
//
// 32 threads hammer acquire/release. Each thread, on successful acquire,
// atomically bumps an observed `in_flight` counter and tracks the maximum.
// At join, observed_max <= max_concurrent.
// ---------------------------------------------------------------------------

test "prop: in_flight <= max_concurrent under 32-thread race" {
    var gate = ConcurrencyGate.init(4);
    defer gate.close();

    var wd = Watchdog.start(&gate, 5 * std.time.ns_per_s);
    try wd.spawn();
    defer wd.join();

    const N_THREADS = 32;
    const OPS_PER_THREAD = 500;

    const Ctx = struct {
        gate: *ConcurrencyGate,
        observed_live: std.atomic.Value(u32),
        observed_max: std.atomic.Value(u32),
        fn worker(self: *@This()) void {
            var i: usize = 0;
            while (i < OPS_PER_THREAD) : (i += 1) {
                const p = self.gate.acquire() catch return;
                const live = self.observed_live.fetchAdd(1, .acq_rel) + 1;
                // Update observed_max if larger.
                var cur = self.observed_max.load(.acquire);
                while (live > cur) {
                    const res = self.observed_max.cmpxchgWeak(cur, live, .acq_rel, .acquire);
                    if (res == null) break;
                    cur = res.?;
                }
                // Tiny "work" — keep permit held briefly so contention is real.
                std.Thread.sleep(std.time.ns_per_us * 5);
                _ = self.observed_live.fetchSub(1, .acq_rel);
                self.gate.release(p);
            }
        }
    };
    var ctx = Ctx{
        .gate = &gate,
        .observed_live = std.atomic.Value(u32).init(0),
        .observed_max = std.atomic.Value(u32).init(0),
    };

    var threads: [N_THREADS]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Ctx.worker, .{&ctx});
    }
    for (threads) |t| t.join();
    wd.done();

    try testing.expect(!wd.firedFailure());
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
    try testing.expect(ctx.observed_max.load(.acquire) <= 4);
    // Sanity: we actually reached the cap at some point (else the test is vacuous).
    try testing.expect(ctx.observed_max.load(.acquire) >= 2);
}

// ---------------------------------------------------------------------------
// 2. INVARIANT: total acquires = total releases.
//
// Each thread acquires, sleeps a random small duration, releases. At the end
// gate.inFlight() must be 0 AND the total acquire counter must match the
// total release counter.
// ---------------------------------------------------------------------------

test "prop: total acquires == total releases after barrier" {
    var gate = ConcurrencyGate.init(8);
    defer gate.close();

    var wd = Watchdog.start(&gate, 5 * std.time.ns_per_s);
    try wd.spawn();
    defer wd.join();

    const N_THREADS = 24;
    const OPS_PER_THREAD = 200;

    const Ctx = struct {
        gate: *ConcurrencyGate,
        acquires: std.atomic.Value(u64),
        releases: std.atomic.Value(u64),
        fn worker(self: *@This(), seed: u64) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var i: usize = 0;
            while (i < OPS_PER_THREAD) : (i += 1) {
                const p = self.gate.acquire() catch return;
                _ = self.acquires.fetchAdd(1, .acq_rel);
                const jitter = rnd.intRangeAtMost(u64, 0, 100);
                std.Thread.sleep(jitter * std.time.ns_per_us / 10);
                self.gate.release(p);
                _ = self.releases.fetchAdd(1, .acq_rel);
            }
        }
    };
    var ctx = Ctx{
        .gate = &gate,
        .acquires = std.atomic.Value(u64).init(0),
        .releases = std.atomic.Value(u64).init(0),
    };

    var threads: [N_THREADS]std.Thread = undefined;
    for (&threads, 0..) |*t, idx| {
        t.* = try std.Thread.spawn(.{}, Ctx.worker, .{ &ctx, 0xBEEF0001 + idx });
    }
    for (threads) |t| t.join();
    wd.done();

    try testing.expect(!wd.firedFailure());
    try testing.expectEqual(
        ctx.acquires.load(.acquire),
        ctx.releases.load(.acquire),
    );
    try testing.expectEqual(@as(u64, N_THREADS * OPS_PER_THREAD), ctx.acquires.load(.acquire));
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}

// ---------------------------------------------------------------------------
// 3. INVARIANT: close() wakes ALL waiters deterministically with GateClosed.
//
// Gate capacity = 1. Main thread acquires the one slot, then spawns K
// waiters who all block in acquire(). Main calls close(); every waiter
// must return `error.GateClosed` within the watchdog timeout.
// ---------------------------------------------------------------------------

test "prop: close() wakes all waiters with error.GateClosed" {
    var gate = ConcurrencyGate.init(1);

    const K_WAITERS = 12;

    const Ctx = struct {
        gate: *ConcurrencyGate,
        woke_closed: std.atomic.Value(u32),
        woke_other: std.atomic.Value(u32),
        ready: std.atomic.Value(u32),
        fn waiter(self: *@This()) void {
            _ = self.ready.fetchAdd(1, .acq_rel);
            const got = self.gate.acquire();
            if (got == error.GateClosed) {
                _ = self.woke_closed.fetchAdd(1, .acq_rel);
            } else {
                _ = self.woke_other.fetchAdd(1, .acq_rel);
                if (got) |p| self.gate.release(p) else |_| {}
            }
        }
    };
    var ctx = Ctx{
        .gate = &gate,
        .woke_closed = std.atomic.Value(u32).init(0),
        .woke_other = std.atomic.Value(u32).init(0),
        .ready = std.atomic.Value(u32).init(0),
    };

    // Fill the single slot so every subsequent acquire will block.
    const held = try gate.acquire();

    // Watchdog — if close() doesn't wake everyone within 2 s we fail.
    var wd = Watchdog.start(&gate, 2 * std.time.ns_per_s);
    try wd.spawn();
    defer wd.join();

    var threads: [K_WAITERS]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Ctx.waiter, .{&ctx});

    // Wait until every waiter has at least entered the worker function.
    // (We can't observe "blocked in condvar" portably; this is close enough
    // that at least several of them are genuinely blocked when we close.)
    while (ctx.ready.load(.acquire) < K_WAITERS) std.Thread.sleep(std.time.ns_per_ms);
    // Extra 10 ms so they can actually reach the condvar wait.
    std.Thread.sleep(10 * std.time.ns_per_ms);

    gate.close();

    for (threads) |t| t.join();
    wd.done();

    try testing.expect(!wd.firedFailure());
    // Every waiter must have received GateClosed (because the permit was
    // not released until after close — so nobody could've successfully
    // acquired through the wake path).
    try testing.expectEqual(@as(u32, K_WAITERS), ctx.woke_closed.load(.acquire));
    try testing.expectEqual(@as(u32, 0), ctx.woke_other.load(.acquire));

    // Release the originally-held permit so inFlight drops back to 0
    // (release works post-close by design — only acquire is refused).
    gate.release(held);
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}

// ---------------------------------------------------------------------------
// 4. INVARIANT: sentinel-permit release is a no-op.
//
// `ConcurrencyPermit{ .token = 0 }` is the sentinel "never acquired" value.
// Calling `release` on it must NOT decrement in_flight. (Double-release of
// a real permit is a debug assert we don't try to trigger here since
// `std.testing.expectPanic` doesn't exist cleanly in Zig 0.15.)
// ---------------------------------------------------------------------------

test "prop: releasing sentinel permit (token=0) is a no-op" {
    var gate = ConcurrencyGate.init(2);
    defer gate.close();

    const sentinel = ConcurrencyPermit{ .token = 0 };
    // Safe on a freshly-created gate.
    gate.release(sentinel);
    try testing.expectEqual(@as(u32, 0), gate.inFlight());

    // Still no-op after some real activity, with real permits held.
    const p1 = try gate.acquire();
    const p2 = try gate.acquire();
    try testing.expectEqual(@as(u32, 2), gate.inFlight());

    gate.release(sentinel);
    try testing.expectEqual(@as(u32, 2), gate.inFlight()); // unchanged

    gate.release(p1);
    gate.release(p2);
    try testing.expectEqual(@as(u32, 0), gate.inFlight());

    // And after drain, repeated sentinel release still safe.
    gate.release(sentinel);
    gate.release(sentinel);
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}

// ---------------------------------------------------------------------------
// 5. INVARIANT: tokens issued by acquire/tryAcquire are strictly increasing.
//
// 100 sequential acquires -> strict monotone. No duplicates, no resets.
// Also verified across the mixed acquire/tryAcquire API surface.
// ---------------------------------------------------------------------------

test "prop: token monotonicity across 100 sequential acquires" {
    var gate = ConcurrencyGate.init(50);
    defer gate.close();

    var prev_token: u64 = 0;
    var permits: [100]ConcurrencyPermit = undefined;

    var i: usize = 0;
    while (i < 100) : (i += 1) {
        const p = if (i % 3 == 0)
            (try gate.tryAcquire()).?
        else
            try gate.acquire();
        try testing.expect(p.token > prev_token);
        prev_token = p.token;
        permits[i] = p;
        // Drain half-way so we can keep acquiring under capacity-50.
        if (i == 49) for (permits[0..50]) |q| gate.release(q);
    }
    // Release the rest (indices 50..99).
    for (permits[50..]) |q| gate.release(q);
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}

// ---------------------------------------------------------------------------
// 6. INVARIANT: no starvation — all N waiters eventually resume when we
// release N times.
//
// NOT strict FIFO (condvar offers no such guarantee). We only assert
// liveness: every waiter makes forward progress within the watchdog.
// ---------------------------------------------------------------------------

test "prop: no starvation — N waiters all resume after N releases" {
    var gate = ConcurrencyGate.init(1);
    defer gate.close();

    const K_WAITERS = 10;
    const Ctx = struct {
        gate: *ConcurrencyGate,
        resumed: std.atomic.Value(u32),
        fn worker(self: *@This()) void {
            const p = self.gate.acquire() catch return;
            // Mark that we successfully acquired.
            _ = self.resumed.fetchAdd(1, .acq_rel);
            // Hold very briefly, then release so the next waiter resumes.
            std.Thread.sleep(std.time.ns_per_us * 50);
            self.gate.release(p);
        }
    };
    var ctx = Ctx{ .gate = &gate, .resumed = std.atomic.Value(u32).init(0) };

    // Take the one slot so every subsequent acquire blocks.
    const held = try gate.acquire();

    var wd = Watchdog.start(&gate, 3 * std.time.ns_per_s);
    try wd.spawn();
    defer wd.join();

    var threads: [K_WAITERS]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Ctx.worker, .{&ctx});

    // Give waiters a chance to block.
    std.Thread.sleep(10 * std.time.ns_per_ms);
    // Now release the permit — the N waiters will drain through one-at-a-time.
    gate.release(held);

    for (threads) |t| t.join();
    wd.done();

    try testing.expect(!wd.firedFailure());
    try testing.expectEqual(@as(u32, K_WAITERS), ctx.resumed.load(.acquire));
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}

// ---------------------------------------------------------------------------
// 7. STRESS: 100 threads × 1000 mixed ops, no deadlock, end state clean.
//
// Each thread mixes acquire (blocking) / tryAcquire (non-blocking, skip on
// null) / release. Assert: completes within watchdog; inFlight ends at 0;
// acquire counter == release counter.
// ---------------------------------------------------------------------------

test "stress: 100 threads × 1000 mixed ops" {
    var gate = ConcurrencyGate.init(16);
    defer gate.close();

    var wd = Watchdog.start(&gate, 20 * std.time.ns_per_s);
    try wd.spawn();
    defer wd.join();

    const N_THREADS = 100;
    const OPS_PER_THREAD = 1000;

    const Ctx = struct {
        gate: *ConcurrencyGate,
        acquires: std.atomic.Value(u64),
        releases: std.atomic.Value(u64),
        try_nulls: std.atomic.Value(u64),
        fn worker(self: *@This(), seed: u64) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var i: usize = 0;
            while (i < OPS_PER_THREAD) : (i += 1) {
                const choice = rnd.intRangeLessThan(u32, 0, 3);
                if (choice == 0) {
                    // Non-blocking — may get null, that's fine.
                    const got = self.gate.tryAcquire() catch return;
                    if (got) |p| {
                        _ = self.acquires.fetchAdd(1, .acq_rel);
                        self.gate.release(p);
                        _ = self.releases.fetchAdd(1, .acq_rel);
                    } else {
                        _ = self.try_nulls.fetchAdd(1, .acq_rel);
                    }
                } else {
                    const p = self.gate.acquire() catch return;
                    _ = self.acquires.fetchAdd(1, .acq_rel);
                    self.gate.release(p);
                    _ = self.releases.fetchAdd(1, .acq_rel);
                }
            }
        }
    };
    var ctx = Ctx{
        .gate = &gate,
        .acquires = std.atomic.Value(u64).init(0),
        .releases = std.atomic.Value(u64).init(0),
        .try_nulls = std.atomic.Value(u64).init(0),
    };

    var threads: [N_THREADS]std.Thread = undefined;
    for (&threads, 0..) |*t, idx| {
        t.* = try std.Thread.spawn(.{}, Ctx.worker, .{ &ctx, 0xCAFE0000 + idx });
    }
    for (threads) |t| t.join();
    wd.done();

    try testing.expect(!wd.firedFailure());
    try testing.expectEqual(ctx.acquires.load(.acquire), ctx.releases.load(.acquire));
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
    // At this scale we expect SOME tryAcquire hits (contention is real).
    // Don't hard-assert; just sanity that the whole thing completed.
}

// ---------------------------------------------------------------------------
// 8. CORNER: zero-capacity gate.
//
// Current implementation treats `max_concurrent = 0` as "always full":
//   - acquire() blocks forever (no one can ever release — there's no one to
//     release, so it deadlocks unless closed).
//   - tryAcquire() always returns null.
//   - close() wakes everyone with GateClosed.
//
// We document that init(0) is effectively a misuse — this test pins the
// current observed behaviour so a future change is noticed.
// ---------------------------------------------------------------------------

test "corner: zero-capacity — tryAcquire is always null, close wakes acquire" {
    var gate = ConcurrencyGate.init(0);

    // Non-blocking path: always null, never succeeds.
    for (0..10) |_| {
        const got = try gate.tryAcquire();
        try testing.expect(got == null);
    }
    try testing.expectEqual(@as(u32, 0), gate.inFlight());

    // Blocking path: must be rescued by close(). Spawn one blocked acquirer,
    // then close — assert it returns GateClosed within watchdog.
    const Ctx = struct {
        gate: *ConcurrencyGate,
        got_closed: std.atomic.Value(bool),
        fn runner(self: *@This()) void {
            const r = self.gate.acquire();
            if (r == error.GateClosed) {
                self.got_closed.store(true, .release);
            } else if (r) |p| self.gate.release(p) else |_| {}
        }
    };
    var ctx = Ctx{ .gate = &gate, .got_closed = std.atomic.Value(bool).init(false) };

    var wd = Watchdog.start(&gate, 2 * std.time.ns_per_s);
    try wd.spawn();
    defer wd.join();

    const th = try std.Thread.spawn(.{}, Ctx.runner, .{&ctx});
    std.Thread.sleep(10 * std.time.ns_per_ms);
    gate.close();
    th.join();
    wd.done();

    try testing.expect(!wd.firedFailure());
    try testing.expect(ctx.got_closed.load(.acquire));
    // After close — tryAcquire now errors instead of returning null (see test 10).
}

// ---------------------------------------------------------------------------
// 9. CORNER: acquire() after close() returns GateClosed immediately.
//
// No deadlock even when the gate never had any waiters. Fast path.
// ---------------------------------------------------------------------------

test "corner: acquire() after close() returns error.GateClosed immediately" {
    var gate = ConcurrencyGate.init(4);
    gate.close();

    const start = std.time.nanoTimestamp();
    try testing.expectError(error.GateClosed, gate.acquire());
    const elapsed = std.time.nanoTimestamp() - start;
    // Should return nearly instantly — give generous 100 ms budget
    // (macOS CI schedulers can be slow).
    try testing.expect(elapsed < @as(i128, 100 * std.time.ns_per_ms));
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}

// ---------------------------------------------------------------------------
// 10. CORNER: tryAcquire() after close() returns GateClosed (not null).
//
// Disambiguates "gate is full" (null) from "gate is closed" (error).
// Important for shutdown paths that want to distinguish backpressure from
// termination.
// ---------------------------------------------------------------------------

test "corner: tryAcquire() after close() returns error.GateClosed (not null)" {
    var gate = ConcurrencyGate.init(4);
    // Verify tryAcquire returns permits pre-close.
    const p = (try gate.tryAcquire()).?;
    gate.release(p);

    gate.close();

    // Post-close: error, not null.
    const res = gate.tryAcquire();
    try testing.expectError(error.GateClosed, res);
    try testing.expectEqual(@as(u32, 0), gate.inFlight());
}
