// test_session_pool_properties.zig — property-based tests for the
// real `SessionPool` defined in src/scheduler/session.zig.
//
// session.zig imports a `c` module for two typedefs (llama_token,
// llama_seq_id). For property tests we link against a minimal stub
// (c_stub_for_session.zig) so we don't need to compile llama.cpp.
// The interface under test is identical to the one serve.zig uses.
//
// Properties:
//   1. Capacity respect: N acquires on a K-slot pool → min(N, K) succeed,
//      the rest return null.
//   2. Release restores: after release(s), a subsequent acquire() succeeds.
//   3. No double-acquire: two sequential acquires without release return
//      DIFFERENT Session pointers.
//   4. Lookup consistency: lookup(id) returns the same pointer that
//      acquire() did, for the lifetime between acquire and release.
//   5. Stress: random sequence of 1000 acquire/release/lookup operations
//      leaves the pool in a valid state (no leaked slots, no double-free,
//      no dangling id).

const std = @import("std");
const session = @import("session");

const SessionPool = session.SessionPool;
const Session = session.Session;
const SessionId = session.SessionId;

const K: u32 = 4; // pool capacity
const TOKENS_PER_SESSION: u32 = 64;

fn propCapacityRespect(allocator: std.mem.Allocator) !void {
    var pool = try SessionPool.init(allocator, K, TOKENS_PER_SESSION);
    defer pool.deinit();

    // K acquires succeed.
    var acquired: [K]*Session = undefined;
    var i: u32 = 0;
    while (i < K) : (i += 1) {
        acquired[i] = pool.acquire() orelse return error.UnexpectedFull;
    }

    // All further acquires must return null until something is released.
    var extra: u32 = 0;
    while (extra < 4) : (extra += 1) {
        try std.testing.expect(pool.acquire() == null);
    }

    // IDs are unique.
    var seen: [K]SessionId = undefined;
    i = 0;
    while (i < K) : (i += 1) seen[i] = acquired[i].id;
    i = 0;
    while (i < K) : (i += 1) {
        var j: u32 = i + 1;
        while (j < K) : (j += 1) {
            try std.testing.expect(seen[i] != seen[j]);
        }
    }
}

fn propReleaseRestores(allocator: std.mem.Allocator) !void {
    var pool = try SessionPool.init(allocator, K, TOKENS_PER_SESSION);
    defer pool.deinit();

    var acquired: [K]*Session = undefined;
    var i: u32 = 0;
    while (i < K) : (i += 1) acquired[i] = pool.acquire().?;

    // Pool is full.
    try std.testing.expect(pool.acquire() == null);

    // Release one, acquire must then succeed.
    pool.release(acquired[1]);
    const s_new = pool.acquire() orelse return error.AcquireAfterReleaseFailed;
    // And the pool is full again.
    try std.testing.expect(pool.acquire() == null);

    // s_new's id must be distinct from any still-held session's id.
    i = 0;
    while (i < K) : (i += 1) {
        if (i == 1) continue;
        try std.testing.expect(s_new.id != acquired[i].id);
    }
}

fn propNoDoubleAcquire(allocator: std.mem.Allocator) !void {
    var pool = try SessionPool.init(allocator, K, TOKENS_PER_SESSION);
    defer pool.deinit();

    const a = pool.acquire() orelse return error.UnexpectedFull;
    const b = pool.acquire() orelse return error.UnexpectedFull;
    try std.testing.expect(a != b);
    try std.testing.expect(a.id != b.id);

    // Their token buffers are also disjoint slices (different start ptrs).
    try std.testing.expect(a.tokens.ptr != b.tokens.ptr);
}

fn propLookupConsistency(allocator: std.mem.Allocator) !void {
    var pool = try SessionPool.init(allocator, K, TOKENS_PER_SESSION);
    defer pool.deinit();

    const s = pool.acquire() orelse return error.UnexpectedFull;
    const id = s.id;

    // Lookup returns the same pointer.
    const looked = pool.lookup(id) orelse return error.LookupMissedLiveSession;
    try std.testing.expectEqual(@as(*Session, s), looked);

    // Unknown id returns null.
    try std.testing.expect(pool.lookup(999_999) == null);

    // After release, the old id no longer resolves.
    pool.release(s);
    try std.testing.expect(pool.lookup(id) == null);
}

const Op = enum { acquire, release, lookup };

fn propStressRandomSequence(allocator: std.mem.Allocator, seed: u64) !void {
    var pool = try SessionPool.init(allocator, K, TOKENS_PER_SESSION);
    defer pool.deinit();

    // Shadow state: ids we believe are currently live.
    var live_ids_buf: [K]SessionId = undefined;
    var live_ptr_buf: [K]*Session = undefined;
    var live_count: u32 = 0;

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    var step: u32 = 0;
    while (step < 1000) : (step += 1) {
        const op: Op = @enumFromInt(rnd.intRangeAtMost(u2, 0, 2));
        switch (op) {
            .acquire => {
                const s_opt = pool.acquire();
                if (live_count < K) {
                    // Pool had a free slot; acquire must have succeeded.
                    const s = s_opt orelse return error.AcquireShouldHaveSucceeded;

                    // id must not collide with any currently-live id.
                    var i: u32 = 0;
                    while (i < live_count) : (i += 1) {
                        try std.testing.expect(live_ids_buf[i] != s.id);
                        try std.testing.expect(live_ptr_buf[i] != s);
                    }
                    live_ids_buf[live_count] = s.id;
                    live_ptr_buf[live_count] = s;
                    live_count += 1;
                } else {
                    // Pool was full; acquire must have failed.
                    try std.testing.expect(s_opt == null);
                }
            },
            .release => {
                if (live_count == 0) continue;
                const victim_idx = rnd.intRangeLessThan(u32, 0, live_count);
                const s = live_ptr_buf[victim_idx];
                const id = live_ids_buf[victim_idx];
                pool.release(s);

                // lookup(id) must now miss.
                try std.testing.expect(pool.lookup(id) == null);

                // Swap-remove.
                live_ptr_buf[victim_idx] = live_ptr_buf[live_count - 1];
                live_ids_buf[victim_idx] = live_ids_buf[live_count - 1];
                live_count -= 1;
            },
            .lookup => {
                if (live_count == 0) {
                    try std.testing.expect(pool.lookup(42) == null);
                    continue;
                }
                const probe_idx = rnd.intRangeLessThan(u32, 0, live_count);
                const want_id = live_ids_buf[probe_idx];
                const want_ptr = live_ptr_buf[probe_idx];
                const got = pool.lookup(want_id) orelse return error.LookupLostLiveSession;
                try std.testing.expectEqual(want_ptr, got);
            },
        }

        // Invariant: never more live sessions than capacity.
        try std.testing.expect(live_count <= K);
        // Invariant: countState(.inactive) + live_count == K.
        const inactive_n = pool.countState(.inactive);
        try std.testing.expectEqual(K, inactive_n + live_count);
    }

    // Drain: release everything the shadow state still owns; the pool
    // must be fully INACTIVE with no leaked slots.
    while (live_count > 0) {
        pool.release(live_ptr_buf[live_count - 1]);
        live_count -= 1;
    }
    try std.testing.expectEqual(K, pool.countState(.inactive));

    // After full drain, we can acquire K fresh sessions again.
    var reacquired: u32 = 0;
    while (reacquired < K) : (reacquired += 1) {
        try std.testing.expect(pool.acquire() != null);
    }
    try std.testing.expect(pool.acquire() == null);
}

// ---------------------------------------------------------------
// Test entry points
// ---------------------------------------------------------------

test "session pool property 1: capacity respect" {
    try propCapacityRespect(std.testing.allocator);
}

test "session pool property 2: release restores" {
    try propReleaseRestores(std.testing.allocator);
}

test "session pool property 3: no double-acquire" {
    try propNoDoubleAcquire(std.testing.allocator);
}

test "session pool property 4: lookup consistency" {
    try propLookupConsistency(std.testing.allocator);
}

test "session pool property 5: stress random sequence (1000 ops)" {
    var seed: u64 = 0;
    while (seed < 4) : (seed += 1) {
        try propStressRandomSequence(std.testing.allocator, 0xA11CE ^ seed);
    }
}

pub fn main() !void {
    const a = std.heap.page_allocator;
    try propCapacityRespect(a);
    try propReleaseRestores(a);
    try propNoDoubleAcquire(a);
    try propLookupConsistency(a);
    try propStressRandomSequence(a, 1);

    const out = std.fs.File.stdout().deprecatedWriter();
    try out.print("session pool: All 5 properties PASS\n", .{});
}
