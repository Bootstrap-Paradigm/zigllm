// test_grammar_cache_properties.zig — property-based tests for the
// grammar compile cache.
//
// The real cache lives inside `src/modes/serve.zig` as
// `getOrBuildGrammarSampler` and is tightly coupled to
// `llama_sampler_init_grammar` + its mutex + the HTTP event loop. Testing
// it directly would drag in llama.cpp + sampler state + HTTP plumbing.
//
// Instead, this file defines a MICRO-SIM (`GrammarCacheMicroSim`) that
// mirrors the shape of the real cache's bookkeeping:
//   - 8-slot LRU
//   - FNV-1a hash of the input (grammar) string as the key
//   - hit / miss / eviction counters
//   - active_slots = number of populated entries
//
// Property tests target invariants that MUST hold for any concrete
// implementation:
//   1. Cache monotonicity: hits + misses == #lookups.
//   2. Eviction conservation: active_slots <= 8 at all times.
//   3. LRU ordering: filling 8 + 1 distinct keys evicts the LEAST
//      recently used entry, never an arbitrary one.
//   4. Hash collision resilience: two distinct strings whose FNV-1a
//      collide (mod 8) are distinguished by full-hash compare.
//   5. Re-insert after evict: evicting E then re-requesting E is a
//      fresh miss + re-insert, never a zombie hit.
//
// No HTTP, no model file, no emojis. Pure std.

const std = @import("std");

// ---------------------------------------------------------------
// Micro-sim
// ---------------------------------------------------------------

const CAPACITY: usize = 8;

const Slot = struct {
    /// Full 64-bit FNV-1a hash of the cache key (grammar string).
    full_hash: u64,
    /// Monotonic counter that ticks on every lookup; the slot with the
    /// smallest tick is the LRU candidate.
    last_access: u64,
    /// True if this slot currently holds a live entry.
    populated: bool,
};

const LookupResult = enum { hit, miss_insert, miss_evict_insert };

pub const GrammarCacheMicroSim = struct {
    slots: [CAPACITY]Slot,
    tick: u64,
    total_hits: u64,
    total_misses: u64,
    total_evictions: u64,

    pub fn init() GrammarCacheMicroSim {
        return .{
            .slots = [_]Slot{.{
                .full_hash = 0,
                .last_access = 0,
                .populated = false,
            }} ** CAPACITY,
            .tick = 0,
            .total_hits = 0,
            .total_misses = 0,
            .total_evictions = 0,
        };
    }

    pub fn activeSlots(self: *const GrammarCacheMicroSim) usize {
        var n: usize = 0;
        for (self.slots) |s| if (s.populated) { n += 1; };
        return n;
    }

    /// FNV-1a over the byte slice. Matches the common `hash(grammar_src)`
    /// pattern used in the real cache.
    pub fn hash(bytes: []const u8) u64 {
        var h: u64 = 0xcbf29ce484222325;
        for (bytes) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        return h;
    }

    /// Look up `key`; on miss, insert it (and evict LRU if full).
    /// Returns the classification of what happened.
    pub fn lookupOrInsert(self: *GrammarCacheMicroSim, key: []const u8) LookupResult {
        self.tick +%= 1;
        const h = hash(key);

        // Linear scan by full-hash — this is what the real cache does
        // (the slot index is `h % 8` only as a *starting hint* for open
        // addressing; match is full-hash equality).
        for (&self.slots) |*s| {
            if (s.populated and s.full_hash == h) {
                s.last_access = self.tick;
                self.total_hits += 1;
                return .hit;
            }
        }

        // Miss. Find an empty slot, or evict LRU.
        for (&self.slots) |*s| {
            if (!s.populated) {
                s.full_hash = h;
                s.last_access = self.tick;
                s.populated = true;
                self.total_misses += 1;
                return .miss_insert;
            }
        }

        // All populated — evict the LRU.
        var lru_idx: usize = 0;
        var lru_tick: u64 = self.slots[0].last_access;
        var i: usize = 1;
        while (i < CAPACITY) : (i += 1) {
            if (self.slots[i].last_access < lru_tick) {
                lru_tick = self.slots[i].last_access;
                lru_idx = i;
            }
        }
        self.slots[lru_idx].full_hash = h;
        self.slots[lru_idx].last_access = self.tick;
        // stays populated
        self.total_misses += 1;
        self.total_evictions += 1;
        return .miss_evict_insert;
    }

    /// Probe without touching LRU state. Returns true iff `key` is
    /// currently resident. Used only by tests (no counter updates).
    pub fn contains(self: *const GrammarCacheMicroSim, key: []const u8) bool {
        const h = hash(key);
        for (self.slots) |s| {
            if (s.populated and s.full_hash == h) return true;
        }
        return false;
    }
};

// ---------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------

/// Renders `N<idx>` into `buf`, returning a slice. These strings are
/// distinct by construction so their FNV-1a hashes are (almost surely)
/// also distinct.
fn makeKey(buf: []u8, idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, "grammar_key_{d}", .{idx}) catch unreachable;
}

// ---------------------------------------------------------------
// Property tests
// ---------------------------------------------------------------

/// Property 1: total_hits + total_misses == number of lookups.
fn propMonotonicity(seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    var cache = GrammarCacheMicroSim.init();

    const n_lookups: usize = 200;
    var buf: [64]u8 = undefined;
    var i: usize = 0;
    while (i < n_lookups) : (i += 1) {
        const idx = rnd.intRangeAtMost(usize, 0, 40); // more than CAPACITY → forces evictions
        const key = makeKey(&buf, idx);
        _ = cache.lookupOrInsert(key);
    }

    try std.testing.expectEqual(@as(u64, n_lookups), cache.total_hits + cache.total_misses);
}

/// Property 2: active_slots <= 8 at every step.
fn propEvictionConservation(seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    var cache = GrammarCacheMicroSim.init();

    var buf: [64]u8 = undefined;
    var i: usize = 0;
    while (i < 500) : (i += 1) {
        const idx = rnd.intRangeAtMost(usize, 0, 64);
        const key = makeKey(&buf, idx);
        _ = cache.lookupOrInsert(key);
        try std.testing.expect(cache.activeSlots() <= CAPACITY);
    }
}

/// Property 3: after 8 fills + 1 extra, the LRU entry (the one touched
/// longest ago) is the one evicted — not an arbitrary slot.
fn propLruOrdering() !void {
    var cache = GrammarCacheMicroSim.init();
    var buf: [64]u8 = undefined;

    // Fill all 8 slots. key0 is the LRU after this.
    var i: usize = 0;
    while (i < CAPACITY) : (i += 1) {
        _ = cache.lookupOrInsert(makeKey(&buf, i));
    }
    try std.testing.expectEqual(@as(usize, CAPACITY), cache.activeSlots());
    try std.testing.expectEqual(@as(u64, 0), cache.total_evictions);

    // Touch keys 1..7 so key0 stays the LRU.
    i = 1;
    while (i < CAPACITY) : (i += 1) {
        _ = cache.lookupOrInsert(makeKey(&buf, i));
    }
    // All hits — no evictions yet.
    try std.testing.expectEqual(@as(u64, 0), cache.total_evictions);

    // Insert a fresh key8. key0 must be the victim.
    var k0_buf: [64]u8 = undefined;
    const k0 = makeKey(&k0_buf, 0);
    const k8 = makeKey(&buf, CAPACITY);
    const k0_before = cache.contains(k0);
    try std.testing.expect(k0_before);
    const res = cache.lookupOrInsert(k8);
    try std.testing.expectEqual(LookupResult.miss_evict_insert, res);
    try std.testing.expectEqual(@as(u64, 1), cache.total_evictions);

    // key0 evicted; key8 resident.
    try std.testing.expect(!cache.contains(k0));
    try std.testing.expect(cache.contains(k8));

    // Keys 1..7 survived.
    i = 1;
    while (i < CAPACITY) : (i += 1) {
        var tmp: [64]u8 = undefined;
        try std.testing.expect(cache.contains(makeKey(&tmp, i)));
    }
}

/// Property 4: full-hash compare distinguishes two distinct strings
/// regardless of which slot index they'd land in under `h % 8`.
fn propHashCollisionResilience() !void {
    // Force the scenario explicitly: fill all 8 slots, then the 9th
    // miss must evict — but BEFORE that, a hit on any resident key
    // must match by full-hash, not by slot index.
    var cache = GrammarCacheMicroSim.init();
    var buf: [64]u8 = undefined;

    var i: usize = 0;
    while (i < CAPACITY) : (i += 1) {
        _ = cache.lookupOrInsert(makeKey(&buf, i));
    }

    // The real test: a new string that happens to share the low 3 bits
    // of its FNV-1a with an existing resident must be classified as a
    // miss (different full hash). We construct candidates until we find
    // one.
    const resident_hash = GrammarCacheMicroSim.hash(makeKey(&buf, 3));
    const resident_lo = resident_hash & 0x7;

    var candidate_buf: [64]u8 = undefined;
    var found = false;
    var candidate: []const u8 = &.{};
    var trial: usize = 100;
    while (trial < 100_000) : (trial += 1) {
        const c = std.fmt.bufPrint(&candidate_buf, "collide_probe_{d}", .{trial}) catch unreachable;
        const ch = GrammarCacheMicroSim.hash(c);
        if ((ch & 0x7) == resident_lo and ch != resident_hash) {
            candidate = c;
            found = true;
            break;
        }
    }
    try std.testing.expect(found); // finding one is overwhelmingly likely

    // Lookup of candidate must be a miss (→ evict-insert, since full).
    const before_misses = cache.total_misses;
    const res = cache.lookupOrInsert(candidate);
    try std.testing.expect(res == .miss_evict_insert or res == .miss_insert);
    try std.testing.expectEqual(before_misses + 1, cache.total_misses);
}

/// Property 5: after evicting entry E, a subsequent request for E must
/// be a miss + re-insert. No zombie hit off stale slot data.
fn propReInsertAfterEvict() !void {
    var cache = GrammarCacheMicroSim.init();
    var buf: [64]u8 = undefined;

    // Fill 8 entries. key0 will be LRU.
    var i: usize = 0;
    while (i < CAPACITY) : (i += 1) {
        _ = cache.lookupOrInsert(makeKey(&buf, i));
    }
    // Touch 1..7 so key0 is LRU.
    i = 1;
    while (i < CAPACITY) : (i += 1) {
        _ = cache.lookupOrInsert(makeKey(&buf, i));
    }

    // Evict key0 with key8.
    var k0_buf: [64]u8 = undefined;
    const k0 = makeKey(&k0_buf, 0);
    _ = cache.lookupOrInsert(makeKey(&buf, CAPACITY));
    try std.testing.expect(!cache.contains(k0));

    // Re-request key0. Must be a miss, active_slots still <= CAPACITY,
    // key0 resident again.
    const before_hits = cache.total_hits;
    const before_misses = cache.total_misses;
    const res = cache.lookupOrInsert(k0);
    try std.testing.expect(res == .miss_insert or res == .miss_evict_insert);
    try std.testing.expectEqual(before_hits, cache.total_hits);
    try std.testing.expectEqual(before_misses + 1, cache.total_misses);
    try std.testing.expect(cache.contains(k0));
    try std.testing.expect(cache.activeSlots() <= CAPACITY);
}

// ---------------------------------------------------------------
// Test entry points
// ---------------------------------------------------------------

test "grammar cache property 1: monotonicity (hits + misses == lookups)" {
    var seed: u64 = 0;
    while (seed < 8) : (seed += 1) try propMonotonicity(0xdeadbeef ^ seed);
}

test "grammar cache property 2: eviction conservation (active_slots <= 8)" {
    var seed: u64 = 0;
    while (seed < 8) : (seed += 1) try propEvictionConservation(0xc0ffee ^ seed);
}

test "grammar cache property 3: LRU ordering (oldest evicted, not arbitrary)" {
    try propLruOrdering();
}

test "grammar cache property 4: hash collision resilience (full-hash compare)" {
    try propHashCollisionResilience();
}

test "grammar cache property 5: re-insert after evict (no zombie hit)" {
    try propReInsertAfterEvict();
}

// Pretty summary when this file is run as a standalone test.
// `zig test` already prints pass/fail; this `main` is reached when the
// file is compiled as an executable (the build wires both paths).
pub fn main() !void {
    try propMonotonicity(1);
    try propEvictionConservation(2);
    try propLruOrdering();
    try propHashCollisionResilience();
    try propReInsertAfterEvict();
    const out = std.fs.File.stdout().deprecatedWriter();
    try out.print("grammar cache: All 5 properties PASS\n", .{});
}
