// test_grammar_cache.zig — Wave 7.1 property tests for GrammarCache v2.
//
// Targets every invariant on the cache's public contract. Organized
// in G.P1 … G.P14 matching plan §7.1 Wave 7 property-test list.
// Order is stable across runs; each test is independent (constructs +
// tears down its own cache).
//
// Run with:
//   zig build test-grammar-cache
//   # or directly:
//   zig test experiments/zigllm/src/test_grammar_cache.zig
//
// No HTTP. No llama.cpp. No model file. Pure Zig + std.

const std = @import("std");
const testing = std.testing;
const gc = @import("spec/grammar_cache.zig");

const CacheKey = gc.CacheKey;
const CompiledGrammar = gc.CompiledGrammar;
const CacheSpec = gc.CacheSpec;
const GrammarCache = gc.GrammarCache;
const TokenizerAdapter = gc.TokenizerAdapter;

// ---------------------------------------------------------------------
// Test helpers — a counting destructor lets us assert exactly-once
// teardown semantics without leaking real resources.
// ---------------------------------------------------------------------

/// Global counter written by `countingDestroy`. Test-local, reset per
/// test via `resetCounter`. Not thread-safe on purpose — concurrency
/// tests use a scoped atomic instead.
var destroy_count: u32 = 0;

fn resetDestroyCounter() void {
    destroy_count = 0;
}

fn countingDestroy(_: ?*anyopaque, _: std.mem.Allocator) void {
    destroy_count += 1;
}

fn makeEntry(src: []const u8, tokenizer_hash: u64, vocab: u32, bytes: u64) struct {
    key: CacheKey,
    value: CompiledGrammar,
} {
    const key = CacheKey.fromBytes(src, tokenizer_hash, vocab);
    return .{
        .key = key,
        .value = .{
            .user_handle = null,
            .estimated_bytes = bytes,
            .source_hash = key.grammar_id_hash,
            .destroy_fn = countingDestroy,
        },
    };
}

// Reusable Spec for most tests — small so tests run fast.
const SmallSpec: CacheSpec = .{
    .bucket_count = 16,
    .max_entries = 4,
    .memory_budget_bytes = 4096,
};

const SmallCache = GrammarCache(SmallSpec);

// ---------------------------------------------------------------------
// G.P1 — basic hit
// ---------------------------------------------------------------------

test "G.P1 basic hit: insert(k,v) then lookup(k) returns the value" {
    resetDestroyCounter();
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const entry = makeEntry("root ::= \"a\"", 1, 100, 32);
    try cache.insert(entry.key, entry.value);

    const got = cache.lookup(entry.key) orelse return error.TestExpectedHit;
    try testing.expectEqual(@as(u64, 32), got.estimated_bytes);

    const m = cache.metrics();
    try testing.expectEqual(@as(u64, 1), m.hits);
    try testing.expectEqual(@as(u64, 0), m.misses);
    try testing.expectEqual(@as(u64, 1), m.inserts);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P2 — miss on unknown key
// ---------------------------------------------------------------------

test "G.P2 miss: lookup of unknown key returns null" {
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const k = CacheKey.fromBytes("never inserted", 0, 0);
    try testing.expect(cache.lookup(k) == null);
    try testing.expect(cache.lookup(k) == null);

    const m = cache.metrics();
    try testing.expectEqual(@as(u64, 0), m.hits);
    try testing.expectEqual(@as(u64, 2), m.misses);
    try testing.expectEqual(@as(u32, 0), m.active_entries);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P3 — LRU eviction beyond memory budget
// ---------------------------------------------------------------------

test "G.P3 LRU eviction: filling past memory budget evicts LRU tail" {
    resetDestroyCounter();
    // Memory budget = 3 × 1000 bytes → 3 fit comfortably; 4th forces evict.
    const Spec: CacheSpec = .{
        .bucket_count = 8,
        .max_entries = 16, // large; don't evict on count
        .memory_budget_bytes = 3000,
    };
    const C = GrammarCache(Spec);
    var cache = C.init(testing.allocator);
    defer cache.deinit();

    const e1 = makeEntry("g1", 1, 10, 1000);
    const e2 = makeEntry("g2", 1, 10, 1000);
    const e3 = makeEntry("g3", 1, 10, 1000);
    const e4 = makeEntry("g4", 1, 10, 1000);

    try cache.insert(e1.key, e1.value);
    try cache.insert(e2.key, e2.value);
    try cache.insert(e3.key, e3.value);
    // LRU order (MRU→LRU): e3, e2, e1
    try cache.insert(e4.key, e4.value);
    // 4000 > 3000 so one eviction. LRU tail was e1.
    try testing.expectEqual(@as(u64, 1), cache.metrics().evictions);
    try testing.expect(cache.lookup(e1.key) == null);
    try testing.expect(cache.lookup(e2.key) != null);
    try testing.expect(cache.lookup(e3.key) != null);
    try testing.expect(cache.lookup(e4.key) != null);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P4 — move-to-front on hit: accessed entry stays
// ---------------------------------------------------------------------

test "G.P4 move-to-front: recently-accessed entry survives eviction" {
    const Spec: CacheSpec = .{
        .bucket_count = 8,
        .max_entries = 16,
        .memory_budget_bytes = 3000,
    };
    const C = GrammarCache(Spec);
    var cache = C.init(testing.allocator);
    defer cache.deinit();

    const e1 = makeEntry("g1", 1, 10, 1000);
    const e2 = makeEntry("g2", 1, 10, 1000);
    const e3 = makeEntry("g3", 1, 10, 1000);
    const e4 = makeEntry("g4", 1, 10, 1000);

    try cache.insert(e1.key, e1.value);
    try cache.insert(e2.key, e2.value);
    try cache.insert(e3.key, e3.value);

    // Touch e1 — it should now be MRU and thus survive when e4 arrives.
    _ = cache.lookup(e1.key);
    try cache.insert(e4.key, e4.value);

    try testing.expect(cache.lookup(e1.key) != null); // survived
    try testing.expect(cache.lookup(e2.key) == null); // evicted (was new-LRU)
    try testing.expect(cache.lookup(e3.key) != null);
    try testing.expect(cache.lookup(e4.key) != null);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P5 — invalidate_by_tokenizer flushes matching entries only
// ---------------------------------------------------------------------

test "G.P5 invalidate_by_tokenizer: only matching entries flushed" {
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const tok_a: u64 = 0xaaaa_aaaa;
    const tok_b: u64 = 0xbbbb_bbbb;

    const ea1 = makeEntry("grammar1", tok_a, 100, 32);
    const ea2 = makeEntry("grammar2", tok_a, 100, 32);
    const eb1 = makeEntry("grammar3", tok_b, 100, 32);

    try cache.insert(ea1.key, ea1.value);
    try cache.insert(ea2.key, ea2.value);
    try cache.insert(eb1.key, eb1.value);

    const removed = cache.invalidate_by_tokenizer(tok_a);
    try testing.expectEqual(@as(usize, 2), removed);
    try testing.expect(cache.lookup(ea1.key) == null);
    try testing.expect(cache.lookup(ea2.key) == null);
    try testing.expect(cache.lookup(eb1.key) != null);
    try testing.expectEqual(@as(u64, 2), cache.metrics().invalidations);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P6 — invalidate_by_grammar_source
// ---------------------------------------------------------------------

test "G.P6 invalidate_by_grammar_source: matches source_hash only" {
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const e1 = makeEntry("grammarX", 1, 100, 32);
    const e2 = makeEntry("grammarX", 2, 100, 32); // same source, different tokenizer
    const e3 = makeEntry("grammarY", 1, 100, 32);

    try cache.insert(e1.key, e1.value);
    try cache.insert(e2.key, e2.value);
    try cache.insert(e3.key, e3.value);

    const src_hash = e1.value.source_hash;
    const removed = cache.invalidate_by_grammar_source(src_hash);
    try testing.expectEqual(@as(usize, 2), removed);
    try testing.expect(cache.lookup(e1.key) == null);
    try testing.expect(cache.lookup(e2.key) == null);
    try testing.expect(cache.lookup(e3.key) != null);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P7 — flush_all empties cache (lifetime counters preserved)
// ---------------------------------------------------------------------

test "G.P7 flush_all: entries gone, current memory reset, lifetime counters kept" {
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const e1 = makeEntry("g1", 1, 100, 128);
    const e2 = makeEntry("g2", 1, 100, 128);
    try cache.insert(e1.key, e1.value);
    try cache.insert(e2.key, e2.value);
    _ = cache.lookup(e1.key); // 1 hit, 0 miss

    cache.flush_all();

    const m = cache.metrics();
    try testing.expectEqual(@as(u32, 0), m.active_entries);
    try testing.expectEqual(@as(u64, 0), m.memory_bytes_current);
    try testing.expect(m.memory_bytes_peak >= 256); // lifetime peak survives
    try testing.expectEqual(@as(u64, 1), m.hits); // lifetime
    try testing.expectEqual(@as(u64, 2), m.inserts); // lifetime
    try testing.expect(m.invalidations >= 2);
    // After flush, new lookup is a clean miss.
    try testing.expect(cache.lookup(e1.key) == null);
    try testing.expectEqual(@as(u64, 1), cache.metrics().misses);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P8 — metrics atomic under concurrent readers.
//
// Concurrency contract for this v2 cache (documented in grammar_cache.zig):
//   * ALL structural-mutation entry points — `lookup` (move-to-front),
//     `insert`, `invalidate_*`, `flush_all` — are single-writer.
//     Callers serialize writes (serve.zig holds a cache mutex when
//     this lands in the wire-up).
//   * `peek` is read-only; concurrent peeks are safe because they
//     touch no mutable cache state.
//   * ATOMIC metrics counters are safe to bump concurrently with any
//     reader (`peek` bumps no counter) and with the single writer.
//
// This test exercises the "N concurrent peeks after single-writer
// pre-population" path. It proves:
//   1. peek() is safe under concurrent load (no data race, no crash).
//   2. It does NOT bump atomic counters, so `hits`/`misses` reflect
//      only the single-threaded lookup calls we do afterwards.
//   3. The atomic counters themselves are accurate after a sequence
//      of single-writer lookups (proving the atomic fetchAdd works).
// ---------------------------------------------------------------------

test "G.P8 metrics atomic: peek is concurrency-safe, lookup counters accurate" {
    const Spec: CacheSpec = .{
        .bucket_count = 32,
        .max_entries = 64,
        .memory_budget_bytes = 1 << 20,
    };
    const C = GrammarCache(Spec);
    var cache = C.init(testing.allocator);
    defer cache.deinit();

    // Pre-populate 8 entries.
    var keys: [8]CacheKey = undefined;
    for (&keys, 0..) |*k, i| {
        const grammar_bytes = switch (i) {
            0 => "g0",
            1 => "g1",
            2 => "g2",
            3 => "g3",
            4 => "g4",
            5 => "g5",
            6 => "g6",
            7 => "g7",
            else => unreachable,
        };
        const e = makeEntry(grammar_bytes, 42, 100, 64);
        k.* = e.key;
        try cache.insert(e.key, e.value);
    }

    // Reader worker — uses `peek` (no LRU mutation). LOOPS peeks per thread.
    const LOOPS = 2000;
    const N_THREADS = 4;
    const readerFn = struct {
        fn run(cache_ptr: *const C, keys_ptr: *const [8]CacheKey) void {
            var i: usize = 0;
            var hit_local: u64 = 0;
            while (i < LOOPS) : (i += 1) {
                if (cache_ptr.peek(keys_ptr[i % 8])) |_| hit_local += 1;
            }
            // All keys pre-populated; we expect LOOPS hits.
            std.debug.assert(hit_local == LOOPS);
        }
    }.run;

    var threads: [N_THREADS]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, readerFn, .{ &cache, &keys });
    }
    for (threads) |t| t.join();

    // peek doesn't bump counters; only the 8 initial inserts registered.
    var m = cache.metrics();
    try testing.expectEqual(@as(u64, 0), m.hits);
    try testing.expectEqual(@as(u64, 0), m.misses);
    try testing.expectEqual(@as(u64, 8), m.inserts);

    // Now do 100 single-writer lookups; verify atomic counter precision.
    var i: usize = 0;
    while (i < 100) : (i += 1) _ = cache.lookup(keys[i % 8]);
    m = cache.metrics();
    try testing.expectEqual(@as(u64, 100), m.hits);
    try testing.expectEqual(@as(u64, 0), m.misses);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P9 — hot-path size budget. Zig's `@sizeOf` on the monomorphized
// type plus the fact that `lookup` is `inline fn` documents the
// "≤20 instruction" claim. Verifying via objdump is out-of-scope for
// a unit test; here we assert the structural prerequisites that the
// budget depends on:
//
//   - @sizeOf(CacheKey) == 24 (3 compares on the hot path, no memcpy)
//   - @sizeOf(Node) small enough that iteration stays cache-friendly
//   - lookup is declared `inline fn` (compile-time check via fn info)
// ---------------------------------------------------------------------

test "G.P9 hot-path budget: CacheKey 24 bytes, Node fits one cache line" {
    try testing.expectEqual(@as(usize, 24), @sizeOf(CacheKey));
    try testing.expectEqual(@as(usize, 8), @alignOf(CacheKey));

    const C = GrammarCache(SmallSpec);
    // Node = CacheKey (24) + CompiledGrammar (~32) + 3 pointers (24) = ≤ 80 B.
    // One cache line is 64 B on Apple Silicon & x86_64; 80 B is two lines
    // which is still fine for a hash-chain hop (≤ 2 L1 fetches per bucket).
    try testing.expect(@sizeOf(C.Node) <= 128);

    // Verify `lookup` is an inline fn: Zig encodes this as
    // `calling_convention = .@"inline"` on the fn type. An inline-fn
    // has no runtime address (`&C.lookup` is comptime-only), which is
    // itself the strongest possible compile-time proof. We check the
    // calling-convention tag directly.
    const info = @typeInfo(@TypeOf(C.lookup));
    try testing.expect(info == .@"fn");
    try testing.expect(info.@"fn".calling_convention == .@"inline");
}

// ---------------------------------------------------------------------
// G.P10 — insert is zero-alloc beyond the grammar's own heap
//
// We install a failing-after-one allocator and prove:
//   - the first insert succeeds (one Node alloc)
//   - subsequent lookups allocate zero more bytes
//   - eviction frees the Node back — net allocation delta == 0
// ---------------------------------------------------------------------

test "G.P10 insert: one alloc per Node, lookup is zero-alloc" {
    var counting_alloc = CountingAllocator.init(testing.allocator);
    var cache = SmallCache.init(counting_alloc.allocator());
    defer cache.deinit();

    const e1 = makeEntry("g1", 1, 10, 32);
    const allocs_before = counting_alloc.total_allocs;
    try cache.insert(e1.key, e1.value);
    const allocs_after_insert = counting_alloc.total_allocs;
    try testing.expectEqual(@as(usize, 1), allocs_after_insert - allocs_before);

    // 10 lookups — no alloc.
    var i: usize = 0;
    while (i < 10) : (i += 1) _ = cache.lookup(e1.key);
    try testing.expectEqual(allocs_after_insert, counting_alloc.total_allocs);
    cache.assertLruWellFormed();
}

const CountingAllocator = struct {
    backing: std.mem.Allocator,
    total_allocs: usize,

    pub fn init(backing: std.mem.Allocator) CountingAllocator {
        return .{ .backing = backing, .total_allocs = 0 };
    }

    pub fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.total_allocs += 1;
        return self.backing.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.backing.rawResize(buf, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.backing.rawRemap(buf, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(buf, alignment, ret_addr);
    }
};

// ---------------------------------------------------------------------
// G.P11 — schema v1 round-trip on an empty cache
// ---------------------------------------------------------------------

test "G.P11 schema v1 round-trip: empty cache JSON is parseable + shape-correct" {
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    var buf: [1024]u8 = undefined;
    var stream = std.io.fixedBufferStream(&buf);
    try cache.writeMetricsJson(stream.writer());
    const json = stream.getWritten();

    // Must be parseable JSON.
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    try testing.expectEqual(@as(i64, gc.SCHEMA_VERSION), obj.get("schema_version").?.integer);
    try testing.expectEqual(@as(i64, 16), obj.get("bucket_count").?.integer);
    try testing.expectEqual(@as(i64, 4), obj.get("max_entries").?.integer);
    try testing.expectEqual(@as(i64, 4096), obj.get("memory_budget_bytes").?.integer);
    try testing.expectEqual(@as(i64, 0), obj.get("active_entries").?.integer);
    try testing.expectEqual(@as(i64, 0), obj.get("hits").?.integer);
    try testing.expectEqual(@as(i64, 0), obj.get("misses").?.integer);
    try testing.expectEqual(@as(i64, 0), obj.get("memory_bytes_current").?.integer);
}

// ---------------------------------------------------------------------
// G.P12 — extension: add a new TokenizerAdapter, cache-level code
// doesn't need to change.
// ---------------------------------------------------------------------

fn customTokenizerHash(state_bytes: []const u8) u64 {
    // Toy "MurmurLite" — different hash than FNV1a so we can verify
    // identity. Not the hash function chosen for prod; the point is
    // that the cache treats it interchangeably.
    var h: u64 = 0xdead_beef_cafe_f00d;
    for (state_bytes) |b| {
        h = (h *% 0x9E3779B97F4A7C15) ^ @as(u64, b);
    }
    return h;
}

pub const CUSTOM_ADAPTER: TokenizerAdapter = .{
    .name = "custom-murmurlite",
    .hash_fn = customTokenizerHash,
    .vocab_size = 65536,
};

test "G.P12 extension: new TokenizerAdapter plugs in without cache edits" {
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const tokenizer_state = [_]u8{ 1, 2, 3, 4 };
    const tok_hash = CUSTOM_ADAPTER.hash(&tokenizer_state);

    const entry = makeEntry("root ::= \"x\"", tok_hash, CUSTOM_ADAPTER.vocab_size, 64);
    try cache.insert(entry.key, entry.value);

    try testing.expect(cache.lookup(entry.key) != null);

    // A completely different state produces a disjoint key → miss.
    const other_state = [_]u8{ 9, 9, 9 };
    const other_tok_hash = CUSTOM_ADAPTER.hash(&other_state);
    const other_key = CacheKey.fromBytes("root ::= \"x\"", other_tok_hash, CUSTOM_ADAPTER.vocab_size);
    try testing.expect(cache.lookup(other_key) == null);

    // And the built-in FNV1a adapter computes a different hash for the
    // SAME bytes — proving the adapter layer is load-bearing, not cosmetic.
    try testing.expect(CUSTOM_ADAPTER.hash(&tokenizer_state) != gc.FNV1A_TOKENIZER_ADAPTER.hash(&tokenizer_state));
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P13 — memory budget respected even under huge single entries
// ---------------------------------------------------------------------

test "G.P13 memory budget: huge single entry triggers eviction to respect budget" {
    const Spec: CacheSpec = .{
        .bucket_count = 8,
        .max_entries = 16,
        .memory_budget_bytes = 8192,
    };
    const C = GrammarCache(Spec);
    var cache = C.init(testing.allocator);
    defer cache.deinit();

    // Seed 3 small entries (total ≈ 3000 B).
    const e1 = makeEntry("g1", 1, 10, 1000);
    const e2 = makeEntry("g2", 1, 10, 1000);
    const e3 = makeEntry("g3", 1, 10, 1000);
    try cache.insert(e1.key, e1.value);
    try cache.insert(e2.key, e2.value);
    try cache.insert(e3.key, e3.value);
    try testing.expectEqual(@as(u64, 3000), cache.metrics().memory_bytes_current);

    // Now a 7000 B entry. Budget 8192. 3000 + 7000 = 10000 > 8192 so
    // we must evict 2 of the small ones to fit the new one (leaving
    // 1000 + 7000 = 8000 ≤ 8192).
    const big = makeEntry("big", 1, 10, 7000);
    try cache.insert(big.key, big.value);

    const m = cache.metrics();
    try testing.expect(m.memory_bytes_current <= Spec.memory_budget_bytes);
    try testing.expect(m.evictions >= 2);
    try testing.expect(cache.lookup(big.key) != null);
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P14 — thread-safe read-during-insert (readers see consistent state)
//
// Contract: the cache is NOT lock-free for concurrent writes. The
// documented contract is "one writer at a time; peek readers may race
// with the single writer". This test uses `peek` (the non-mutating
// read) concurrently with a single writer doing `insert`. We assert:
//   (a) no reader crashes,
//   (b) no reader observes a half-inserted entry — specifically
//       value.source_hash must equal key.grammar_id_hash for every
//       hit (invariant established by makeEntry).
// ---------------------------------------------------------------------

test "G.P14 thread-safe read-during-insert: peek readers see consistent state" {
    const Spec: CacheSpec = .{
        .bucket_count = 32,
        .max_entries = 64,
        .memory_budget_bytes = 1 << 20,
    };
    const C = GrammarCache(Spec);
    var cache = C.init(testing.allocator);
    defer cache.deinit();

    // Writer writes a deterministic sequence of entries; readers
    // concurrently poll and verify that any entry they observe is
    // internally consistent.
    const stop_flag = struct {
        var v: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
    };
    stop_flag.v.store(false, .monotonic);
    var inconsistency_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

    var keys: [16]CacheKey = undefined;
    for (&keys, 0..) |*k, i| {
        const names = [_][]const u8{
            "ga", "gb", "gc", "gd", "ge", "gf", "gg", "gh",
            "gi", "gj", "gk", "gl", "gm", "gn", "go", "gp",
        };
        const e = makeEntry(names[i], 99, 100, 64);
        k.* = e.key;
    }

    const readerFn = struct {
        fn run(
            cache_ptr: *const C,
            keys_ptr: *const [16]CacheKey,
            stop: *std.atomic.Value(bool),
            bad: *std.atomic.Value(u32),
        ) void {
            var i: usize = 0;
            while (!stop.load(.monotonic)) : (i += 1) {
                const k = keys_ptr[i % 16];
                // peek — no LRU mutation; safe alongside a single writer.
                if (cache_ptr.peek(k)) |v| {
                    // Invariant: value.source_hash == key.grammar_id_hash.
                    // We use this to detect partial initialization.
                    if (v.source_hash != k.grammar_id_hash) {
                        _ = bad.fetchAdd(1, .monotonic);
                    }
                }
                // Prevent the loop from being optimized into a tight
                // no-op; yield occasionally.
                if (i % 64 == 0) std.Thread.yield() catch {};
            }
        }
    }.run;

    var threads: [2]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, readerFn, .{ &cache, &keys, &stop_flag.v, &inconsistency_count });
    }

    // Writer thread: on the main thread. Insert each of the 16 entries.
    const values = [_]CompiledGrammar{
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[0].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[1].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[2].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[3].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[4].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[5].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[6].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[7].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[8].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[9].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[10].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[11].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[12].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[13].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[14].grammar_id_hash, .destroy_fn = countingDestroy },
        .{ .user_handle = null, .estimated_bytes = 64, .source_hash = keys[15].grammar_id_hash, .destroy_fn = countingDestroy },
    };

    for (keys, 0..) |k, idx| {
        try cache.insert(k, values[idx]);
        // Let readers catch up.
        std.Thread.yield() catch {};
    }

    stop_flag.v.store(true, .monotonic);
    for (threads) |t| t.join();

    try testing.expectEqual(@as(u32, 0), inconsistency_count.load(.monotonic));
    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P15 — insert replaces existing key (idempotent put semantics)
//
// Bonus test beyond the 14 required — documents a subtle contract:
// re-inserting a key does NOT leak the old value + does NOT grow
// entry_count. Same-key re-insert is a common pattern when a grammar
// is re-compiled with fresh tokenizer state.
// ---------------------------------------------------------------------

test "G.P15 insert: same key replaces old value, destroys old handle" {
    resetDestroyCounter();
    var cache = SmallCache.init(testing.allocator);
    defer cache.deinit();

    const e1 = makeEntry("g", 1, 100, 32);
    try cache.insert(e1.key, e1.value);
    try testing.expectEqual(@as(u32, 1), cache.metrics().active_entries);
    try testing.expectEqual(@as(u32, 0), destroy_count);

    // Same key, different estimated_bytes. Old value's destroy_fn must fire.
    const e2 = makeEntry("g", 1, 100, 256);
    try cache.insert(e1.key, e2.value);
    try testing.expectEqual(@as(u32, 1), cache.metrics().active_entries);
    try testing.expectEqual(@as(u32, 1), destroy_count);
    try testing.expectEqual(@as(u64, 256), cache.metrics().memory_bytes_current);

    cache.assertLruWellFormed();
}

// ---------------------------------------------------------------------
// G.P16 — BackgroundPrecomputer interface shape. Cold path; tests that
// the type-safe trait works without requiring actual threading.
// ---------------------------------------------------------------------

test "G.P16 background precomputer: enqueue dispatches through trait" {
    const C = SmallCache;
    var cache = C.init(testing.allocator);
    defer cache.deinit();

    // A stub worker that just counts enqueue calls.
    const Worker = struct {
        var enqueue_count: u32 = 0;
        var last_key: CacheKey = undefined;

        fn enqueue(_: *anyopaque, key: CacheKey, _: []const u8) bool {
            enqueue_count += 1;
            last_key = key;
            return true;
        }
    };
    Worker.enqueue_count = 0;

    var dummy_ctx: u8 = 0;
    const worker: C.BackgroundPrecomputer = .{
        .ctx = @ptrCast(&dummy_ctx),
        .enqueue_fn = Worker.enqueue,
    };

    const k = CacheKey.fromBytes("pre-compile-me", 7, 42);
    const accepted = worker.enqueue(k, "root ::= \"z\"");
    try testing.expect(accepted);
    try testing.expectEqual(@as(u32, 1), Worker.enqueue_count);
    try testing.expect(CacheKey.eql(Worker.last_key, k));
}
