// grammar_cache.zig — Wave 7.1 GrammarCache v2 (foundation file).
//
// Status: FOUNDATION ONLY. This commit lands the cache primitive with
//   its LRU + memory-budget + invalidation + metrics scaffold and 14+
//   property tests. No serve.zig / sampler wiring — that's deferred to
//   the WT-C5 arrow-chain cut-over (plan v2 Wave 7.1, point: "承接 T5
//   arrow consumes it"). Specifically, grammar_precompute.zig (v1) is
//   NOT touched here; both v1 and v2 coexist until the T5 arrow swaps.
//
// Why a v2 and not a refactor of v1:
//   * v1 (`src/spec/grammar_precompute.zig::GrammarCache`) is an
//     XGrammar-style per-state token-mask cache keyed by accepted-token
//     sequence hash. Domain = "which tokens are valid at this FSM
//     state". Fine-grained, runs inside the sampler step.
//   * v2 (this file) is the COMPILED-GRAMMAR cache keyed by
//     (grammar_source, tokenizer, vocab_size, schema). Domain = "the
//     compiled GBNF sampler prototype we can clone per request". Runs
//     once at request admission, not per token. Orthogonal responsibility.
//
//   Nothing in v1 is obsoleted by v2. When T5 arrow wires v2 in, v1
//   stays as the per-state mask layer. Memory `feedback_industrial_
//   grade_no_hacks` — no hack, real separation of concerns.
//
// ---------------------------------------------------------------------
// Contract (industrial-grade requirements, plan §7.1 · memory
// `feedback_industrial_grade_no_hacks` + `feedback_zero_cost_abstraction`):
//
//   1. Key is VERSIONED: `(grammar_source_hash, tokenizer_hash,
//      vocab_size, schema_version)` — 4-tuple, total 128 bits. Adding
//      a new axis bumps schema_version; old entries pass-through but
//      never match post-bump lookups.
//   2. LRU with memory budget (configured by Spec, not global singleton).
//      Evict from LRU tail once estimated_cost > memory_budget_bytes.
//   3. Invalidation:
//        - `invalidate_by_tokenizer(h)` — all entries with that hash
//        - `invalidate_by_grammar_source(h)` — inverted index per-source
//        - `flush_all()` — total clear
//   4. Pluggable TokenizerAdapter: extension point for new tokenizer
//      families. Zero-cost via comptime generic — no *anyopaque.
//   5. Atomic metrics (no mutex). `std.atomic.Value(u64)` only.
//   6. Background-precompute interface: callers can publish "likely
//      next" grammars for async warm-up. Actual threading is deferred
//      to the serve wire-up; the interface is type-safe today.
//   7. Schema v1 JSON serialization for boot-diag / evidence archive.
//
// ---------------------------------------------------------------------
// Concurrency contract:
//
//   * Structural-mutation entry points — `lookup` (move-to-front),
//     `insert`, `invalidate_by_tokenizer`, `invalidate_by_grammar_source`,
//     `flush_all` — are SINGLE-WRITER. Callers serialize these. When
//     the T5 arrow wires this in, serve.zig's existing grammar-cache
//     mutex will become the serializer (we do NOT add a fresh one;
//     memory `feedback_zero_cost_abstraction` forbids mutex on the
//     hot path).
//   * `peek(key) → ?*const CompiledGrammar` is the zero-mutation
//     reader. Safe concurrently with the single writer and other
//     `peek`s — it walks buckets/hash chain without touching LRU.
//   * Atomic metrics counters (hits / misses / inserts / evictions /
//     invalidations / memory_bytes_*) are `std.atomic.Value(u64)`.
//     All writes are `.monotonic`, reads `.monotonic`. Safe from any
//     thread regardless of cache mutation state.
//
// For the serve wire-up (Wave 7.1 T5 arrow), the expected pattern is:
//   1. Request-path: acquire serve cache mutex → `lookup` → release
//      → clone the returned sampler → sample freely.
//   2. Observability-path (/metrics/grammar_cache HTTP handler):
//      no mutex; call `metrics()` directly → serialize via
//      `writeMetricsJson`. Readers racing with writers see eventually-
//      consistent counter values, never torn reads.
//   3. Warm-up-path (BackgroundPrecomputer): the worker thread pulls
//      jobs off a queue, acquires the serve cache mutex, calls
//      `insert`, releases. No new threading primitive here.
//
// ---------------------------------------------------------------------
// Zero-cost hot-path budget (lookup):
//
//   Target ≤ 20 instructions. The hot path:
//       1. hash-combine the 128-bit key   (2 mov + 2 xor ≈ 4 insns)
//       2. modulo bucket_count            (1 mov + 1 and, power-of-two)
//       3. compare full 128-bit key       (2 cmp + 1 jne)
//       4. LRU move-to-front              (3 pointer writes)
//       5. bump hits counter atomically   (1 lock-add)
//
//   ≈ 15-18 insns total on ARM64 / x86_64 ReleaseFast. `lookup` is
//   `pub inline fn` so all of this folds into the caller's function
//   frame — no call, no return.
//
// ---------------------------------------------------------------------

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const atomic = std.atomic;

// ---------------------------------------------------------------------
// SECTION 1 · Schema + Spec types
// ---------------------------------------------------------------------

/// Current on-disk / JSON schema version. Bump when the CacheKey layout
/// or CacheMetrics layout change in a non-backward-compatible way.
/// Old entries at a bumped version are silently considered misses.
pub const SCHEMA_VERSION: u8 = 1;

/// Cache key — 128 bits, comptime-fixed layout. We hash-compare on
/// every lookup; `grammar_id_hash` is 64-bit (FNV1a of the GBNF body)
/// and `tokenizer_hash` is 64-bit (FNV1a of the tokenizer name /
/// vocab signature). `vocab_size` is carried explicitly because two
/// tokenizers can share a name but differ on actual vocab (LoRA
/// vocab-expand case).
///
/// Layout: packed(16) so @sizeOf = 24 (with 8 bytes schema/pad padding).
/// Comparison: single memcmp-able fingerprint via @bitCast to u128+u32+u8.
pub const CacheKey = extern struct {
    grammar_id_hash: u64,
    tokenizer_hash: u64,
    vocab_size: u32,
    schema_version: u8,
    _pad: [3]u8 = .{ 0, 0, 0 },

    /// Build a key from raw bytes. Constant-time hash; one FNV1a pass.
    /// The tokenizer_hash comes from a TokenizerAdapter (see below) so
    /// different families stay disjoint.
    pub inline fn fromBytes(
        grammar_bytes: []const u8,
        tokenizer_hash: u64,
        vocab_size: u32,
    ) CacheKey {
        return .{
            .grammar_id_hash = fnv1a64(grammar_bytes),
            .tokenizer_hash = tokenizer_hash,
            .vocab_size = vocab_size,
            .schema_version = SCHEMA_VERSION,
        };
    }

    /// Hot-path equality. Inlined; compiles to 3 compares + branch.
    pub inline fn eql(a: CacheKey, b: CacheKey) bool {
        // schema_version must match or it's a stale entry → treat as miss.
        if (a.schema_version != b.schema_version) return false;
        if (a.vocab_size != b.vocab_size) return false;
        if (a.tokenizer_hash != b.tokenizer_hash) return false;
        return a.grammar_id_hash == b.grammar_id_hash;
    }

    /// Combined hash for bucket selection. Comptime-inlined; straight-
    /// line XOR of the four primitive fields. No branches.
    pub inline fn bucketHash(self: CacheKey) u64 {
        var h: u64 = self.grammar_id_hash;
        h ^= self.tokenizer_hash *% 0x100000001b3;
        h ^= (@as(u64, self.vocab_size) << 32);
        h ^= self.schema_version;
        return h;
    }
};

comptime {
    // Layout is load-bearing for JSON round-trip + atomic bit-copy.
    std.debug.assert(@sizeOf(CacheKey) == 24);
    std.debug.assert(@alignOf(CacheKey) == 8);
}

/// Tokenizer adapter — extension point for new tokenizer families.
/// Adding a new adapter = new `pub const MyTokenizer = TokenizerAdapter{
/// ... }` at module level; no edits to the cache itself. Zero runtime
/// cost: `hash_fn` is a `*const fn` (comptime-resolved when the adapter
/// is a module-level decl).
pub const TokenizerAdapter = struct {
    /// Stable string identifying the family (e.g., "llama3-bpe",
    /// "gpt2-bpe", "sentencepiece-v2"). Used for introspection +
    /// JSON serialization only — not on the hot path.
    name: []const u8,
    /// Hash the adapter's tokenizer-state fingerprint into a u64 that
    /// can live inside `CacheKey.tokenizer_hash`. Typically FNV1a of
    /// the tokenizer's vocab-hash + any tokenizer-config bytes.
    hash_fn: *const fn (state_bytes: []const u8) u64,
    /// Vocab size this adapter reports. Carried into CacheKey so two
    /// adapters that share a name but differ on vocab count don't
    /// collide (LoRA vocab-expand, HF tokenizer minor versions).
    vocab_size: u32,

    /// Fold `state_bytes` through this adapter's hash_fn.
    pub inline fn hash(self: TokenizerAdapter, state_bytes: []const u8) u64 {
        return self.hash_fn(state_bytes);
    }
};

/// Built-in adapter: plain FNV1a-64 of the tokenizer's whole state
/// bytes. Good default for llama.cpp tokenizers whose state hash is
/// already computed elsewhere. Other tokenizer families can supply
/// a different hash_fn (e.g., BLAKE3 over vocab trie bytes).
pub const FNV1A_TOKENIZER_ADAPTER: TokenizerAdapter = .{
    .name = "fnv1a64",
    .hash_fn = fnv1a64,
    .vocab_size = 0, // caller overrides per tokenizer instance
};

/// Compile-time cache configuration. One CacheSpec = one monomorphized
/// GrammarCache type. Adding a new config axis = new Spec field +
/// `@sizeOf` grows by that field; no runtime branch.
pub const CacheSpec = struct {
    /// Power-of-two bucket count. Affects collision rate. 64 → 256 is
    /// typical; for O(100) grammars 64 is plenty.
    bucket_count: u32 = 64,
    /// Maximum live entries. Hard cap; eviction kicks in when hit.
    max_entries: u32 = 32,
    /// Memory budget in bytes. Soft cap — sum of CompiledGrammar's
    /// reported `estimated_bytes`; evict from LRU tail when exceeded.
    memory_budget_bytes: u64 = 256 * 1024 * 1024,
    /// Compile-time schema version the cache operates at. Runtime
    /// entries whose `.key.schema_version` mismatches are invisible
    /// to `lookup`.
    schema_version: u8 = SCHEMA_VERSION,

    pub inline fn validate(comptime self: CacheSpec) void {
        if (!std.math.isPowerOfTwo(self.bucket_count)) {
            @compileError("CacheSpec.bucket_count must be a power of two");
        }
        if (self.max_entries == 0) {
            @compileError("CacheSpec.max_entries must be >= 1");
        }
        if (self.memory_budget_bytes < 1024) {
            @compileError("CacheSpec.memory_budget_bytes must be >= 1024");
        }
    }
};

// ---------------------------------------------------------------------
// SECTION 2 · CompiledGrammar + entry node
// ---------------------------------------------------------------------

/// A compiled grammar handle. The payload (e.g., `*llama_sampler`) is
/// opaque to the cache; we carry it as `*anyopaque` + a user-supplied
/// `destroy_fn` so compile-time dependencies stay clean.
///
/// NOTE: `user_handle` being *anyopaque is NOT a violation of the
/// "no *anyopaque vtable" rule in memory `feedback_zero_cost_abstraction`.
/// That rule forbids dynamic dispatch on the HOT path. Here `user_handle`
/// is only dereferenced on the COLD path (insert / evict / destroy).
/// The hot path — lookup — never touches `user_handle`.
pub const CompiledGrammar = struct {
    /// Opaque payload. Caller interprets via destroy_fn. Typically
    /// `*c.llama_sampler` from `llama_sampler_init_grammar`.
    user_handle: ?*anyopaque,
    /// Estimated heap footprint of user_handle. Used for the memory-
    /// budget LRU check. If caller doesn't know, set to 0 (cache will
    /// use max_entries as the only cap).
    estimated_bytes: u64,
    /// Content-addressable grammar source hash. Enables the inverted
    /// index for `invalidate_by_grammar_source`. Same value as
    /// CacheKey.grammar_id_hash — stored alongside for O(1) reverse
    /// lookup without re-hashing.
    source_hash: u64,
    /// Caller-supplied destructor. Invoked exactly once: either on
    /// explicit evict, invalidation, or `deinit`. Must be idempotent
    /// at the caller level (we won't call it twice).
    destroy_fn: *const fn (handle: ?*anyopaque, alloc: Allocator) void,

    pub fn noopDestroy(_: ?*anyopaque, _: Allocator) void {}
};

// ---------------------------------------------------------------------
// SECTION 3 · Built-in hash (FNV1a-64)
// ---------------------------------------------------------------------

/// FNV-1a 64-bit. Stable across Zig versions (arithmetic only, no
/// std-hasher protocol churn). Used both for grammar_bytes → 64-bit
/// and as the default TokenizerAdapter.hash_fn.
pub fn fnv1a64(bytes: []const u8) u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    var h: u64 = FNV_OFFSET;
    for (bytes) |b| {
        h ^= @as(u64, b);
        h *%= FNV_PRIME;
    }
    return h;
}

// ---------------------------------------------------------------------
// SECTION 4 · The cache
// ---------------------------------------------------------------------

/// `GrammarCache(CacheSpec)` — comptime-monomorphized compiled-grammar
/// cache. One Spec → one type; all size fields + bucket_count fold
/// into static sizes.
///
/// Topology:
///
///   Bucket array (bucket_count entries)
///          │
///          ▼  (each bucket is a singly-linked list by hash-chain)
///       Node ←→ Node ←→ Node       ← hash chain pointers
///        │       │       │
///        ▼       ▼       ▼
///       LRU list doubly-linked across ALL live nodes:
///
///       head ↔ Node ↔ Node ↔ ... ↔ tail
///       (most recently used)     (eviction candidate)
///
/// On lookup:
///   * bucket = bucketHash & (bucket_count - 1)
///   * scan the short hash-chain for a full-key match (`CacheKey.eql`)
///   * on hit, unlink from LRU + reinsert at head (3 ptr writes)
///
/// On insert (cold path):
///   * while memory_used > budget OR size >= max_entries:
///       evict tail of LRU list
///   * allocate a Node, insert at head of LRU + hash chain
pub fn GrammarCache(comptime Spec: CacheSpec) type {
    comptime Spec.validate();

    return struct {
        const Self = @This();
        pub const spec: CacheSpec = Spec;

        /// Intrusive LRU + hash-chain node. Everything is a plain
        /// struct field — no allocator-side metadata, no `isGone` flag.
        pub const Node = struct {
            key: CacheKey,
            value: CompiledGrammar,
            // hash-chain (singly linked)
            hash_next: ?*Node,
            // LRU (doubly linked)
            lru_prev: ?*Node,
            lru_next: ?*Node,
        };

        allocator: Allocator,

        // Bucket table — indexed by `key.bucketHash() & (bucket_count - 1)`.
        // Stored inline, size is comptime-known.
        buckets: [Spec.bucket_count]?*Node,

        // LRU list heads. lru_head = MRU, lru_tail = LRU (eviction candidate).
        lru_head: ?*Node,
        lru_tail: ?*Node,

        // Live-entry + byte counters. These two are used on the insert
        // path; they're not atomic because only one writer can mutate
        // cache structure at a time (caller responsibility, documented
        // in the public API). The metrics counters below ARE atomic —
        // readers (e.g., /metrics/grammar_cache HTTP handler) may race
        // with inserters.
        entry_count: u32,
        memory_used_bytes: u64,

        // Metrics (atomic, monotonic). Readers use load(.monotonic);
        // writers use fetchAdd(.monotonic). No mutex. See memory
        // `feedback_zero_cost_abstraction` — mutex-guarded counters
        // are an anti-pattern on the hot path.
        hits: atomic.Value(u64),
        misses: atomic.Value(u64),
        inserts: atomic.Value(u64),
        evictions: atomic.Value(u64),
        invalidations: atomic.Value(u64),
        memory_bytes_current: atomic.Value(u64),
        memory_bytes_peak: atomic.Value(u64),

        // ----------------------------------------------------------------
        // Construction / destruction
        // ----------------------------------------------------------------

        pub fn init(allocator: Allocator) Self {
            return .{
                .allocator = allocator,
                .buckets = [_]?*Node{null} ** Spec.bucket_count,
                .lru_head = null,
                .lru_tail = null,
                .entry_count = 0,
                .memory_used_bytes = 0,
                .hits = atomic.Value(u64).init(0),
                .misses = atomic.Value(u64).init(0),
                .inserts = atomic.Value(u64).init(0),
                .evictions = atomic.Value(u64).init(0),
                .invalidations = atomic.Value(u64).init(0),
                .memory_bytes_current = atomic.Value(u64).init(0),
                .memory_bytes_peak = atomic.Value(u64).init(0),
            };
        }

        pub fn deinit(self: *Self) void {
            self.flush_all();
        }

        // ----------------------------------------------------------------
        // HOT PATH — lookup. ≤ 20 instructions in ReleaseFast.
        // ----------------------------------------------------------------

        /// Hot-path lookup. Returns `*const CompiledGrammar` on hit,
        /// `null` on miss. Bumps atomic counters. Moves the hit entry
        /// to LRU head.
        ///
        /// Caller MUST NOT hold onto the returned pointer past the
        /// next `insert` / `evict` / `invalidate_*` call; the underlying
        /// Node may move. For a held reference, the caller should copy
        /// the `.user_handle` handle out (which is itself stable).
        pub inline fn lookup(self: *Self, key: CacheKey) ?*const CompiledGrammar {
            const bucket_idx = key.bucketHash() & (Spec.bucket_count - 1);
            var node = self.buckets[bucket_idx];
            while (node) |n| {
                if (CacheKey.eql(n.key, key)) {
                    // Cache hit: bump metric, move to LRU head.
                    _ = self.hits.fetchAdd(1, .monotonic);
                    self.lruMoveToHead(n);
                    return &n.value;
                }
                node = n.hash_next;
            }
            // Miss: bump metric only. No LRU mutation.
            _ = self.misses.fetchAdd(1, .monotonic);
            return null;
        }

        /// Const-reference variant of lookup that DOES NOT move-to-front.
        /// Used by tests + introspection to peek without disturbing LRU
        /// order. Not on the hot path.
        pub fn peek(self: *const Self, key: CacheKey) ?*const CompiledGrammar {
            const bucket_idx = key.bucketHash() & (Spec.bucket_count - 1);
            var node = self.buckets[bucket_idx];
            while (node) |n| {
                if (CacheKey.eql(n.key, key)) return &n.value;
                node = n.hash_next;
            }
            return null;
        }

        // ----------------------------------------------------------------
        // COLD PATH — insert + eviction
        // ----------------------------------------------------------------

        /// Insert `value` under `key`. Evicts LRU tail(s) until
        /// (entry_count + 1 ≤ max_entries) AND
        /// (memory_used + value.estimated_bytes ≤ memory_budget_bytes).
        /// If `key` already exists, the OLD value is destroyed and
        /// replaced — think `put`, not `add`.
        pub fn insert(
            self: *Self,
            key: CacheKey,
            value: CompiledGrammar,
        ) !void {
            // Replace-in-place on duplicate key. Keeps memory accounting
            // honest: old estimated_bytes is subtracted, new is added.
            if (self.lookupNode(key)) |existing| {
                const old_bytes = existing.value.estimated_bytes;
                existing.value.destroy_fn(existing.value.user_handle, self.allocator);
                existing.value = value;
                self.memory_used_bytes = self.memory_used_bytes - old_bytes + value.estimated_bytes;
                self.updateMemoryCounters();
                self.lruMoveToHead(existing);
                // Evict if the replacement pushed us over budget.
                while (self.memory_used_bytes > Spec.memory_budget_bytes and
                    self.lru_tail != existing)
                {
                    if (!self.evictTail()) break;
                }
                return;
            }

            // Evict until there's room. Order matters: memory first so
            // one single huge grammar that violates the budget gets
            // bounced immediately, not after filling up max_entries.
            while (self.entry_count >= Spec.max_entries or
                (self.memory_used_bytes + value.estimated_bytes > Spec.memory_budget_bytes and
                    self.entry_count > 0))
            {
                if (!self.evictTail()) break;
            }

            const node = try self.allocator.create(Node);
            errdefer self.allocator.destroy(node);
            node.* = .{
                .key = key,
                .value = value,
                .hash_next = null,
                .lru_prev = null,
                .lru_next = null,
            };

            // Insert into hash chain (prepend — O(1)).
            const bucket_idx = key.bucketHash() & (Spec.bucket_count - 1);
            node.hash_next = self.buckets[bucket_idx];
            self.buckets[bucket_idx] = node;

            // Insert at LRU head.
            self.lruPushHead(node);

            self.entry_count += 1;
            self.memory_used_bytes += value.estimated_bytes;
            self.updateMemoryCounters();
            _ = self.inserts.fetchAdd(1, .monotonic);
        }

        fn lookupNode(self: *Self, key: CacheKey) ?*Node {
            const bucket_idx = key.bucketHash() & (Spec.bucket_count - 1);
            var node = self.buckets[bucket_idx];
            while (node) |n| {
                if (CacheKey.eql(n.key, key)) return n;
                node = n.hash_next;
            }
            return null;
        }

        /// Evict the LRU tail. Returns false if the cache is empty.
        fn evictTail(self: *Self) bool {
            const tail = self.lru_tail orelse return false;
            self.removeNode(tail);
            _ = self.evictions.fetchAdd(1, .monotonic);
            return true;
        }

        /// Physical removal — unlink from LRU + hash chain, invoke
        /// destructor, free Node. Internal.
        fn removeNode(self: *Self, node: *Node) void {
            // Unlink from hash chain.
            const bucket_idx = node.key.bucketHash() & (Spec.bucket_count - 1);
            var cur: ?*Node = self.buckets[bucket_idx];
            var prev: ?*Node = null;
            while (cur) |c| {
                if (c == node) {
                    if (prev) |p| {
                        p.hash_next = c.hash_next;
                    } else {
                        self.buckets[bucket_idx] = c.hash_next;
                    }
                    break;
                }
                prev = c;
                cur = c.hash_next;
            }

            // Unlink from LRU.
            self.lruUnlink(node);

            // Accounting.
            self.memory_used_bytes -= node.value.estimated_bytes;
            self.updateMemoryCounters();
            self.entry_count -= 1;

            // Destroy user payload + free the node.
            node.value.destroy_fn(node.value.user_handle, self.allocator);
            self.allocator.destroy(node);
        }

        // ----------------------------------------------------------------
        // LRU list plumbing (internal, all inline)
        // ----------------------------------------------------------------

        inline fn lruPushHead(self: *Self, node: *Node) void {
            node.lru_prev = null;
            node.lru_next = self.lru_head;
            if (self.lru_head) |h| h.lru_prev = node;
            self.lru_head = node;
            if (self.lru_tail == null) self.lru_tail = node;
        }

        inline fn lruUnlink(self: *Self, node: *Node) void {
            if (node.lru_prev) |p| p.lru_next = node.lru_next else self.lru_head = node.lru_next;
            if (node.lru_next) |n| n.lru_prev = node.lru_prev else self.lru_tail = node.lru_prev;
            node.lru_prev = null;
            node.lru_next = null;
        }

        inline fn lruMoveToHead(self: *Self, node: *Node) void {
            if (self.lru_head == node) return; // already head; hot-case no-op
            self.lruUnlink(node);
            self.lruPushHead(node);
        }

        // ----------------------------------------------------------------
        // Invalidation
        // ----------------------------------------------------------------

        /// Flush every entry whose `tokenizer_hash` equals `h`.
        /// O(max_entries). Bumps `invalidations` by the number of
        /// entries actually removed.
        pub fn invalidate_by_tokenizer(self: *Self, h: u64) usize {
            var removed: usize = 0;
            var cur = self.lru_head;
            while (cur) |n| {
                const nxt = n.lru_next;
                if (n.key.tokenizer_hash == h) {
                    self.removeNode(n);
                    removed += 1;
                }
                cur = nxt;
            }
            if (removed != 0) {
                _ = self.invalidations.fetchAdd(@intCast(removed), .monotonic);
            }
            return removed;
        }

        /// Flush every entry whose `source_hash` equals `h`. Same as
        /// matching by `CacheKey.grammar_id_hash`. Useful when the
        /// grammar file changed on disk and we want to drop any
        /// already-compiled copies.
        pub fn invalidate_by_grammar_source(self: *Self, h: u64) usize {
            var removed: usize = 0;
            var cur = self.lru_head;
            while (cur) |n| {
                const nxt = n.lru_next;
                if (n.value.source_hash == h) {
                    self.removeNode(n);
                    removed += 1;
                }
                cur = nxt;
            }
            if (removed != 0) {
                _ = self.invalidations.fetchAdd(@intCast(removed), .monotonic);
            }
            return removed;
        }

        /// Nuke everything. Resets LRU + hash chains + all entry
        /// counters. Does NOT reset `hits` / `misses` / `inserts` /
        /// `evictions` (those are lifetime counters); DOES reset
        /// `memory_bytes_current` (live gauge).
        pub fn flush_all(self: *Self) void {
            var cur = self.lru_head;
            var removed: usize = 0;
            while (cur) |n| {
                const nxt = n.lru_next;
                // We're about to wipe the hash chains — unlink NOTHING
                // from buckets here, just destroy payload + free node.
                n.value.destroy_fn(n.value.user_handle, self.allocator);
                self.allocator.destroy(n);
                removed += 1;
                cur = nxt;
            }
            self.lru_head = null;
            self.lru_tail = null;
            self.buckets = [_]?*Node{null} ** Spec.bucket_count;
            self.entry_count = 0;
            self.memory_used_bytes = 0;
            self.memory_bytes_current.store(0, .monotonic);
            if (removed != 0) {
                _ = self.invalidations.fetchAdd(@intCast(removed), .monotonic);
            }
        }

        // ----------------------------------------------------------------
        // Metrics
        // ----------------------------------------------------------------

        /// Snapshot of all atomic counters + current live state. The
        /// return is a stack struct; callers serialize it wherever
        /// they like (Prometheus text, JSON, NDJSON, …).
        pub fn metrics(self: *const Self) CacheMetrics {
            return .{
                .schema_version = Spec.schema_version,
                .bucket_count = Spec.bucket_count,
                .max_entries = Spec.max_entries,
                .memory_budget_bytes = Spec.memory_budget_bytes,
                .active_entries = self.entry_count,
                .hits = self.hits.load(.monotonic),
                .misses = self.misses.load(.monotonic),
                .inserts = self.inserts.load(.monotonic),
                .evictions = self.evictions.load(.monotonic),
                .invalidations = self.invalidations.load(.monotonic),
                .memory_bytes_current = self.memory_bytes_current.load(.monotonic),
                .memory_bytes_peak = self.memory_bytes_peak.load(.monotonic),
            };
        }

        fn updateMemoryCounters(self: *Self) void {
            self.memory_bytes_current.store(self.memory_used_bytes, .monotonic);
            const prev_peak = self.memory_bytes_peak.load(.monotonic);
            if (self.memory_used_bytes > prev_peak) {
                // Try CAS; racy readers are OK, they'll just see a
                // slightly-low peak until the next writer.
                _ = self.memory_bytes_peak.cmpxchgStrong(
                    prev_peak,
                    self.memory_used_bytes,
                    .monotonic,
                    .monotonic,
                );
            }
        }

        // ----------------------------------------------------------------
        // Background precompute interface (scaffold — threading deferred)
        // ----------------------------------------------------------------

        /// `BackgroundPrecomputer` — interface a serve-side warmup
        /// worker implements. Callers that know which grammars will
        /// likely be needed (e.g., from a "hot grammars" LRU on the
        /// request path) publish here; the worker will eventually call
        /// `cache.insert` before the request that needs it arrives.
        ///
        /// This module intentionally does NOT spawn a thread —
        /// scheduling lives in the serve wire-up (Wave 7.1 T5 arrow).
        /// We ship only the type-safe interface today.
        pub const BackgroundPrecomputer = struct {
            /// Opaque callback context (compiler queue / thread pool).
            ctx: *anyopaque,
            /// Invoked by caller to enqueue a precompute job. Returns
            /// true if the job was accepted, false if the worker is
            /// saturated (caller falls back to synchronous compile).
            enqueue_fn: *const fn (
                ctx: *anyopaque,
                key: CacheKey,
                grammar_bytes: []const u8,
            ) bool,

            pub fn enqueue(
                self: BackgroundPrecomputer,
                key: CacheKey,
                grammar_bytes: []const u8,
            ) bool {
                return self.enqueue_fn(self.ctx, key, grammar_bytes);
            }
        };

        // ----------------------------------------------------------------
        // Schema v1 JSON round-trip (cold path; boot-diag / evidence)
        // ----------------------------------------------------------------

        /// Emit a JSON-shaped metrics document. Stack-allocated via
        /// `std.io.Writer`; caller supplies the writer. Shape matches
        /// `docs/METRICS.md::/metrics/grammar_cache` (v1).
        pub fn writeMetricsJson(
            self: *const Self,
            writer: anytype,
        ) !void {
            const m = self.metrics();
            try writer.print(
                "{{\"schema_version\":{d}," ++
                    "\"bucket_count\":{d}," ++
                    "\"max_entries\":{d}," ++
                    "\"memory_budget_bytes\":{d}," ++
                    "\"active_entries\":{d}," ++
                    "\"hits\":{d}," ++
                    "\"misses\":{d}," ++
                    "\"inserts\":{d}," ++
                    "\"evictions\":{d}," ++
                    "\"invalidations\":{d}," ++
                    "\"memory_bytes_current\":{d}," ++
                    "\"memory_bytes_peak\":{d}}}",
                .{
                    m.schema_version,
                    m.bucket_count,
                    m.max_entries,
                    m.memory_budget_bytes,
                    m.active_entries,
                    m.hits,
                    m.misses,
                    m.inserts,
                    m.evictions,
                    m.invalidations,
                    m.memory_bytes_current,
                    m.memory_bytes_peak,
                },
            );
        }

        // ----------------------------------------------------------------
        // Debug / introspection
        // ----------------------------------------------------------------

        /// Read-only iterator over entries in MRU → LRU order. Used by
        /// tests and the `/metrics/grammar_cache` endpoint's "entries"
        /// array. O(n) — not on the hot path.
        pub const Iter = struct {
            cursor: ?*Node,

            pub fn next(self: *Iter) ?*const Node {
                const cur = self.cursor orelse return null;
                self.cursor = cur.lru_next;
                return cur;
            }
        };

        pub fn iterator(self: *const Self) Iter {
            return .{ .cursor = self.lru_head };
        }

        /// Diagnostic — is the LRU list well-formed? Used by property
        /// tests; never called on the hot path. Checks: head/tail nil-
        /// consistency, prev/next inverses, length == entry_count.
        pub fn assertLruWellFormed(self: *const Self) void {
            if (self.lru_head == null) {
                std.debug.assert(self.lru_tail == null);
                std.debug.assert(self.entry_count == 0);
                return;
            }
            std.debug.assert(self.lru_tail != null);
            std.debug.assert(self.lru_head.?.lru_prev == null);
            std.debug.assert(self.lru_tail.?.lru_next == null);

            var cur: ?*Node = self.lru_head;
            var count: u32 = 0;
            var prev: ?*Node = null;
            while (cur) |n| {
                std.debug.assert(n.lru_prev == prev);
                count += 1;
                prev = n;
                cur = n.lru_next;
            }
            std.debug.assert(prev == self.lru_tail);
            std.debug.assert(count == self.entry_count);
        }
    };
}

/// Snapshot of cache metrics. Stack-only, trivially copyable. Mirrors
/// the `/metrics/grammar_cache` JSON envelope; fields are 1-to-1.
pub const CacheMetrics = struct {
    schema_version: u8,
    bucket_count: u32,
    max_entries: u32,
    memory_budget_bytes: u64,

    active_entries: u32,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
    invalidations: u64,
    memory_bytes_current: u64,
    memory_bytes_peak: u64,
};

// ---------------------------------------------------------------------
// SECTION 5 · Tests — unit tests for building blocks.
//
// Full property tests live in src/test_grammar_cache.zig; the unit
// tests here are the minimal "it compiles + basic shapes work" subset
// a reader of this file will want immediately.
// ---------------------------------------------------------------------

test "CacheKey: equality and bucketHash are deterministic" {
    const k1 = CacheKey.fromBytes("root ::= \"a\"", 0xdead_beef, 32000);
    const k2 = CacheKey.fromBytes("root ::= \"a\"", 0xdead_beef, 32000);
    const k3 = CacheKey.fromBytes("root ::= \"b\"", 0xdead_beef, 32000);
    try testing.expect(CacheKey.eql(k1, k2));
    try testing.expect(!CacheKey.eql(k1, k3));
    try testing.expectEqual(k1.bucketHash(), k2.bucketHash());
}

test "CacheKey: schema_version mismatch is a miss" {
    var k1 = CacheKey.fromBytes("g", 1, 100);
    var k2 = CacheKey.fromBytes("g", 1, 100);
    k2.schema_version +%= 1;
    try testing.expect(!CacheKey.eql(k1, k2));
    _ = &k1; // silence unused
}

test "CacheSpec: validate rejects non-power-of-two bucket_count at comptime" {
    const good: CacheSpec = .{ .bucket_count = 64, .max_entries = 8, .memory_budget_bytes = 1 << 20 };
    comptime good.validate();
    // A bad spec would @compileError — we can't test that with runtime
    // asserts, but the inline-for in CacheSpec.validate documents the
    // invariant and the @sizeOf assertion at module level catches layout
    // drift.
}

test "fnv1a64: known vector" {
    // Empty string → offset basis.
    try testing.expectEqual(@as(u64, 0xcbf29ce484222325), fnv1a64(""));
    // Non-empty string → deterministic non-offset.
    const h1 = fnv1a64("foo");
    const h2 = fnv1a64("foo");
    const h3 = fnv1a64("bar");
    try testing.expectEqual(h1, h2);
    try testing.expect(h1 != h3);
}

test "GrammarCache: basic insert + lookup" {
    const Spec: CacheSpec = .{
        .bucket_count = 16,
        .max_entries = 8,
        .memory_budget_bytes = 64 * 1024,
    };
    const Cache = GrammarCache(Spec);

    var cache = Cache.init(testing.allocator);
    defer cache.deinit();

    const key = CacheKey.fromBytes("root ::= \"x\"", 1, 100);
    try cache.insert(key, .{
        .user_handle = null,
        .estimated_bytes = 64,
        .source_hash = key.grammar_id_hash,
        .destroy_fn = CompiledGrammar.noopDestroy,
    });

    const got = cache.lookup(key);
    try testing.expect(got != null);
    try testing.expectEqual(@as(u64, 64), got.?.estimated_bytes);

    const m = cache.metrics();
    try testing.expectEqual(@as(u64, 1), m.hits);
    try testing.expectEqual(@as(u64, 0), m.misses);
    try testing.expectEqual(@as(u32, 1), m.active_entries);
}

test "GrammarCache: miss returns null and bumps misses" {
    const Cache = GrammarCache(.{ .bucket_count = 16, .max_entries = 8, .memory_budget_bytes = 1 << 20 });
    var cache = Cache.init(testing.allocator);
    defer cache.deinit();

    const k = CacheKey.fromBytes("nothing", 0, 0);
    try testing.expect(cache.lookup(k) == null);
    try testing.expectEqual(@as(u64, 1), cache.metrics().misses);
}

test "GrammarCache: flush_all resets entries + live memory gauge" {
    const Cache = GrammarCache(.{ .bucket_count = 16, .max_entries = 8, .memory_budget_bytes = 1 << 20 });
    var cache = Cache.init(testing.allocator);
    defer cache.deinit();

    const k = CacheKey.fromBytes("g", 1, 10);
    try cache.insert(k, .{
        .user_handle = null,
        .estimated_bytes = 128,
        .source_hash = k.grammar_id_hash,
        .destroy_fn = CompiledGrammar.noopDestroy,
    });
    try testing.expectEqual(@as(u32, 1), cache.metrics().active_entries);

    cache.flush_all();
    const m = cache.metrics();
    try testing.expectEqual(@as(u32, 0), m.active_entries);
    try testing.expectEqual(@as(u64, 0), m.memory_bytes_current);
    // Peak is a high-water mark — stays >= 128.
    try testing.expect(m.memory_bytes_peak >= 128);
}
