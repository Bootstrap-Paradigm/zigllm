// prefix_store.zig — M2 Phase 2-c · Unified Prefix Store.
//
// Contract (plan v4.2 Part V M2):
//   PrefixStore is the SINGLE authority for "does this new request's
//   token sequence share a prefix with an already-active sequence?".
//   Replaces the three parallel ledgers that M0 source_of_truth_map
//   flagged as runtime_prefix_truth_split:
//
//     1. src/prefix/prefix.zig::PrefixSharing  (abstract vtable)
//     2. src/scheduler/template_cache.zig       (pinned seq pool)
//     3. src/scheduler/paged_kv_admission.zig   (effective_prompt
//                                                paper discount)
//
// Phase 2-c scope: build the module + unit tests. Merging template_cache
// into this module and wiring paged_kv_admission.admit() to consume the
// real page set is the follow-up (Phase 2-c-2). Honest partial discharge:
// object-level now, integration-level next.
//
// Design notes:
//   • PrefixStore owns an ArrayListUnmanaged of (seq_id, tokens, pages).
//   • Match is O(N × L) linear scan for now (matches SimpleTemplate
//     behavior). Radix can be added later per
//     `radix_future_reconstruction` obligation.
//   • `Residency` = the entity returned from lookup(); carries both
//     the matched token count AND the page list so admission can
//     retain the actual shared pages (discharging
//     prefix_refcount_phantom).
//   • Min-match threshold is caller-configurable (default 16 tokens)
//     to avoid churning on tiny shared prefixes.
//
// Plane: Resource (ownership over KV cache sharing).
// Dependencies: std only. No llama / paged_kv imports — those belong
// in the adapter (Phase 2-c-2).

const std = @import("std");

/// Caller-opaque token type. We use i32 (matching llama_token) but
/// stay generic at the PrefixStore boundary.
pub const Token = i32;

/// Page id in PagePool. PrefixStore carries the list so admission
/// can retain each page on a match (replacing the effective_prompt
/// paper discount with a real retain).
pub const PageId = u32;

/// A single registered entry. Owned by the store.
pub const Entry = struct {
    /// Unique identifier; caller manages how it maps to llama_seq_id /
    /// session_id / etc. PrefixStore treats it as opaque.
    id: u64,
    /// Owned token sequence (the "prefix" available for reuse).
    tokens: []Token,
    /// Page ids backing the prefix KV. Owned; released on .remove().
    pages: []PageId,
    /// Monotonic insertion tick for LRU eviction.
    lru_tick: u64,
};

/// Match result returned to the caller.
pub const Residency = struct {
    /// Matched entry id; set to 0 and `matched_tokens = 0` when no match.
    entry_id: u64,
    /// How many leading tokens of the request matched.
    matched_tokens: u32,
    /// Non-owning slice into the matched entry's page list — caller
    /// MUST retain each page via the PagePool before using them.
    pages: []const PageId,

    pub fn isHit(self: Residency) bool {
        return self.matched_tokens > 0;
    }
};

pub const Config = struct {
    /// Minimum shared prefix length (tokens) to count as a hit.
    /// Shorter matches are more cost than benefit. 16 is the
    /// SimpleTemplate legacy default.
    min_match_tokens: u32 = 16,
    /// Cap on registered entries. Above this, LRU eviction kicks in.
    max_entries: u32 = 128,
};

pub const PrefixStore = struct {
    allocator: std.mem.Allocator,
    config: Config,
    entries: std.ArrayListUnmanaged(Entry),
    next_lru_tick: u64,

    pub fn init(allocator: std.mem.Allocator, config: Config) PrefixStore {
        return .{
            .allocator = allocator,
            .config = config,
            .entries = .empty,
            .next_lru_tick = 1,
        };
    }

    pub fn deinit(self: *PrefixStore) void {
        for (self.entries.items) |e| {
            self.allocator.free(e.tokens);
            self.allocator.free(e.pages);
        }
        self.entries.deinit(self.allocator);
    }

    /// Longest-prefix lookup against all registered entries. O(N × L).
    /// Returns .matched_tokens = 0 if no entry meets `min_match_tokens`.
    pub fn lookup(self: *PrefixStore, tokens: []const Token) Residency {
        var best_id: u64 = 0;
        var best_match: u32 = 0;
        var best_pages: []const PageId = &.{};
        for (self.entries.items) |*e| {
            var i: u32 = 0;
            const limit: u32 = @intCast(@min(e.tokens.len, tokens.len));
            while (i < limit and e.tokens[i] == tokens[i]) : (i += 1) {}
            if (i >= self.config.min_match_tokens and i > best_match) {
                best_id = e.id;
                best_match = i;
                best_pages = e.pages;
                // Touch LRU so recently-hit entries stay warm.
                e.lru_tick = self.next_lru_tick;
                self.next_lru_tick += 1;
            }
        }
        return .{
            .entry_id = best_id,
            .matched_tokens = best_match,
            .pages = best_pages,
        };
    }

    /// Insert or replace an entry. Tokens + pages are copied into the
    /// store. If `id` already exists, the old entry is evicted first.
    /// If the store is at capacity, the LRU entry is evicted.
    pub fn insert(
        self: *PrefixStore,
        id: u64,
        tokens: []const Token,
        pages: []const PageId,
    ) !void {
        // Replace-by-id fast path.
        for (self.entries.items, 0..) |e, idx| {
            if (e.id == id) {
                self.allocator.free(e.tokens);
                self.allocator.free(e.pages);
                _ = self.entries.swapRemove(idx);
                break;
            }
        }
        // Evict LRU if over capacity.
        if (self.entries.items.len >= self.config.max_entries) {
            try self.evictOldest();
        }
        const tok_copy = try self.allocator.dupe(Token, tokens);
        errdefer self.allocator.free(tok_copy);
        const page_copy = try self.allocator.dupe(PageId, pages);
        errdefer self.allocator.free(page_copy);
        try self.entries.append(self.allocator, .{
            .id = id,
            .tokens = tok_copy,
            .pages = page_copy,
            .lru_tick = self.next_lru_tick,
        });
        self.next_lru_tick += 1;
    }

    /// Remove an entry by id (no-op if absent). Caller is responsible
    /// for releasing the pages in PagePool — PrefixStore only frees
    /// its own copy of the page-id list.
    pub fn remove(self: *PrefixStore, id: u64) void {
        for (self.entries.items, 0..) |e, idx| {
            if (e.id == id) {
                self.allocator.free(e.tokens);
                self.allocator.free(e.pages);
                _ = self.entries.swapRemove(idx);
                return;
            }
        }
    }

    fn evictOldest(self: *PrefixStore) !void {
        if (self.entries.items.len == 0) return;
        var victim_idx: usize = 0;
        var min_tick: u64 = std.math.maxInt(u64);
        for (self.entries.items, 0..) |e, idx| {
            if (e.lru_tick < min_tick) {
                min_tick = e.lru_tick;
                victim_idx = idx;
            }
        }
        const victim = self.entries.items[victim_idx];
        self.allocator.free(victim.tokens);
        self.allocator.free(victim.pages);
        _ = self.entries.swapRemove(victim_idx);
    }

    pub fn count(self: *const PrefixStore) usize {
        return self.entries.items.len;
    }
};

// ---------------------------------------------------------------------------
// Tests — unified ledger semantics, LRU eviction, page-list return.
// ---------------------------------------------------------------------------

test "empty store returns no match" {
    var s = PrefixStore.init(std.testing.allocator, .{});
    defer s.deinit();
    const tokens = [_]Token{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const r = s.lookup(&tokens);
    try std.testing.expect(!r.isHit());
    try std.testing.expectEqual(@as(u32, 0), r.matched_tokens);
}

test "insert + longest-prefix lookup returns matched_tokens and pages" {
    var s = PrefixStore.init(std.testing.allocator, .{});
    defer s.deinit();
    const tmpl = [_]Token{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200 };
    const pages = [_]PageId{ 1, 2, 3, 4, 5 };
    try s.insert(42, &tmpl, &pages);

    const req = [_]Token{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 999, 999 };
    const r = s.lookup(&req);
    try std.testing.expect(r.isHit());
    try std.testing.expectEqual(@as(u64, 42), r.entry_id);
    try std.testing.expectEqual(@as(u32, 18), r.matched_tokens);
    try std.testing.expectEqual(@as(usize, 5), r.pages.len);
    try std.testing.expectEqual(@as(PageId, 3), r.pages[2]);
}

test "min_match_tokens threshold: 15-token overlap below default 16 → no hit" {
    var s = PrefixStore.init(std.testing.allocator, .{});
    defer s.deinit();
    const tmpl = [_]Token{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    const pages = [_]PageId{1};
    try s.insert(1, &tmpl, &pages);
    const req = [_]Token{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 999 };
    const r = s.lookup(&req);
    try std.testing.expect(!r.isHit()); // matched only 15, below 16
}

test "min_match_tokens: configurable threshold honored" {
    var s = PrefixStore.init(std.testing.allocator, .{ .min_match_tokens = 4 });
    defer s.deinit();
    const tmpl = [_]Token{ 7, 8, 9, 10, 11, 12 };
    const pages = [_]PageId{1};
    try s.insert(1, &tmpl, &pages);
    const req = [_]Token{ 7, 8, 9, 10, 999 };
    const r = s.lookup(&req);
    try std.testing.expect(r.isHit());
    try std.testing.expectEqual(@as(u32, 4), r.matched_tokens);
}

test "longest-prefix semantics: pick the longer match when multiple entries overlap" {
    var s = PrefixStore.init(std.testing.allocator, .{ .min_match_tokens = 3 });
    defer s.deinit();
    const a_tokens = [_]Token{ 1, 2, 3, 4, 5, 6, 7 };
    const a_pages = [_]PageId{ 10, 20 };
    try s.insert(1, &a_tokens, &a_pages);

    const b_tokens = [_]Token{ 1, 2, 3, 4 };
    const b_pages = [_]PageId{30};
    try s.insert(2, &b_tokens, &b_pages);

    const req = [_]Token{ 1, 2, 3, 4, 5, 6, 99 };
    const r = s.lookup(&req);
    // Entry 1 matches 6 tokens; Entry 2 matches 4 tokens.
    try std.testing.expectEqual(@as(u64, 1), r.entry_id);
    try std.testing.expectEqual(@as(u32, 6), r.matched_tokens);
}

test "insert replaces existing id" {
    var s = PrefixStore.init(std.testing.allocator, .{ .min_match_tokens = 3 });
    defer s.deinit();
    const old = [_]Token{ 1, 2, 3 };
    const old_p = [_]PageId{1};
    try s.insert(7, &old, &old_p);
    try std.testing.expectEqual(@as(usize, 1), s.count());

    const new = [_]Token{ 4, 5, 6, 7, 8 };
    const new_p = [_]PageId{ 2, 3 };
    try s.insert(7, &new, &new_p);
    try std.testing.expectEqual(@as(usize, 1), s.count());

    const r = s.lookup(&[_]Token{ 4, 5, 6, 7 });
    try std.testing.expect(r.isHit());
    try std.testing.expectEqual(@as(u64, 7), r.entry_id);
    try std.testing.expectEqual(@as(u32, 4), r.matched_tokens);
}

test "LRU eviction at capacity" {
    var s = PrefixStore.init(std.testing.allocator, .{ .min_match_tokens = 2, .max_entries = 2 });
    defer s.deinit();
    try s.insert(1, &[_]Token{ 1, 1, 1 }, &[_]PageId{1});
    try s.insert(2, &[_]Token{ 2, 2, 2 }, &[_]PageId{2});
    // Touch entry 1 via lookup so entry 2 becomes the oldest.
    _ = s.lookup(&[_]Token{ 1, 1, 1 });
    // Insert a third entry → capacity cap forces eviction of entry 2.
    try s.insert(3, &[_]Token{ 3, 3, 3 }, &[_]PageId{3});
    try std.testing.expectEqual(@as(usize, 2), s.count());
    // Entry 2 is gone.
    const gone = s.lookup(&[_]Token{ 2, 2, 2 });
    try std.testing.expect(!gone.isHit());
    // Entry 1 still there.
    const still = s.lookup(&[_]Token{ 1, 1, 1 });
    try std.testing.expect(still.isHit());
}

test "remove drops entry" {
    var s = PrefixStore.init(std.testing.allocator, .{ .min_match_tokens = 2 });
    defer s.deinit();
    try s.insert(1, &[_]Token{ 1, 2, 3 }, &[_]PageId{1});
    try s.insert(2, &[_]Token{ 4, 5, 6 }, &[_]PageId{2});
    s.remove(1);
    try std.testing.expectEqual(@as(usize, 1), s.count());
    try std.testing.expect(!s.lookup(&[_]Token{ 1, 2, 3 }).isHit());
    try std.testing.expect(s.lookup(&[_]Token{ 4, 5, 6 }).isHit());
}

test "remove nonexistent id is no-op" {
    var s = PrefixStore.init(std.testing.allocator, .{});
    defer s.deinit();
    s.remove(999);
    try std.testing.expectEqual(@as(usize, 0), s.count());
}

test "stress: 1000 inserts with max_entries=50 stays leak-free" {
    var s = PrefixStore.init(std.testing.allocator, .{
        .min_match_tokens = 3,
        .max_entries = 50,
    });
    defer s.deinit();
    var i: u64 = 0;
    while (i < 1000) : (i += 1) {
        const toks = [_]Token{ @intCast(i % 100), @intCast((i + 1) % 100), @intCast((i + 2) % 100) };
        const pgs = [_]PageId{@intCast(i % 32)};
        try s.insert(i, &toks, &pgs);
    }
    try std.testing.expect(s.count() <= 50);
}

test "pages slice returned is backed by entry-owned memory (stable across lookups)" {
    var s = PrefixStore.init(std.testing.allocator, .{ .min_match_tokens = 3 });
    defer s.deinit();
    try s.insert(1, &[_]Token{ 1, 2, 3, 4 }, &[_]PageId{ 100, 200, 300 });
    const r1 = s.lookup(&[_]Token{ 1, 2, 3, 4 });
    try std.testing.expect(r1.isHit());
    const ptr1 = r1.pages.ptr;

    // A second lookup must return the SAME pointer — PrefixStore does not
    // re-allocate the page list per query.
    const r2 = s.lookup(&[_]Token{ 1, 2, 3, 4 });
    try std.testing.expectEqual(ptr1, r2.pages.ptr);
}
