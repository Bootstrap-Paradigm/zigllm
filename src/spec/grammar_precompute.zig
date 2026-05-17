// grammar_precompute.zig — XGrammar-style lazy precomputed token masks
//
// Problem: llama.cpp grammar sampler scans all 152K vocab per step = 0.5ms
// Solution: cache the valid token set per grammar state, reuse on repeat
//
// Approach: lazy cache keyed by accepted token sequence (deterministic state)
// - First encounter of a state: run grammar sampler once, store bitmask
// - Repeat encounter: O(1) bitmask lookup + O(n_vocab/64) mask apply
//
// XGrammar paper: 99.1% of tokens are context-independent for JSON grammar.
// Our prototype showed 1290x speedup on grammar filter step.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

pub const Token = i32;

/// Bitmask of valid tokens for one grammar state.
/// Storage: n_vocab / 64 words (ceil). For 152064 vocab: 2376 u64 words = 19KB per state.
pub const TokenMask = struct {
    bits: []u64,
    n_vocab: usize,
    n_allowed: usize, // cached count of allowed tokens

    pub fn init(alloc: std.mem.Allocator, n_vocab: usize) !TokenMask {
        const n_words = (n_vocab + 63) / 64;
        const bits = try alloc.alloc(u64, n_words);
        @memset(bits, 0);
        return .{ .bits = bits, .n_vocab = n_vocab, .n_allowed = 0 };
    }

    pub fn deinit(self: *TokenMask, alloc: std.mem.Allocator) void {
        alloc.free(self.bits);
    }

    pub fn set(self: *TokenMask, token_id: usize) void {
        self.bits[token_id / 64] |= @as(u64, 1) << @intCast(token_id % 64);
    }

    pub fn isAllowed(self: *const TokenMask, token_id: usize) bool {
        return (self.bits[token_id / 64] & (@as(u64, 1) << @intCast(token_id % 64))) != 0;
    }

    /// Apply mask to logits: set disallowed tokens to -inf.
    /// O(n_vocab/64) bitmask scan — much faster than grammar FSM walk.
    pub fn applyToLogits(self: *const TokenMask, logits: [*]f32) void {
        const neg_inf = -std.math.inf(f32);
        var word: usize = 0;
        while (word < self.bits.len) : (word += 1) {
            if (self.bits[word] == std.math.maxInt(u64)) continue; // all allowed, skip
            const base = word * 64;
            var bit: u6 = 0;
            while (true) : (bit += 1) {
                const idx = base + bit;
                if (idx >= self.n_vocab) break;
                if ((self.bits[word] & (@as(u64, 1) << bit)) == 0) {
                    logits[idx] = neg_inf;
                }
                if (bit == 63) break;
            }
        }
    }

    /// Get the sole allowed token (if exactly 1). Used for deterministic detection.
    pub fn getSoleToken(self: *const TokenMask) ?Token {
        if (self.n_allowed != 1) return null;
        for (self.bits, 0..) |word, wi| {
            if (word != 0) {
                const bit = @ctz(word);
                return @intCast(wi * 64 + bit);
            }
        }
        return null;
    }
};

/// Lazy grammar mask cache.
/// Key: sequence of accepted tokens (deterministic grammar state identifier).
/// Value: precomputed TokenMask for that state.
pub const GrammarCache = struct {
    alloc: std.mem.Allocator,
    n_vocab: usize,

    // Cache: hash of accepted sequence → TokenMask
    // We use a simple approach: hash the last N accepted tokens as the key
    cache: std.AutoHashMapUnmanaged(u64, TokenMask),

    // Stats
    hits: u32,
    misses: u32,
    total_lookups: u32,

    pub fn init(alloc: std.mem.Allocator, n_vocab: usize) GrammarCache {
        return .{
            .alloc = alloc,
            .n_vocab = n_vocab,
            .cache = .{},
            .hits = 0,
            .misses = 0,
            .total_lookups = 0,
        };
    }

    pub fn deinit(self: *GrammarCache) void {
        var it = self.cache.iterator();
        while (it.next()) |entry| {
            var mask = entry.value_ptr.*;
            mask.deinit(self.alloc);
        }
        self.cache.deinit(self.alloc);
    }

    /// Hash a token sequence for cache key.
    fn hashSequence(tokens: []const Token) u64 {
        var h = std.hash.Fnv1a_64.init();
        h.update(std.mem.sliceAsBytes(tokens));
        return h.final();
    }

    /// Look up or compute the valid token mask for the current grammar state.
    /// `accepted` is the full sequence of tokens accepted so far by the grammar.
    /// `grammar_sampler` is the live llama_sampler (grammar type) at current state.
    ///
    /// On cache hit: returns mask without touching grammar sampler. O(1).
    /// On cache miss: runs grammar sampler once on uniform logits, stores result.
    pub fn getOrCompute(
        self: *GrammarCache,
        accepted: []const Token,
        grammar_sampler: *c.llama_sampler,
        td_buf: []c.llama_token_data,
    ) !*const TokenMask {
        self.total_lookups += 1;
        const key = hashSequence(accepted);

        if (self.cache.getPtr(key)) |mask| {
            self.hits += 1;
            return mask;
        }

        // Cache miss: compute mask from grammar sampler
        self.misses += 1;

        var mask = try TokenMask.init(self.alloc, self.n_vocab);
        errdefer mask.deinit(self.alloc);

        // Apply grammar to uniform logits
        for (0..self.n_vocab) |i| {
            td_buf[i] = .{ .id = @intCast(i), .logit = 0.0, .p = 0 };
        }
        var tda: c.llama_token_data_array = .{
            .data = td_buf.ptr,
            .size = self.n_vocab,
            .selected = -1,
            .sorted = false,
        };
        c.llama_sampler_apply(grammar_sampler, @ptrCast(&tda));

        // Collect valid tokens into bitmask
        const neg_inf = -std.math.inf(f32);
        var n_allowed: usize = 0;
        for (0..self.n_vocab) |i| {
            if (td_buf[i].logit > neg_inf) {
                mask.set(i);
                n_allowed += 1;
            }
        }
        mask.n_allowed = n_allowed;

        try self.cache.put(self.alloc, key, mask);
        return self.cache.getPtr(key).?;
    }

    pub fn hitRate(self: *const GrammarCache) f64 {
        if (self.total_lookups == 0) return 0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(self.total_lookups));
    }
};

// ── Tests ──

test "token_mask: basic set and check" {
    const alloc = std.testing.allocator;
    var mask = try TokenMask.init(alloc, 1000);
    defer mask.deinit(alloc);

    mask.set(42);
    mask.set(999);
    mask.n_allowed = 2;

    try std.testing.expect(mask.isAllowed(42));
    try std.testing.expect(mask.isAllowed(999));
    try std.testing.expect(!mask.isAllowed(0));
    try std.testing.expect(!mask.isAllowed(43));
}

test "token_mask: getSoleToken" {
    const alloc = std.testing.allocator;
    var mask = try TokenMask.init(alloc, 100);
    defer mask.deinit(alloc);

    mask.set(7);
    mask.n_allowed = 1;
    try std.testing.expectEqual(@as(?Token, 7), mask.getSoleToken());

    mask.set(8);
    mask.n_allowed = 2;
    try std.testing.expectEqual(@as(?Token, null), mask.getSoleToken());
}

test "grammar_cache: hash consistency" {
    const tokens1 = [_]Token{ 1, 2, 3 };
    const tokens2 = [_]Token{ 1, 2, 3 };
    const tokens3 = [_]Token{ 1, 2, 4 };

    const h1 = GrammarCache.hashSequence(&tokens1);
    const h2 = GrammarCache.hashSequence(&tokens2);
    const h3 = GrammarCache.hashSequence(&tokens3);

    try std.testing.expectEqual(h1, h2);
    try std.testing.expect(h1 != h3);
}
