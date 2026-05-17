// bm25.zig — sparse lexical retrieval with BM25 scoring.
//
// Implements the Lucene / Elasticsearch variant:
//
//   score(q, d) = Σ_{t in q}  IDF(t) * tf(t,d) * (k1+1)
//                              ─────────────────────────────────
//                              tf(t,d) + k1 * (1 − b + b · |d|/avgdl)
//
// with smoothed IDF (always non-negative):
//
//   IDF(t) = ln(1 + (N − n_t + 0.5) / (n_t + 0.5))
//
// Defaults match Lucene: k1=1.2, b=0.75.
//
// Tokenization is delegated to `analyzer.zig`. BM25 consumes token streams
// only; lexical normalization can be stronger than dense embedding input,
// but the dense path is not rewritten by this module.
//
// Data layout (all in memory):
//   postings: StringHashMap([]Posting)  term -> list of (doc_idx, tf)
//   doc_len:  []u32                     tokens per doc (indexed by record idx)
//   n_docs:   number of ACTIVE docs
//   avg_len:  mean of doc_len over active docs
//
// The index is rebuilt-from-records on `open()` of the vector store; no
// separate on-disk format. For our v1 scale target (up to ~1M docs × ~500
// tokens) this is ~500 MB of in-memory RAM at worst — acceptable and
// avoids a new file format.

const std = @import("std");
const analyzer_mod = @import("analyzer.zig");

pub const DEFAULT_K1: f32 = 1.2;
pub const DEFAULT_B: f32 = 0.75;
pub const AnalyzerKind = analyzer_mod.AnalyzerKind;
pub const AnalyzerSpec = analyzer_mod.AnalyzerSpec;

pub const Posting = struct {
    doc_idx: u32,
    tf: u32,
};

pub const Scored = struct {
    doc_idx: u32,
    score: f32,
};

pub const BM25Index = struct {
    allocator: std.mem.Allocator,
    analyzer: analyzer_mod.AnalyzerSpec,
    /// term -> heap-allocated posting list, sorted by doc_idx.
    /// StringHashMap keys are heap-owned via dupe; freed on deinit.
    postings: std.StringHashMap([]Posting),
    doc_len: std.ArrayList(u32), // per RECORD index (including deleted docs as 0)
    n_docs: u32,
    avg_len: f32,
    k1: f32,
    b: f32,

    pub fn init(allocator: std.mem.Allocator) BM25Index {
        return initWithAnalyzer(allocator, analyzer_mod.AnalyzerSpec.unicodeStandard());
    }

    pub fn initWithAnalyzer(allocator: std.mem.Allocator, analyzer: analyzer_mod.AnalyzerSpec) BM25Index {
        return .{
            .allocator = allocator,
            .analyzer = analyzer,
            .postings = std.StringHashMap([]Posting).init(allocator),
            .doc_len = .{},
            .n_docs = 0,
            .avg_len = 0.0,
            .k1 = DEFAULT_K1,
            .b = DEFAULT_B,
        };
    }

    pub fn deinit(self: *BM25Index) void {
        var it = self.postings.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.value_ptr.*);
            self.allocator.free(kv.key_ptr.*);
        }
        self.postings.deinit();
        self.doc_len.deinit(self.allocator);
    }

    /// Build the index from scratch.
    /// `texts` indices line up with record indices; pass "" for deleted or
    /// otherwise skipped records so that the `doc_len` array stays
    /// one-to-one with the store's `records.items[i]`.
    ///
    /// Complexity: O(total_tokens + unique_terms). Memory: one posting list
    /// per unique term.
    pub fn build(self: *BM25Index, texts: []const []const u8) !void {
        // Reset
        {
            var it = self.postings.iterator();
            while (it.next()) |kv| {
                self.allocator.free(kv.value_ptr.*);
                self.allocator.free(kv.key_ptr.*);
            }
            self.postings.clearRetainingCapacity();
            self.doc_len.clearRetainingCapacity();
        }

        try self.doc_len.resize(self.allocator, texts.len);
        @memset(self.doc_len.items, 0);
        // We tally into temporary StringHashMap(ArrayList(Posting)) then
        // flatten each term's ArrayList into an owned slice for the public
        // map.
        var builder = std.StringHashMap(std.ArrayList(Posting)).init(self.allocator);
        defer {
            var it = builder.iterator();
            while (it.next()) |kv| {
                var arr = kv.value_ptr.*;
                arr.deinit(self.allocator);
                self.allocator.free(kv.key_ptr.*);
            }
            builder.deinit();
        }

        // Per-doc term-frequency scratch: reuse across docs.
        var tf_scratch = std.StringHashMap(u32).init(self.allocator);
        defer {
            // Free any owned keys left over (shouldn't be any after last doc).
            var it = tf_scratch.iterator();
            while (it.next()) |kv| self.allocator.free(kv.key_ptr.*);
            tf_scratch.deinit();
        }

        var total_tokens: u64 = 0;
        var n_docs: u32 = 0;

        for (texts, 0..) |text, i| {
            if (text.len == 0) continue;

            // Count term frequencies for this doc through the configured
            // analyzer contract.
            const toks = try analyzer_mod.collectTokens(self.allocator, self.analyzer, text);
            defer {
                for (toks) |tok| self.allocator.free(tok);
                self.allocator.free(toks);
            }

            var tok_count: u32 = 0;
            for (toks) |tok| {
                tok_count += 1;
                const gop = try tf_scratch.getOrPut(tok);
                if (!gop.found_existing) {
                    // Own the key — dupe into owner-side memory.
                    gop.key_ptr.* = try self.allocator.dupe(u8, tok);
                    gop.value_ptr.* = 1;
                } else {
                    gop.value_ptr.* += 1;
                }
            }
            self.doc_len.items[i] = tok_count;
            total_tokens += tok_count;
            if (tok_count > 0) n_docs += 1;

            // Flush this doc's terms into the builder map.
            var tit = tf_scratch.iterator();
            while (tit.next()) |kv| {
                const term = kv.key_ptr.*;
                const tf = kv.value_ptr.*;
                const gop = try builder.getOrPut(term);
                if (!gop.found_existing) {
                    // builder owns this term key now; move from tf_scratch
                    // by duping then freeing the scratch key.
                    gop.key_ptr.* = try self.allocator.dupe(u8, term);
                    gop.value_ptr.* = .{};
                }
                try gop.value_ptr.*.append(self.allocator, .{
                    .doc_idx = @intCast(i),
                    .tf = tf,
                });
            }
            // Clear scratch keys; token ownership lives only in this map.
            var kit = tf_scratch.keyIterator();
            while (kit.next()) |k| self.allocator.free(k.*);
            tf_scratch.clearRetainingCapacity();
        }

        // Flatten builder into self.postings. Move keys (not re-dupe).
        var bit = builder.iterator();
        while (bit.next()) |kv| {
            const owned = try kv.value_ptr.toOwnedSlice(self.allocator);
            // Sort each posting list by doc_idx for cache-friendly scans.
            std.mem.sort(Posting, owned, {}, postingLessThan);
            const key_copy = try self.allocator.dupe(u8, kv.key_ptr.*);
            try self.postings.put(key_copy, owned);
        }

        self.n_docs = n_docs;
        self.avg_len = if (n_docs > 0)
            @as(f32, @floatFromInt(total_tokens)) / @as(f32, @floatFromInt(n_docs))
        else
            0.0;
    }

    fn postingLessThan(_: void, a: Posting, b: Posting) bool {
        return a.doc_idx < b.doc_idx;
    }

    /// Score all candidate docs for the query. Returns top-k sorted by
    /// descending score. Zero-score docs are excluded. `active` is an
    /// optional bitmap — if set, only docs where active[doc_idx] is true
    /// are included in results (cheap way to honor store-level deletes).
    pub fn search(
        self: *const BM25Index,
        query_text: []const u8,
        k: u32,
        active: ?[]const bool,
        out_allocator: std.mem.Allocator,
    ) ![]Scored {
        if (k == 0 or self.n_docs == 0) return &[_]Scored{};

        // Accumulate scores per doc in a hashmap to avoid O(N) zero init on
        // sparse queries.
        var acc = std.AutoHashMap(u32, f32).init(self.allocator);
        defer acc.deinit();

        var query_ctx = QueryScoreCtx{
            .index = self,
            .active = active,
            .acc = &acc,
        };
        try analyzer_mod.forEachToken(
            self.allocator,
            self.analyzer,
            query_text,
            &query_ctx,
            QueryScoreCtx.scoreToken,
        );

        // Collect and sort.
        var all = try out_allocator.alloc(Scored, acc.count());
        var it = acc.iterator();
        var i: usize = 0;
        while (it.next()) |kv| : (i += 1) {
            all[i] = .{ .doc_idx = kv.key_ptr.*, .score = kv.value_ptr.* };
        }
        std.mem.sort(Scored, all, {}, scoredDesc);

        if (all.len <= k) return all;
        defer out_allocator.free(all);
        const out = try out_allocator.alloc(Scored, k);
        @memcpy(out, all[0..k]);
        return out;
    }

    fn scoredDesc(_: void, a: Scored, b: Scored) bool {
        return a.score > b.score;
    }

    const QueryScoreCtx = struct {
        index: *const BM25Index,
        active: ?[]const bool,
        acc: *std.AutoHashMap(u32, f32),

        fn scoreToken(raw_ctx: *anyopaque, tok: []const u8) std.mem.Allocator.Error!void {
            const self: *QueryScoreCtx = @ptrCast(@alignCast(raw_ctx));
            const posting = self.index.postings.get(tok) orelse return;
            if (posting.len == 0) return;

            const n: f32 = @floatFromInt(self.index.n_docs);
            const n_t: f32 = @floatFromInt(posting.len);
            // Lucene smoothed IDF (non-negative).
            const idf: f32 = @log(1.0 + (n - n_t + 0.5) / (n_t + 0.5));

            for (posting) |p| {
                if (self.active) |bm| {
                    if (p.doc_idx >= bm.len or !bm[p.doc_idx]) continue;
                }
                const tf: f32 = @floatFromInt(p.tf);
                const dl: f32 = @floatFromInt(self.index.doc_len.items[p.doc_idx]);
                const norm = 1.0 - self.index.b + self.index.b * (dl / @max(self.index.avg_len, 1e-6));
                const term_score = idf * tf * (self.index.k1 + 1.0) / (tf + self.index.k1 * norm);

                const gop = try self.acc.getOrPut(p.doc_idx);
                if (gop.found_existing) {
                    gop.value_ptr.* += term_score;
                } else {
                    gop.value_ptr.* = term_score;
                }
            }
        }
    };
};

// ============================================================================
// Legacy tokenizer helpers
// ============================================================================
// Kept for compatibility tests and historical reference. BM25 build/search
// now go through `analyzer.zig`.

pub const TokenIterator = struct {
    src: []const u8,
    pos: usize,
    /// Buffer for ASCII tokens (lowercased). Lifetime: until next .next() call.
    scratch: [256]u8 = undefined,
    /// Buffer for CJK single-codepoint tokens. Lifetime: until next .next() call.
    cjk_scratch: [4]u8 = undefined,

    pub fn init(text: []const u8) TokenIterator {
        return .{ .src = text, .pos = 0 };
    }

    /// Returns the next token as a slice into one of the internal scratch
    /// buffers. Callers that need to retain the token past the next call
    /// must dupe.
    pub fn next(self: *TokenIterator) ?[]const u8 {
        while (self.pos < self.src.len) {
            const b = self.src[self.pos];

            // Skip ASCII whitespace + punctuation quickly.
            if (b < 0x80) {
                if (!isAsciiWordByte(b)) {
                    self.pos += 1;
                    continue;
                }
                // Gather an ASCII word run.
                const start = self.pos;
                while (self.pos < self.src.len) : (self.pos += 1) {
                    const c = self.src[self.pos];
                    if (c >= 0x80 or !isAsciiWordByte(c)) break;
                }
                const raw = self.src[start..self.pos];
                if (raw.len < 2) continue; // drop 1-char ASCII tokens (matches Lucene default)
                // Lowercase into scratch.
                const n = @min(raw.len, self.scratch.len);
                for (raw[0..n], 0..) |c, i| {
                    self.scratch[i] = if (c >= 'A' and c <= 'Z') c | 0x20 else c;
                }
                return self.scratch[0..n];
            }

            // Multibyte UTF-8. Decode one codepoint to decide CJK vs pass-through.
            const cp_len: usize = utf8Len(b);
            if (cp_len == 0 or self.pos + cp_len > self.src.len) {
                // Malformed UTF-8: skip the byte and keep going.
                self.pos += 1;
                continue;
            }
            const bytes = self.src[self.pos .. self.pos + cp_len];
            const cp = decodeCodepoint(bytes) orelse {
                self.pos += cp_len;
                continue;
            };

            if (isHan(cp)) {
                // One-token-per-Han, as Elastic's `standard` tokenizer does.
                @memcpy(self.cjk_scratch[0..cp_len], bytes);
                self.pos += cp_len;
                return self.cjk_scratch[0..cp_len];
            }

            // Non-Han non-ASCII: treat as word byte, accumulate until next
            // ASCII-punct/whitespace or Han character.
            const start = self.pos;
            self.pos += cp_len;
            while (self.pos < self.src.len) {
                const c = self.src[self.pos];
                if (c < 0x80) {
                    if (!isAsciiWordByte(c)) break;
                    self.pos += 1;
                } else {
                    const nlen = utf8Len(c);
                    if (nlen == 0 or self.pos + nlen > self.src.len) break;
                    const nbytes = self.src[self.pos .. self.pos + nlen];
                    const ncp = decodeCodepoint(nbytes) orelse break;
                    if (isHan(ncp)) break;
                    self.pos += nlen;
                }
            }
            const raw = self.src[start..self.pos];
            if (raw.len < 2) continue;
            // Lowercase ASCII letters within the run; leave multibyte bytes alone.
            const n = @min(raw.len, self.scratch.len);
            for (raw[0..n], 0..) |c, i| {
                self.scratch[i] = if (c >= 'A' and c <= 'Z') c | 0x20 else c;
            }
            return self.scratch[0..n];
        }
        return null;
    }
};

fn isAsciiWordByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or
        (c >= 'A' and c <= 'Z') or
        (c >= '0' and c <= '9') or
        c == '_';
}

fn utf8Len(first: u8) usize {
    if (first < 0x80) return 1;
    if (first < 0xC2) return 0; // invalid continuation / overlong
    if (first < 0xE0) return 2;
    if (first < 0xF0) return 3;
    if (first < 0xF5) return 4;
    return 0;
}

fn decodeCodepoint(bytes: []const u8) ?u32 {
    return switch (bytes.len) {
        1 => bytes[0],
        2 => (@as(u32, bytes[0] & 0x1F) << 6) | (bytes[1] & 0x3F),
        3 => (@as(u32, bytes[0] & 0x0F) << 12) | (@as(u32, bytes[1] & 0x3F) << 6) | (bytes[2] & 0x3F),
        4 => (@as(u32, bytes[0] & 0x07) << 18) | (@as(u32, bytes[1] & 0x3F) << 12) | (@as(u32, bytes[2] & 0x3F) << 6) | (bytes[3] & 0x3F),
        else => null,
    };
}

fn isHan(cp: u32) bool {
    // CJK Unified Ideographs + Extension A.
    return (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0x3400 and cp <= 0x4DBF);
}

// ============================================================================
// Reciprocal Rank Fusion
// ============================================================================

pub const RRF_K: f32 = 60.0;

pub const Ranked = struct {
    doc_idx: u32,
    score: f32,
};

/// Combine N ranked lists via RRF. `lists[i]` is already sorted descending
/// by that ranker's score; RRF uses rank position only, so absolute score
/// ranges across rankers do not need to match.
///
/// Returns a single ranked list, top-k, sorted descending by fused score.
pub fn rrfFuse(
    allocator: std.mem.Allocator,
    lists: []const []const Ranked,
    k: u32,
) ![]Ranked {
    var acc = std.AutoHashMap(u32, f32).init(allocator);
    defer acc.deinit();

    for (lists) |lst| {
        for (lst, 0..) |entry, i| {
            const rank: f32 = @floatFromInt(i + 1);
            const contrib: f32 = 1.0 / (RRF_K + rank);
            const gop = try acc.getOrPut(entry.doc_idx);
            if (gop.found_existing) {
                gop.value_ptr.* += contrib;
            } else {
                gop.value_ptr.* = contrib;
            }
        }
    }

    var all = try allocator.alloc(Ranked, acc.count());
    var it = acc.iterator();
    var i: usize = 0;
    while (it.next()) |kv| : (i += 1) {
        all[i] = .{ .doc_idx = kv.key_ptr.*, .score = kv.value_ptr.* };
    }
    std.mem.sort(Ranked, all, {}, struct {
        fn lt(_: void, a: Ranked, b: Ranked) bool {
            return a.score > b.score;
        }
    }.lt);

    if (all.len <= k) return all;
    defer allocator.free(all);
    const out = try allocator.alloc(Ranked, k);
    @memcpy(out, all[0..k]);
    return out;
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

test "tokenizer: ASCII lowercase + punctuation split" {
    var it = TokenIterator.init("Hello, World! The-quick_brown FOX.");
    const expected = [_][]const u8{ "hello", "world", "the", "quick_brown", "fox" };
    var got_count: usize = 0;
    while (it.next()) |tok| : (got_count += 1) {
        try testing.expectEqualStrings(expected[got_count], tok);
    }
    try testing.expectEqual(expected.len, got_count);
}

test "tokenizer: CJK one char per token" {
    var it = TokenIterator.init("机器学习 model");
    var toks = std.ArrayList([]const u8){};
    defer {
        for (toks.items) |t| testing.allocator.free(t);
        toks.deinit(testing.allocator);
    }
    while (it.next()) |tok| {
        try toks.append(testing.allocator, try testing.allocator.dupe(u8, tok));
    }
    try testing.expectEqual(@as(usize, 5), toks.items.len);
    try testing.expectEqualStrings("机", toks.items[0]);
    try testing.expectEqualStrings("器", toks.items[1]);
    try testing.expectEqualStrings("学", toks.items[2]);
    try testing.expectEqualStrings("习", toks.items[3]);
    try testing.expectEqualStrings("model", toks.items[4]);
}

test "tokenizer: drops 1-char ASCII tokens" {
    var it = TokenIterator.init("I am a student");
    const expected = [_][]const u8{ "am", "student" };
    var n: usize = 0;
    while (it.next()) |tok| : (n += 1) {
        try testing.expectEqualStrings(expected[n], tok);
    }
    try testing.expectEqual(expected.len, n);
}

test "build + search: exact match scores above unrelated docs" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();
    const texts = [_][]const u8{
        "the quick brown fox jumps over the lazy dog",
        "a completely unrelated sentence about cats",
        "flash attention saves memory with online softmax",
    };
    try idx.build(&texts);
    try testing.expectEqual(@as(u32, 3), idx.n_docs);

    const hits = try idx.search("flash attention memory", 3, null, a);
    defer a.free(hits);
    try testing.expect(hits.len >= 1);
    try testing.expectEqual(@as(u32, 2), hits[0].doc_idx);
    try testing.expect(hits[0].score > 1.0);
}

test "search: active bitmap excludes deleted docs" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();
    const texts = [_][]const u8{
        "flash attention memory",
        "flash attention memory",
    };
    try idx.build(&texts);

    const active = [_]bool{ false, true };
    const hits = try idx.search("flash attention", 5, &active, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqual(@as(u32, 1), hits[0].doc_idx);
}

test "search: no query tokens → empty result" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();
    const texts = [_][]const u8{"hello world"};
    try idx.build(&texts);
    const hits = try idx.search("!@#$%^", 5, null, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 0), hits.len);
}

test "search: CJK query matches CJK corpus" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();
    const texts = [_][]const u8{
        "苹果公司是一家科技公司",
        "香蕉是水果",
    };
    try idx.build(&texts);
    const hits = try idx.search("科技公司", 2, null, a);
    defer a.free(hits);
    try testing.expect(hits.len >= 1);
    try testing.expectEqual(@as(u32, 0), hits[0].doc_idx);
}

test "search: repeated query tokens preserve repeated-term scoring" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();
    const texts = [_][]const u8{
        "flash flash attention",
        "flash attention",
        "attention only",
    };
    try idx.build(&texts);

    const hits = try idx.search("flash flash attention", 3, null, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 3), hits.len);
    try testing.expectEqual(@as(u32, 0), hits[0].doc_idx);
    try testing.expectEqual(@as(u32, 1), hits[1].doc_idx);
    try testing.expect(hits[0].score > hits[1].score);
    try testing.expect(hits[1].score > hits[2].score);
}

test "build + search: query and build share the same analyzer contract" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();

    const texts = [_][]const u8{
        "ＡＢＣ，ｶﾞｯﾂﾎﾟｰｽﾞ 한글",
        "completely unrelated",
    };
    try idx.build(&texts);

    const hits = try idx.search("abc ガッツポーズ 한 글", 2, null, a);
    defer a.free(hits);
    try testing.expect(hits.len >= 1);
    try testing.expectEqual(@as(u32, 0), hits[0].doc_idx);
}

test "RRF: fuses two ranked lists sensibly" {
    const a = testing.allocator;
    const dense = [_]Ranked{
        .{ .doc_idx = 0, .score = 0.9 },
        .{ .doc_idx = 1, .score = 0.7 },
        .{ .doc_idx = 2, .score = 0.5 },
    };
    const sparse = [_]Ranked{
        .{ .doc_idx = 2, .score = 5.0 },
        .{ .doc_idx = 0, .score = 3.0 },
        .{ .doc_idx = 3, .score = 1.0 },
    };
    const both_d: []const Ranked = &dense;
    const both_s: []const Ranked = &sparse;
    const lists = [_][]const Ranked{ both_d, both_s };
    const fused = try rrfFuse(a, &lists, 4);
    defer a.free(fused);

    // doc 0 appears at rank 1 in dense and rank 2 in sparse → highest fused
    try testing.expectEqual(@as(u32, 0), fused[0].doc_idx);
    // doc 2 appears at rank 3 dense and rank 1 sparse → second
    try testing.expectEqual(@as(u32, 2), fused[1].doc_idx);
}

test "empty corpus: search returns empty, no panic" {
    const a = testing.allocator;
    var idx = BM25Index.initWithAnalyzer(a, analyzer_mod.AnalyzerSpec.unicodeStandard());
    defer idx.deinit();
    try idx.build(&[_][]const u8{});
    const hits = try idx.search("anything", 5, null, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 0), hits.len);
}
