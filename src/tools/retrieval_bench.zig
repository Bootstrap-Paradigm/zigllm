// retrieval_bench.zig — honest surface for reference analyzer/BM25 and
// production-like vector-store retrieval costs.
//
// This bench keeps two layers in one entrypoint:
//   1. a self-contained reference surface for tokenizer/analyzer + tiny BM25
//   2. a closer-to-production surface that exercises a directory-backed
//      vector-store-shaped path: fp16 persistence, reopen, dense scan,
//      BM25 build, and hybrid retrieval over the persisted collection
//
// What it measures:
//   - tokenization/analyzer overhead on ASCII, CJK, and mixed text
//   - BM25 build/search cost on a small synthetic corpus
//   - dense query vs dense+sparse hybrid retrieval cost
//   - vector-store open/add/reopen/BM25 build cost
//   - vector-store dense scan vs sparse vs hybrid query cost
//   - truthful forward-path harness scaffolding for embedding preparation and
//     provider execution plumbing
//   - live serve-embed-style scheduler/cache/query costs
//   - resident collection search vs reopen-per-query search cost
//   - retrieval quality witnesses for dense hygiene, multilingual punctuation,
//     width folding, CJK rescue, and hybrid complement
//
// What it does not measure:
//   - fake "native" embedding forward claims when the runtime is not wired
//   - HTTP / serve / chat
//   - network / curl / external service tooling
//
// Usage:
//   zig build retrieval-bench --
//     [--suite all|reference|store|forward|serve|quality]
//     [--docs N] [--tokens-per-doc N] [--iters N] [--dim N] [--k N]

const std = @import("std");
const retrieval = @import("retrieval");
const quality_harness = @import("retrieval_quality_harness.zig");

const BenchSuite = enum {
    all,
    reference,
    store,
    forward,
    serve,
    quality,
};

const AnalyzerKind = enum {
    unicode_standard,
};

const AnalyzerSpec = struct {
    kind: AnalyzerKind = .unicode_standard,

    pub fn unicodeStandard() AnalyzerSpec {
        return .{};
    }
};

const TokenCallback = *const fn (ctx: *anyopaque, token: []const u8) anyerror!void;

const Query = struct {
    label: []const u8,
    text: []const u8,
    vec_seed: u32,
};

const Posting = struct {
    doc_idx: u32,
    tf: u32,
};

const Ranked = struct {
    doc_idx: u32,
    score: f32,
};

const DenseVecs = struct {
    storage: []f32,
    slices: [][]const f32,
};

const BenchAccum = struct {
    ms: f64,
    hits_total: usize,
    checksum: usize,
};

const ForwardBenchAccum = struct {
    ms: f64,
    checksum: usize,
    provider_calls: usize,
    tokens_total: u64,
    batch_size: usize,
};

const LiveRagMode = enum {
    dense,
    hybrid,
};

const LiveCollectionBuild = struct {
    fresh_open_ms: f64,
    embed_ms: f64,
    add_ms: f64,
    reopen_ms: f64,
    added: u32,
    skipped_existing: u32,
    rows_total: usize,
    rows_active: usize,
    provider_calls: usize,
    cache_entries: usize,
};

const ascii_words = [_][]const u8{
    "machine", "learning", "retrieval", "hybrid",     "tokenizer", "analyzer", "sparse",   "dense",
    "vector",  "search",   "benchmark", "throughput", "latency",   "corpus",   "document", "query",
};

const cjk_words = [_][]const u8{
    "机器", "学习", "检索", "混合", "分词", "分析", "向量", "召回",
    "语义", "查询", "文档", "性能", "系统", "原则", "干净", "数据",
};

const queries = [_]Query{
    .{ .label = "ascii", .text = "retrieval hybrid tokenizer benchmark", .vec_seed = 11 },
    .{ .label = "cjk", .text = "机器学习 检索 混合 分词", .vec_seed = 23 },
    .{ .label = "mixed", .text = "hybrid 机器学习 retrieval query", .vec_seed = 37 },
};

fn stdoutWrite(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(s) catch {};
}

fn nowNs() i128 {
    return std.time.nanoTimestamp();
}

fn msSince(t0: i128) f64 {
    const dt: i128 = nowNs() - t0;
    return @as(f64, @floatFromInt(dt)) / 1_000_000.0;
}

fn hybridRecallK(k: u32) u32 {
    return if (k > std.math.maxInt(u32) / 4) std.math.maxInt(u32) else k * 4;
}

fn isAsciiWordByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or
        (c >= 'A' and c <= 'Z') or
        (c >= '0' and c <= '9') or
        c == '_';
}

fn utf8Len(first: u8) usize {
    if (first < 0x80) return 1;
    if (first < 0xC2) return 0;
    if (first < 0xE0) return 2;
    if (first < 0xF0) return 3;
    if (first < 0xF5) return 4;
    return 0;
}

fn decodeCodepoint(bytes: []const u8) ?u21 {
    return switch (bytes.len) {
        1 => bytes[0],
        2 => (@as(u21, bytes[0] & 0x1F) << 6) | (bytes[1] & 0x3F),
        3 => (@as(u21, bytes[0] & 0x0F) << 12) | (@as(u21, bytes[1] & 0x3F) << 6) | (bytes[2] & 0x3F),
        4 => (@as(u21, bytes[0] & 0x07) << 18) | (@as(u21, bytes[1] & 0x3F) << 12) | (@as(u21, bytes[2] & 0x3F) << 6) | (bytes[3] & 0x3F),
        else => null,
    };
}

fn lowerAscii(c: u8) u21 {
    return if (c >= 'A' and c <= 'Z') c | 0x20 else c;
}

fn normalizeCodepoint(cp: u21) u21 {
    if (cp == 0x3000) return ' ';

    if (cp >= 0xFF01 and cp <= 0xFF5E) {
        return lowerAscii(@intCast(cp - 0xFEE0));
    }

    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 and cp <= 0xD6) return cp + 32;
    if (cp >= 0xD8 and cp <= 0xDE) return cp + 32;

    if (cp >= 0x391 and cp <= 0x3A1) return cp + 32;
    if (cp >= 0x3A3 and cp <= 0x3AB) return cp + 32;
    if (cp >= 0x410 and cp <= 0x42F) return cp + 32;

    return cp;
}

fn isBoundaryCodepoint(cp: u21) bool {
    if (cp <= 0x7F) {
        return std.ascii.isWhitespace(@intCast(cp)) or std.ascii.isControl(@intCast(cp)) or !isAsciiWordByte(@intCast(cp));
    }

    return switch (cp) {
        0x00A0,
        0x1680,
        0x180E,
        0x2000...0x200A,
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
        0x2010...0x2027,
        0x2030...0x205E,
        0x2E00...0x2E7F,
        0x3001...0x303F,
        0xFE10...0xFE1F,
        0xFE30...0xFE4F,
        0xFF01...0xFF0F,
        0xFF1A...0xFF20,
        0xFF3B...0xFF40,
        0xFF5B...0xFF65,
        => true,
        else => false,
    };
}

fn isHanCodepoint(cp: u21) bool {
    return switch (cp) {
        0x3400...0x4DBF,
        0x4E00...0x9FFF,
        0xF900...0xFAFF,
        0x20000...0x2A6DF,
        0x2A700...0x2B73F,
        0x2B740...0x2B81F,
        0x2B820...0x2CEAF,
        0x2CEB0...0x2EBEF,
        0x30000...0x3134F,
        => true,
        else => false,
    };
}

fn isKanaCodepoint(cp: u21) bool {
    return switch (cp) {
        0x3040...0x309F,
        0x30A0...0x30FF,
        0x31F0...0x31FF,
        0xFF61...0xFF9F,
        => true,
        else => false,
    };
}

fn isHangulCodepoint(cp: u21) bool {
    return switch (cp) {
        0x1100...0x11FF,
        0x3130...0x318F,
        0xA960...0xA97F,
        0xAC00...0xD7AF,
        0xD7B0...0xD7FF,
        => true,
        else => false,
    };
}

fn isSingleCodepointFallback(cp: u21) bool {
    return isHanCodepoint(cp) or isKanaCodepoint(cp) or isHangulCodepoint(cp);
}

fn emitCodepoint(ctx: *anyopaque, cb: TokenCallback, cp: u21) anyerror!void {
    var tmp: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &tmp) catch return;
    try cb(ctx, tmp[0..n]);
}

fn appendCodepoint(allocator: std.mem.Allocator, token: *std.ArrayList(u8), cp: u21) anyerror!void {
    var tmp: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &tmp) catch return;
    try token.appendSlice(allocator, tmp[0..n]);
}

fn flushToken(
    allocator: std.mem.Allocator,
    token: *std.ArrayList(u8),
    drop_if_single_ascii: bool,
    ctx: *anyopaque,
    cb: TokenCallback,
) anyerror!void {
    _ = allocator;
    if (token.items.len == 0) return;
    if (drop_if_single_ascii and token.items.len == 1) {
        token.clearRetainingCapacity();
        return;
    }
    try cb(ctx, token.items);
    token.clearRetainingCapacity();
}

fn unicodeStandard(
    allocator: std.mem.Allocator,
    text: []const u8,
    ctx: *anyopaque,
    cb: TokenCallback,
) anyerror!void {
    var token = std.ArrayList(u8){};
    defer token.deinit(allocator);

    var drop_if_single_ascii = false;
    var pos: usize = 0;
    while (pos < text.len) {
        const first = text[pos];
        const seq_len = utf8Len(first);
        if (seq_len == 0 or pos + seq_len > text.len) {
            try flushToken(allocator, &token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            pos += 1;
            continue;
        }

        const raw = text[pos .. pos + seq_len];
        const cp = decodeCodepoint(raw) orelse {
            try flushToken(allocator, &token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            pos += 1;
            continue;
        };
        pos += seq_len;

        const norm = normalizeCodepoint(cp);
        if (isBoundaryCodepoint(norm)) {
            try flushToken(allocator, &token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            continue;
        }

        if (isSingleCodepointFallback(norm)) {
            try flushToken(allocator, &token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            try emitCodepoint(ctx, cb, norm);
            continue;
        }

        const source_is_ascii_word = cp <= 0x7F and isAsciiWordByte(@intCast(cp));
        if (token.items.len == 0) {
            drop_if_single_ascii = source_is_ascii_word;
        } else if (cp > 0x7F) {
            drop_if_single_ascii = false;
        }
        try appendCodepoint(allocator, &token, norm);
    }

    try flushToken(allocator, &token, drop_if_single_ascii, ctx, cb);
}

const TokenCountCtx = struct {
    count: *usize,
};

fn countTokenCallback(ctx: *anyopaque, _: []const u8) anyerror!void {
    const self: *TokenCountCtx = @ptrCast(@alignCast(ctx));
    self.count.* += 1;
}

fn countTokens(spec: AnalyzerSpec, text: []const u8) usize {
    var count: usize = 0;
    var ctx = TokenCountCtx{ .count = &count };
    forEachToken(std.heap.page_allocator, spec, text, &ctx, countTokenCallback) catch {};
    return count;
}

fn forEachToken(
    allocator: std.mem.Allocator,
    spec: AnalyzerSpec,
    text: []const u8,
    ctx: *anyopaque,
    cb: TokenCallback,
) anyerror!void {
    switch (spec.kind) {
        .unicode_standard => return unicodeStandard(allocator, text, ctx, cb),
    }
}

const BuildCtx = struct {
    alloc: std.mem.Allocator,
    tf: *std.StringHashMap(u32),
    tok_count: *u32,
};

fn buildTokenCallback(ctx: *anyopaque, token: []const u8) anyerror!void {
    const self: *BuildCtx = @ptrCast(@alignCast(ctx));
    self.tok_count.* += 1;
    const gop = try self.tf.getOrPut(token);
    if (!gop.found_existing) {
        gop.key_ptr.* = try self.alloc.dupe(u8, token);
        gop.value_ptr.* = 1;
    } else {
        gop.value_ptr.* += 1;
    }
}

const QueryCtx = struct {
    index: *const SparseIndex,
    acc: *std.AutoHashMap(u32, f32),
    active: ?[]const bool,
};

fn queryTokenCallback(ctx: *anyopaque, token: []const u8) anyerror!void {
    const self: *QueryCtx = @ptrCast(@alignCast(ctx));
    const posting = self.index.postings.get(token) orelse return;
    if (posting.len == 0) return;

    const n: f32 = @floatFromInt(self.index.n_docs);
    const n_t: f32 = @floatFromInt(posting.len);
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

const SparseIndex = struct {
    allocator: std.mem.Allocator,
    analyzer: AnalyzerSpec,
    postings: std.StringHashMap([]Posting),
    doc_len: std.ArrayList(u32),
    n_docs: u32,
    avg_len: f32,
    k1: f32 = 1.2,
    b: f32 = 0.75,

    fn init(allocator: std.mem.Allocator, analyzer: AnalyzerSpec) SparseIndex {
        return .{
            .allocator = allocator,
            .analyzer = analyzer,
            .postings = std.StringHashMap([]Posting).init(allocator),
            .doc_len = .{},
            .n_docs = 0,
            .avg_len = 0.0,
        };
    }

    fn deinit(self: *SparseIndex) void {
        var it = self.postings.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.value_ptr.*);
            self.allocator.free(kv.key_ptr.*);
        }
        self.postings.deinit();
        self.doc_len.deinit(self.allocator);
    }

    fn build(self: *SparseIndex, texts: []const []const u8) anyerror!void {
        {
            var it = self.postings.iterator();
            while (it.next()) |kv| {
                self.allocator.free(kv.value_ptr.*);
                self.allocator.free(kv.key_ptr.*);
            }
            self.postings.clearRetainingCapacity();
            self.doc_len.clearRetainingCapacity();
        }

        try self.doc_len.ensureTotalCapacity(self.allocator, texts.len);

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

        var tf_scratch = std.StringHashMap(u32).init(self.allocator);
        defer {
            var it = tf_scratch.iterator();
            while (it.next()) |kv| self.allocator.free(kv.key_ptr.*);
            tf_scratch.deinit();
        }

        var total_tokens: u64 = 0;
        var n_docs: u32 = 0;

        for (texts, 0..) |text, i| {
            try self.doc_len.append(self.allocator, 0);
            if (text.len == 0) continue;

            var tok_count: u32 = 0;
            var doc_ctx = BuildCtx{ .alloc = self.allocator, .tf = &tf_scratch, .tok_count = &tok_count };
            try forEachToken(self.allocator, self.analyzer, text, &doc_ctx, buildTokenCallback);
            self.doc_len.items[i] = tok_count;
            total_tokens += tok_count;
            if (tok_count > 0) n_docs += 1;

            var tit = tf_scratch.iterator();
            while (tit.next()) |kv| {
                const term = kv.key_ptr.*;
                const tf = kv.value_ptr.*;
                const gop = try builder.getOrPut(term);
                if (!gop.found_existing) {
                    gop.key_ptr.* = try self.allocator.dupe(u8, term);
                    gop.value_ptr.* = .{};
                }
                try gop.value_ptr.*.append(self.allocator, .{
                    .doc_idx = @intCast(i),
                    .tf = tf,
                });
            }

            var kit = tf_scratch.keyIterator();
            while (kit.next()) |k| self.allocator.free(k.*);
            tf_scratch.clearRetainingCapacity();
        }

        var bit = builder.iterator();
        while (bit.next()) |kv| {
            const owned = try kv.value_ptr.toOwnedSlice(self.allocator);
            std.mem.sort(Posting, owned, {}, struct {
                fn lt(_: void, a: Posting, b: Posting) bool {
                    return a.doc_idx < b.doc_idx;
                }
            }.lt);
            const key_copy = try self.allocator.dupe(u8, kv.key_ptr.*);
            try self.postings.put(key_copy, owned);
        }

        self.n_docs = n_docs;
        self.avg_len = if (n_docs > 0)
            @as(f32, @floatFromInt(total_tokens)) / @as(f32, @floatFromInt(n_docs))
        else
            0.0;
    }

    fn search(
        self: *const SparseIndex,
        query_text: []const u8,
        k: u32,
        active: ?[]const bool,
        out_allocator: std.mem.Allocator,
    ) anyerror![]Ranked {
        if (k == 0 or self.n_docs == 0) return &[_]Ranked{};

        var acc = std.AutoHashMap(u32, f32).init(self.allocator);
        defer acc.deinit();

        var qctx = QueryCtx{ .index = self, .acc = &acc, .active = active };
        try forEachToken(self.allocator, self.analyzer, query_text, &qctx, queryTokenCallback);

        var all = try out_allocator.alloc(Ranked, acc.count());
        var it = acc.iterator();
        var i: usize = 0;
        while (it.next()) |kv| : (i += 1) {
            all[i] = .{ .doc_idx = kv.key_ptr.*, .score = kv.value_ptr.* };
        }
        std.mem.sort(Ranked, all, {}, struct {
            fn gt(_: void, a: Ranked, b: Ranked) bool {
                return a.score > b.score;
            }
        }.gt);

        if (all.len <= @as(usize, k)) return all;
        defer out_allocator.free(all);
        const out = try out_allocator.alloc(Ranked, k);
        @memcpy(out, all[0..k]);
        return out;
    }
};

fn genDoc(alloc: std.mem.Allocator, idx: u32, tokens_per_doc: u32) ![]u8 {
    var buf = std.ArrayList(u8){};
    defer buf.deinit(alloc);

    try buf.writer(alloc).print("doc-{d:03} ", .{idx});
    const bank = if ((idx & 1) == 0) ascii_words[0..] else cjk_words[0..];
    const bank_len: u32 = @intCast(bank.len);
    var i: u32 = 0;
    while (i < tokens_per_doc) : (i += 1) {
        const bank_idx = @as(usize, @intCast((idx * 13 + i * 7) % bank_len));
        const word = bank[bank_idx];
        try buf.appendSlice(alloc, word);
        try buf.append(alloc, ' ');
    }
    return try buf.toOwnedSlice(alloc);
}

fn genVec(alloc: std.mem.Allocator, dim: u32, seed: u32) ![]f32 {
    const vec = try alloc.alloc(f32, dim);
    for (vec, 0..) |*v, i| {
        const raw: u32 = (seed * 131 + @as(u32, @intCast(i)) * 17 + 7) % 997;
        v.* = @as(f32, @floatFromInt(raw)) / 997.0;
    }
    return vec;
}

fn buildCorpus(alloc: std.mem.Allocator, docs: u32, tokens_per_doc: u32) ![][]const u8 {
    const corpus = try alloc.alloc([]const u8, docs);
    errdefer alloc.free(corpus);
    for (corpus, 0..) |*slot, i| {
        slot.* = try genDoc(alloc, @intCast(i), tokens_per_doc);
    }
    return corpus;
}

fn freeCorpus(alloc: std.mem.Allocator, corpus: [][]const u8) void {
    for (corpus) |doc| alloc.free(doc);
    alloc.free(corpus);
}

fn buildDenseVectors(alloc: std.mem.Allocator, docs: u32, dim: u32) !DenseVecs {
    const storage = try alloc.alloc(f32, @as(usize, docs) * dim);
    errdefer alloc.free(storage);
    const slices = try alloc.alloc([]const f32, docs);
    errdefer alloc.free(slices);

    for (slices, 0..) |*slot, i| {
        const start = @as(usize, i) * dim;
        const slice = storage[start .. start + dim];
        slot.* = slice;
        for (slice, 0..) |*v, j| {
            const raw: u32 = (@as(u32, @intCast(i)) * 131 + @as(u32, @intCast(j)) * 17 + 7) % 997;
            v.* = @as(f32, @floatFromInt(raw)) / 997.0;
        }
    }

    return .{ .storage = storage, .slices = slices };
}

fn freeDenseVectors(alloc: std.mem.Allocator, vecs: DenseVecs) void {
    alloc.free(vecs.slices);
    alloc.free(vecs.storage);
}

fn freeOwnedTextSlices(alloc: std.mem.Allocator, texts: [][]const u8) void {
    for (texts) |text| alloc.free(text);
    alloc.free(texts);
}

fn buildMissQueries(alloc: std.mem.Allocator, base: []const u8, iters: u32) ![][]const u8 {
    const texts = try alloc.alloc([]const u8, iters);
    errdefer alloc.free(texts);

    var built: usize = 0;
    errdefer {
        for (texts[0..built]) |text| alloc.free(text);
    }

    for (texts, 0..) |*slot, i| {
        slot.* = try std.fmt.allocPrint(alloc, "{s} miss-{d}", .{ base, i });
        built += 1;
    }
    return texts;
}

fn vecHeadChecksum(vec: []const f32) usize {
    if (vec.len == 0) return 0;
    const bits: u32 = @bitCast(vec[0]);
    return @as(usize, bits);
}

fn l2Normalize(v: []f32) void {
    var sq: f32 = 0.0;
    for (v) |x| sq += x * x;
    if (sq <= 0) return;
    const inv = 1.0 / @sqrt(sq);
    for (v) |*x| x.* *= inv;
}

fn dotFp32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var sum: f32 = 0.0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}

fn narrowFp32Fp16(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |x, *y| {
        const h: f16 = @floatCast(x);
        y.* = @bitCast(h);
    }
}

fn widenFp16Fp32(src: []const u16, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |x, *y| {
        const h: f16 = @bitCast(x);
        y.* = @floatCast(h);
    }
}

const BenchStoreAddResult = struct {
    added: u32,
    meta_bytes: u64,
    vector_bytes: u64,
};

const BenchStoreRecord = struct {
    text: []const u8,
    offset: u64,
    deleted: bool = false,
};

const BenchStore = struct {
    allocator: std.mem.Allocator,
    dir_path: []u8,
    n_dim: u32,
    analyzer: AnalyzerSpec,
    records: std.ArrayList(BenchStoreRecord),
    sparse: SparseIndex,
    sparse_dirty: bool,
    meta_file: std.fs.File,
    vectors_file: std.fs.File,

    fn open(
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        n_dim: u32,
        analyzer: AnalyzerSpec,
    ) !*BenchStore {
        const self = try allocator.create(BenchStore);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .dir_path = try allocator.dupe(u8, dir_path),
            .n_dim = n_dim,
            .analyzer = analyzer,
            .records = .{},
            .sparse = SparseIndex.init(allocator, analyzer),
            .sparse_dirty = true,
            .meta_file = undefined,
            .vectors_file = undefined,
        };
        errdefer allocator.free(self.dir_path);

        std.fs.cwd().makePath(dir_path) catch |e| switch (e) {
            error.PathAlreadyExists => {},
            else => return e,
        };

        var dir = try std.fs.cwd().openDir(dir_path, .{});
        defer dir.close();

        self.meta_file = dir.createFile("meta.tsv", .{ .truncate = false, .read = true }) catch |e| switch (e) {
            error.PathAlreadyExists => try dir.openFile("meta.tsv", .{ .mode = .read_write }),
            else => return e,
        };
        errdefer self.meta_file.close();

        self.vectors_file = dir.createFile("vectors.bin", .{ .truncate = false, .read = true }) catch |e| switch (e) {
            error.PathAlreadyExists => try dir.openFile("vectors.bin", .{ .mode = .read_write }),
            else => return e,
        };
        errdefer self.vectors_file.close();

        try self.replayMeta();
        return self;
    }

    fn close(self: *BenchStore) void {
        self.meta_file.close();
        self.vectors_file.close();
        for (self.records.items) |rec| self.allocator.free(rec.text);
        self.records.deinit(self.allocator);
        self.sparse.deinit();
        self.allocator.free(self.dir_path);
        self.allocator.destroy(self);
    }

    fn replayMeta(self: *BenchStore) !void {
        try self.meta_file.seekTo(0);
        const contents = try self.meta_file.readToEndAlloc(self.allocator, 1 << 30);
        defer self.allocator.free(contents);
        if (contents.len == 0) return;

        var lines = std.mem.splitScalar(u8, contents, '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.CorruptBenchStore;
            const offset = try std.fmt.parseInt(u64, line[0..tab], 10);
            const text = line[tab + 1 ..];
            try self.records.append(self.allocator, .{
                .text = try self.allocator.dupe(u8, text),
                .offset = offset,
                .deleted = false,
            });
        }
    }

    fn add(
        self: *BenchStore,
        texts: [][]const u8,
        vectors: []const []const f32,
    ) !BenchStoreAddResult {
        if (texts.len != vectors.len) return error.LengthMismatch;

        const fp16_scratch = try self.allocator.alloc(u16, self.n_dim);
        defer self.allocator.free(fp16_scratch);

        for (texts, vectors) |text, vec| {
            if (vec.len != self.n_dim) return error.NDimMismatch;

            const norm_vec = try self.allocator.alloc(f32, self.n_dim);
            defer self.allocator.free(norm_vec);
            @memcpy(norm_vec, vec);
            l2Normalize(norm_vec);
            narrowFp32Fp16(norm_vec, fp16_scratch);

            const row: u64 = self.records.items.len;
            try self.vectors_file.seekTo(row * self.n_dim * 2);
            try self.vectors_file.writeAll(std.mem.sliceAsBytes(fp16_scratch));

            var buf = std.ArrayList(u8){};
            defer buf.deinit(self.allocator);
            try buf.writer(self.allocator).print("{d}\t{s}\n", .{ row, text });
            try self.meta_file.seekFromEnd(0);
            try self.meta_file.writeAll(buf.items);

            try self.records.append(self.allocator, .{
                .text = try self.allocator.dupe(u8, text),
                .offset = row,
                .deleted = false,
            });
        }

        self.sparse_dirty = true;
        return .{
            .added = @intCast(texts.len),
            .meta_bytes = try self.meta_file.getEndPos(),
            .vector_bytes = try self.vectors_file.getEndPos(),
        };
    }

    fn countTotal(self: *const BenchStore) usize {
        return self.records.items.len;
    }

    fn countActive(self: *const BenchStore) usize {
        var count: usize = 0;
        for (self.records.items) |rec| {
            if (!rec.deleted) count += 1;
        }
        return count;
    }

    fn ensureSparse(self: *BenchStore) !void {
        if (!self.sparse_dirty) return;
        const texts = try self.allocator.alloc([]const u8, self.records.items.len);
        defer self.allocator.free(texts);
        for (self.records.items, 0..) |rec, i| {
            texts[i] = if (rec.deleted) "" else rec.text;
        }
        try self.sparse.build(texts);
        self.sparse_dirty = false;
    }

    fn querySparse(
        self: *BenchStore,
        query_text: []const u8,
        k: u32,
        out_allocator: std.mem.Allocator,
    ) ![]Ranked {
        try self.ensureSparse();
        return self.sparse.search(query_text, k, null, out_allocator);
    }

    fn queryDense(
        self: *BenchStore,
        query_vec: []const f32,
        k: u32,
        out_allocator: std.mem.Allocator,
    ) ![]Ranked {
        if (query_vec.len != self.n_dim) return error.NDimMismatch;
        if (k == 0) return &[_]Ranked{};

        const q = try self.allocator.alloc(f32, self.n_dim);
        defer self.allocator.free(q);
        @memcpy(q, query_vec);
        l2Normalize(q);

        const row_fp16 = try self.allocator.alloc(u16, self.n_dim);
        defer self.allocator.free(row_fp16);
        const row_fp32 = try self.allocator.alloc(f32, self.n_dim);
        defer self.allocator.free(row_fp32);

        const Entry = struct { score: f32, doc_idx: u32 };
        const cmp = struct {
            fn lt(_: void, a: Entry, b: Entry) std.math.Order {
                return std.math.order(a.score, b.score);
            }
        };

        var heap = std.PriorityQueue(Entry, void, cmp.lt).init(self.allocator, {});
        defer heap.deinit();
        try heap.ensureTotalCapacity(k + 1);

        for (self.records.items, 0..) |rec, i| {
            if (rec.deleted) continue;
            try self.vectors_file.seekTo(rec.offset * self.n_dim * 2);
            _ = try self.vectors_file.readAll(std.mem.sliceAsBytes(row_fp16));
            widenFp16Fp32(row_fp16, row_fp32);

            const score = dotFp32(q, row_fp32);
            if (heap.count() < k) {
                try heap.add(.{ .score = score, .doc_idx = @intCast(i) });
            } else if (heap.peek().?.score < score) {
                _ = heap.remove();
                try heap.add(.{ .score = score, .doc_idx = @intCast(i) });
            }
        }

        const n = heap.count();
        var out = try out_allocator.alloc(Ranked, n);
        var j: usize = n;
        while (j > 0) {
            j -= 1;
            const entry = heap.remove();
            out[j] = .{ .doc_idx = entry.doc_idx, .score = entry.score };
        }
        return out;
    }

    fn queryHybrid(
        self: *BenchStore,
        query_vec: []const f32,
        query_text: []const u8,
        k: u32,
        out_allocator: std.mem.Allocator,
    ) ![]Ranked {
        const recall_k = hybridRecallK(k);
        const dense_hits = try self.queryDense(query_vec, recall_k, self.allocator);
        defer self.allocator.free(dense_hits);
        const sparse_hits = try self.querySparse(query_text, recall_k, self.allocator);
        defer self.allocator.free(sparse_hits);
        const lists = [_][]const Ranked{ dense_hits, sparse_hits };
        return rrfFuse(out_allocator, &lists, k);
    }
};

fn benchStoreDense(
    store: *BenchStore,
    query_vec: []const f32,
    limit: u32,
    iters: u32,
    alloc: std.mem.Allocator,
) !BenchAccum {
    var checksum: usize = 0;
    var hits_total: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const hits = try store.queryDense(query_vec, limit, alloc);
        hits_total += hits.len;
        if (hits.len > 0) checksum +%= hits[0].doc_idx;
        alloc.free(hits);
    }
    return .{
        .ms = msSince(t0),
        .hits_total = hits_total,
        .checksum = checksum,
    };
}

fn benchStoreSparse(
    store: *BenchStore,
    query_text: []const u8,
    limit: u32,
    iters: u32,
    alloc: std.mem.Allocator,
) !BenchAccum {
    var checksum: usize = 0;
    var hits_total: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const hits = try store.querySparse(query_text, limit, alloc);
        hits_total += hits.len;
        if (hits.len > 0) checksum +%= hits[0].doc_idx;
        alloc.free(hits);
    }
    return .{
        .ms = msSince(t0),
        .hits_total = hits_total,
        .checksum = checksum,
    };
}

fn benchStoreHybrid(
    store: *BenchStore,
    query_vec: []const f32,
    query_text: []const u8,
    k: u32,
    iters: u32,
    alloc: std.mem.Allocator,
) !BenchAccum {
    var checksum: usize = 0;
    var hits_total: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const hits = try store.queryHybrid(query_vec, query_text, k, alloc);
        hits_total += hits.len;
        if (hits.len > 0) checksum +%= hits[0].doc_idx;
        alloc.free(hits);
    }
    return .{
        .ms = msSince(t0),
        .hits_total = hits_total,
        .checksum = checksum,
    };
}

fn cosineSimilarity(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var dot: f32 = 0;
    var na: f32 = 0;
    var nb: f32 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0) dot / denom else 0;
}

fn topKDense(
    query_vec: []const f32,
    corpus: [][]const f32,
    k: u32,
    out_allocator: std.mem.Allocator,
) ![]Ranked {
    const all = try out_allocator.alloc(Ranked, corpus.len);
    for (corpus, 0..) |vec, i| {
        all[i] = .{
            .doc_idx = @intCast(i),
            .score = cosineSimilarity(query_vec, vec),
        };
    }
    std.mem.sort(Ranked, all, {}, struct {
        fn gt(_: void, a: Ranked, b: Ranked) bool {
            return a.score > b.score;
        }
    }.gt);
    if (all.len <= @as(usize, k)) return all;
    defer out_allocator.free(all);
    const out = try out_allocator.alloc(Ranked, k);
    @memcpy(out, all[0..k]);
    return out;
}

fn rrfFuse(
    allocator: std.mem.Allocator,
    lists: []const []const Ranked,
    k: u32,
) ![]Ranked {
    var acc = std.AutoHashMap(u32, f32).init(allocator);
    defer acc.deinit();

    const rrf_k: f32 = 60.0;
    for (lists) |lst| {
        for (lst, 0..) |entry, i| {
            const rank: f32 = @floatFromInt(i + 1);
            const contrib: f32 = 1.0 / (rrf_k + rank);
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
        fn gt(_: void, a: Ranked, b: Ranked) bool {
            return a.score > b.score;
        }
    }.gt);

    if (all.len <= @as(usize, k)) return all;
    defer allocator.free(all);
    const out = try allocator.alloc(Ranked, k);
    @memcpy(out, all[0..k]);
    return out;
}

fn liveEmbedQueryWithScheduler(
    allocator: std.mem.Allocator,
    scheduler: *retrieval.Scheduler,
    scheduler_scratch: *retrieval.embed_scheduler.Scratch,
    query: []const u8,
    out_vec: []f32,
) !void {
    const prepared = try retrieval.dense_text.prepare(allocator, query);
    defer prepared.deinit(allocator);

    var requests = [_]retrieval.EmbedRequest{retrieval.EmbedRequest.of(prepared.text)};
    var results = [_]retrieval.EmbedResult{.{ .vec = out_vec }};
    try scheduler.embedWithScratch(scheduler_scratch, &requests, &results);
}

fn liveEmbedBatchWithScheduler(
    allocator: std.mem.Allocator,
    scheduler: *retrieval.Scheduler,
    scheduler_scratch: *retrieval.embed_scheduler.Scratch,
    texts: []const []const u8,
    out_vecs: []const []f32,
) !void {
    if (texts.len != out_vecs.len) return error.LengthMismatch;
    if (texts.len == 0) return;

    const prepared = try allocator.alloc(retrieval.DenseTextPrepared, texts.len);
    for (prepared) |*item| item.* = .{ .text = "" };
    defer {
        retrieval.dense_text.deinitBatch(allocator, prepared);
        allocator.free(prepared);
    }
    try retrieval.dense_text.prepareBatch(allocator, texts, prepared);

    const requests = try allocator.alloc(retrieval.EmbedRequest, texts.len);
    defer allocator.free(requests);
    const results = try allocator.alloc(retrieval.EmbedResult, texts.len);
    defer allocator.free(results);

    for (prepared, 0..) |item, i| {
        requests[i] = retrieval.EmbedRequest.of(item.text);
        results[i] = .{ .vec = out_vecs[i] };
    }
    try scheduler.embedWithScratch(scheduler_scratch, requests, results);
}

fn benchLiveEmbedTexts(
    alloc: std.mem.Allocator,
    scheduler: *retrieval.Scheduler,
    scheduler_scratch: *retrieval.embed_scheduler.Scratch,
    texts: []const []const u8,
    scratch: []f32,
) !BenchAccum {
    var checksum: usize = 0;
    const t0 = nowNs();
    for (texts, 0..) |text, i| {
        try liveEmbedQueryWithScheduler(alloc, scheduler, scheduler_scratch, text, scratch);
        checksum +%= vecHeadChecksum(scratch) ^ i;
    }
    return .{
        .ms = msSince(t0),
        .hits_total = texts.len,
        .checksum = checksum,
    };
}

fn benchLiveEmbedRepeated(
    alloc: std.mem.Allocator,
    scheduler: *retrieval.Scheduler,
    scheduler_scratch: *retrieval.embed_scheduler.Scratch,
    text: []const u8,
    scratch: []f32,
    iters: u32,
) !BenchAccum {
    var checksum: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        try liveEmbedQueryWithScheduler(alloc, scheduler, scheduler_scratch, text, scratch);
        checksum +%= vecHeadChecksum(scratch) ^ i;
    }
    return .{
        .ms = msSince(t0),
        .hits_total = iters,
        .checksum = checksum,
    };
}

fn benchLiveCollectionBuild(
    alloc: std.mem.Allocator,
    store_dir: []const u8,
    model_id: []const u8,
    dim: u32,
    scheduler: *retrieval.Scheduler,
    scheduler_scratch: *retrieval.embed_scheduler.Scratch,
    cache: *retrieval.EmbedCache,
    fake: *retrieval.embed_provider.FakeProvider,
    corpus: [][]const u8,
) !LiveCollectionBuild {
    const fresh_open_t0 = nowNs();
    var store = try retrieval.VectorStore.open(alloc, store_dir, .{
        .n_dim = dim,
        .model_id = model_id,
        .create = true,
    });
    const fresh_open_ms = msSince(fresh_open_t0);
    errdefer store.close();

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    const vec_storage = try a.alloc(f32, corpus.len * @as(usize, dim));
    const vecs = try a.alloc([]f32, corpus.len);
    for (vecs, 0..) |*slot, i| {
        const start = i * @as(usize, dim);
        slot.* = vec_storage[start .. start + dim];
    }

    const provider_calls_before = fake.call_count;
    const embed_t0 = nowNs();
    try liveEmbedBatchWithScheduler(a, scheduler, scheduler_scratch, corpus, vecs);
    const embed_ms = msSince(embed_t0);

    const inputs = try a.alloc(retrieval.AddInput, corpus.len);
    for (inputs, 0..) |*input, i| {
        input.* = .{
            .doc_id = "",
            .chunk_idx = 0,
            .text = corpus[i],
        };
    }

    const add_t0 = nowNs();
    const add_res = try store.add(inputs, vecs, a);
    const add_ms = msSince(add_t0);

    store.close();

    const reopen_t0 = nowNs();
    var reopened = try retrieval.VectorStore.open(alloc, store_dir, .{
        .n_dim = dim,
        .model_id = model_id,
        .create = false,
    });
    const reopen_ms = msSince(reopen_t0);
    const rows_total = reopened.countTotal();
    const rows_active = reopened.countActive();
    reopened.close();

    return .{
        .fresh_open_ms = fresh_open_ms,
        .embed_ms = embed_ms,
        .add_ms = add_ms,
        .reopen_ms = reopen_ms,
        .added = add_res.added,
        .skipped_existing = add_res.skipped_existing,
        .rows_total = rows_total,
        .rows_active = rows_active,
        .provider_calls = fake.call_count - provider_calls_before,
        .cache_entries = cache.size(),
    };
}

fn benchLiveStoreResident(
    store: *retrieval.VectorStore,
    query_vec: []const f32,
    query_text: []const u8,
    k: u32,
    iters: u32,
    mode: LiveRagMode,
    alloc: std.mem.Allocator,
) !BenchAccum {
    var checksum: usize = 0;
    var hits_total: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const hits = switch (mode) {
            .dense => try store.query(query_vec, k, null, alloc),
            .hybrid => try store.queryHybrid(query_vec, query_text, k, alloc),
        };
        hits_total += hits.len;
        if (hits.len > 0) checksum +%= hits[0].record_index ^ i;
        alloc.free(hits);
    }
    return .{
        .ms = msSince(t0),
        .hits_total = hits_total,
        .checksum = checksum,
    };
}

fn benchLiveStoreReopen(
    alloc: std.mem.Allocator,
    store_dir: []const u8,
    model_id: []const u8,
    dim: u32,
    query_vec: []const f32,
    query_text: []const u8,
    k: u32,
    iters: u32,
    mode: LiveRagMode,
) !BenchAccum {
    var checksum: usize = 0;
    var hits_total: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        var store = try retrieval.VectorStore.open(alloc, store_dir, .{
            .n_dim = dim,
            .model_id = model_id,
            .create = false,
        });
        const hits = switch (mode) {
            .dense => try store.query(query_vec, k, null, alloc),
            .hybrid => try store.queryHybrid(query_vec, query_text, k, alloc),
        };
        hits_total += hits.len;
        if (hits.len > 0) checksum +%= hits[0].record_index ^ i;
        alloc.free(hits);
        store.close();
    }
    return .{
        .ms = msSince(t0),
        .hits_total = hits_total,
        .checksum = checksum,
    };
}

fn benchTokenizer(spec: AnalyzerSpec, label: []const u8, text: []const u8, iters: u32) !void {
    const tokens_per_iter = countTokens(spec, text);
    var total_tokens: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        var ctx = TokenCountCtx{ .count = &total_tokens };
        try forEachToken(std.heap.page_allocator, spec, text, &ctx, countTokenCallback);
    }
    const total_ms = msSince(t0);
    const ns_per_iter = total_ms * 1_000_000.0 / @as(f64, @floatFromInt(iters));
    const ns_per_token = total_ms * 1_000_000.0 / @as(f64, @floatFromInt(@max(total_tokens, 1)));
    const tok_s = @as(f64, @floatFromInt(@max(total_tokens, 1))) / @max(total_ms / 1000.0, 1e-9);
    stdoutWrite(
        "[tokenizer] {s}: {d} toks/iter, {d} iters, {d:.1} ns/iter, {d:.1} ns/token, {d:.1} tok/s\n",
        .{ label, tokens_per_iter, iters, ns_per_iter, ns_per_token, tok_s },
    );
}

fn benchSparse(
    alloc: std.mem.Allocator,
    corpus: [][]const u8,
    iters: u32,
    k: u32,
) !SparseIndex {
    var idx = SparseIndex.init(alloc, .unicodeStandard());
    const t_build = nowNs();
    try idx.build(corpus);
    const build_ms = msSince(t_build);
    stdoutWrite(
        "[bm25] build: {d} docs -> {d:.2} ms ({d:.2} us/doc)\n",
        .{ corpus.len, build_ms, build_ms * 1000.0 / @as(f64, @floatFromInt(@max(corpus.len, 1))) },
    );

    for (queries) |q| {
        var checksum: usize = 0;
        var hits_total: usize = 0;
        const t0 = nowNs();
        var i: u32 = 0;
        while (i < iters) : (i += 1) {
            const hits = try idx.search(q.text, k, null, alloc);
            hits_total += hits.len;
            if (hits.len > 0) checksum +%= hits[0].doc_idx;
            alloc.free(hits);
        }
        const ms = msSince(t0);
        stdoutWrite(
            "[bm25] search {s}: {d} toks/query, {d} iters, {d:.2} us/query, hits={d}, checksum={d}\n",
            .{ q.label, countTokens(.unicodeStandard(), q.text), iters, ms * 1000.0 / @as(f64, @floatFromInt(iters)), hits_total, checksum },
        );
    }

    return idx;
}

fn benchHybrid(
    alloc: std.mem.Allocator,
    sparse: *const SparseIndex,
    vecs: DenseVecs,
    dim: u32,
    iters: u32,
    k: u32,
) !void {
    for (queries, 0..) |q, qi| {
        const query_vec = try genVec(alloc, dim, q.vec_seed);
        defer alloc.free(query_vec);

        var dense_checksum: usize = 0;
        var dense_hits_total: usize = 0;
        const t_dense = nowNs();
        var i: u32 = 0;
        while (i < iters) : (i += 1) {
            const hits = try topKDense(query_vec, vecs.slices, k, alloc);
            dense_hits_total += hits.len;
            if (hits.len > 0) dense_checksum +%= hits[0].doc_idx;
            alloc.free(hits);
        }
        const dense_ms = msSince(t_dense);

        var sparse_checksum: usize = 0;
        var sparse_hits_total: usize = 0;
        const t_sparse = nowNs();
        i = 0;
        while (i < iters) : (i += 1) {
            const hits = try sparse.search(q.text, k, null, alloc);
            sparse_hits_total += hits.len;
            if (hits.len > 0) sparse_checksum +%= hits[0].doc_idx;
            alloc.free(hits);
        }
        const sparse_ms = msSince(t_sparse);

        var hybrid_checksum: usize = 0;
        var hybrid_hits_total: usize = 0;
        const t_hybrid = nowNs();
        i = 0;
        while (i < iters) : (i += 1) {
            const dense_hits = try topKDense(query_vec, vecs.slices, k * 4, alloc);
            defer alloc.free(dense_hits);
            const sparse_hits = try sparse.search(q.text, k * 4, null, alloc);
            defer alloc.free(sparse_hits);
            const lists = [_][]const Ranked{ dense_hits, sparse_hits };
            const fused = try rrfFuse(alloc, &lists, k);
            hybrid_hits_total += fused.len;
            if (fused.len > 0) hybrid_checksum +%= fused[0].doc_idx;
            alloc.free(fused);
        }
        const hybrid_ms = msSince(t_hybrid);

        stdoutWrite(
            "[hybrid] {s}: dense={d:.2} us/query sparse={d:.2} us/query hybrid={d:.2} us/query delta={d:.2} us/query dense_hits={d} sparse_hits={d} hybrid_hits={d} checksum={d}\n",
            .{
                q.label,
                dense_ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                sparse_ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                hybrid_ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                (hybrid_ms - dense_ms) * 1000.0 / @as(f64, @floatFromInt(iters)),
                dense_hits_total,
                sparse_hits_total,
                hybrid_hits_total,
                hybrid_checksum ^ dense_checksum ^ sparse_checksum ^ qi,
            },
        );
    }
}

fn benchVectorStore(
    alloc: std.mem.Allocator,
    corpus: [][]const u8,
    vecs: DenseVecs,
    dim: u32,
    iters: u32,
    k: u32,
) !void {
    const store_dir = try std.fmt.allocPrint(
        alloc,
        ".retrieval-bench-store-{d}",
        .{nowNs()},
    );
    defer alloc.free(store_dir);
    std.fs.cwd().deleteTree(store_dir) catch {};
    defer std.fs.cwd().deleteTree(store_dir) catch {};

    const t_open_fresh = nowNs();
    var store = try BenchStore.open(alloc, store_dir, dim, .unicodeStandard());
    const open_fresh_ms = msSince(t_open_fresh);

    const t_add = nowNs();
    const add_result = try store.add(corpus, vecs.slices);
    const add_ms = msSince(t_add);

    const rows_total = store.countTotal();
    const rows_active = store.countActive();
    store.close();

    const t_reopen = nowNs();
    store = try BenchStore.open(alloc, store_dir, dim, .unicodeStandard());
    defer store.close();
    const reopen_ms = msSince(t_reopen);

    const t_bm25 = nowNs();
    try store.ensureSparse();
    const bm25_ms = msSince(t_bm25);

    stdoutWrite(
        "[vector-store.build] fresh_open={d:.2} ms add={d:.2} ms ({d:.2} us/doc) reopen={d:.2} ms bm25={d:.2} ms rows={d} active={d} added={d} vectors={d} B meta={d} B\n",
        .{
            open_fresh_ms,
            add_ms,
            add_ms * 1000.0 / @as(f64, @floatFromInt(@max(corpus.len, 1))),
            reopen_ms,
            bm25_ms,
            rows_total,
            rows_active,
            add_result.added,
            add_result.vector_bytes,
            add_result.meta_bytes,
        },
    );

    const recall_k = hybridRecallK(k);
    for (queries, 0..) |q, qi| {
        const query_vec = try genVec(alloc, dim, q.vec_seed);
        defer alloc.free(query_vec);

        const dense = try benchStoreDense(store, query_vec, k, iters, alloc);
        const dense_arm = try benchStoreDense(store, query_vec, recall_k, iters, alloc);
        const sparse = try benchStoreSparse(store, q.text, k, iters, alloc);
        const sparse_arm = try benchStoreSparse(store, q.text, recall_k, iters, alloc);
        const hybrid = try benchStoreHybrid(store, query_vec, q.text, k, iters, alloc);

        stdoutWrite(
            "[vector-store.dense] {s}: topk={d}, {d} iters, {d:.2} us/query, hits={d}, checksum={d}\n",
            .{
                q.label,
                k,
                iters,
                dense.ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                dense.hits_total,
                dense.checksum ^ qi,
            },
        );
        stdoutWrite(
            "[vector-store.dense-arm] {s}: recall_k={d}, {d} iters, {d:.2} us/query, hits={d}, checksum={d}\n",
            .{
                q.label,
                recall_k,
                iters,
                dense_arm.ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                dense_arm.hits_total,
                dense_arm.checksum ^ (qi + 11),
            },
        );
        stdoutWrite(
            "[vector-store.sparse] {s}: topk={d}, {d} iters, {d:.2} us/query, hits={d}, checksum={d}\n",
            .{
                q.label,
                k,
                iters,
                sparse.ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                sparse.hits_total,
                sparse.checksum ^ (qi + 23),
            },
        );
        stdoutWrite(
            "[vector-store.sparse-arm] {s}: recall_k={d}, {d} iters, {d:.2} us/query, hits={d}, checksum={d}\n",
            .{
                q.label,
                recall_k,
                iters,
                sparse_arm.ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                sparse_arm.hits_total,
                sparse_arm.checksum ^ (qi + 37),
            },
        );
        stdoutWrite(
            "[vector-store.hybrid] {s}: topk={d} recall_k={d}, {d} iters, {d:.2} us/query, hits={d}, checksum={d}\n",
            .{
                q.label,
                k,
                recall_k,
                iters,
                hybrid.ms * 1000.0 / @as(f64, @floatFromInt(iters)),
                hybrid.hits_total,
                hybrid.checksum ^ dense_arm.checksum ^ sparse_arm.checksum ^ (qi + 53),
            },
        );
    }
}

fn benchServeLivePath(
    alloc: std.mem.Allocator,
    corpus: [][]const u8,
    dim: u32,
    iters: u32,
    k: u32,
) !void {
    const bench_root = try std.fmt.allocPrint(alloc, ".retrieval-bench-serve-{d}", .{nowNs()});
    defer alloc.free(bench_root);
    std.fs.cwd().deleteTree(bench_root) catch {};
    defer std.fs.cwd().deleteTree(bench_root) catch {};

    const model_id = try std.fmt.allocPrint(alloc, "bench-fake-{d}", .{dim});
    defer alloc.free(model_id);
    const collection_dir = try std.fs.path.join(alloc, &.{ bench_root, "bench" });
    defer alloc.free(collection_dir);
    const cache_filename = try std.fmt.allocPrint(alloc, "embed_{s}.bin", .{model_id});
    defer alloc.free(cache_filename);
    const cache_path = try std.fs.path.join(alloc, &.{ bench_root, "cache", cache_filename });
    defer alloc.free(cache_path);

    var cache = try retrieval.EmbedCache.open(alloc, cache_path, dim, model_id);
    defer cache.close();
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = dim };
    var scheduler = retrieval.Scheduler.init(.{
        .provider = fake.provider(),
        .cache = cache,
        .max_batch = 16,
    });
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(alloc);
    defer scheduler_scratch.deinit();

    const build = try benchLiveCollectionBuild(
        alloc,
        collection_dir,
        model_id,
        dim,
        &scheduler,
        &scheduler_scratch,
        cache,
        &fake,
        corpus,
    );
    stdoutWrite(
        "[serve-embed.collection] fresh_open={d:.2} ms embed_batch={d:.2} ms add={d:.2} ms reopen={d:.2} ms rows={d} active={d} added={d} skipped={d} provider_calls={d} cache_entries={d}\n",
        .{
            build.fresh_open_ms,
            build.embed_ms,
            build.add_ms,
            build.reopen_ms,
            build.rows_total,
            build.rows_active,
            build.added,
            build.skipped_existing,
            build.provider_calls,
            build.cache_entries,
        },
    );

    const miss_texts = try buildMissQueries(alloc, queries[2].text, iters);
    defer freeOwnedTextSlices(alloc, miss_texts);

    const scratch = try alloc.alloc(f32, dim);
    defer alloc.free(scratch);

    const miss_calls_before = fake.call_count;
    const miss_cache_before = cache.size();
    const miss = try benchLiveEmbedTexts(alloc, &scheduler, &scheduler_scratch, miss_texts, scratch);
    stdoutWrite(
        "[serve-embed.embed.miss] {d} iters, {d:.2} us/query, provider_calls={d}, cache_growth={d}, checksum={d}\n",
        .{
            iters,
            miss.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1))),
            fake.call_count - miss_calls_before,
            cache.size() - miss_cache_before,
            miss.checksum,
        },
    );

    try liveEmbedQueryWithScheduler(alloc, &scheduler, &scheduler_scratch, queries[2].text, scratch);
    const hit_calls_before = fake.call_count;
    const hit_cache_before = cache.size();
    const hit = try benchLiveEmbedRepeated(alloc, &scheduler, &scheduler_scratch, queries[2].text, scratch, iters);
    stdoutWrite(
        "[serve-embed.embed.hit] {d} iters, {d:.2} us/query, provider_calls={d}, cache_growth={d}, checksum={d}\n",
        .{
            iters,
            hit.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1))),
            fake.call_count - hit_calls_before,
            cache.size() - hit_cache_before,
            hit.checksum,
        },
    );

    const query_vec = try alloc.alloc(f32, dim);
    defer alloc.free(query_vec);
    try liveEmbedQueryWithScheduler(alloc, &scheduler, &scheduler_scratch, queries[2].text, query_vec);

    var resident = try retrieval.VectorStore.open(alloc, collection_dir, .{
        .n_dim = dim,
        .model_id = model_id,
        .create = false,
    });
    defer resident.close();

    {
        const warm = try resident.query(query_vec, k, null, alloc);
        alloc.free(warm);
    }
    const dense_resident = try benchLiveStoreResident(
        resident,
        query_vec,
        queries[2].text,
        k,
        iters,
        .dense,
        alloc,
    );
    const dense_reopen = try benchLiveStoreReopen(
        alloc,
        collection_dir,
        model_id,
        dim,
        query_vec,
        queries[2].text,
        k,
        iters,
        .dense,
    );
    const dense_resident_us = dense_resident.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1)));
    const dense_reopen_us = dense_reopen.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1)));
    stdoutWrite(
        "[serve-embed.rag.dense] resident={d:.2} us/query reopen={d:.2} us/query delta={d:.2} us/query x={d:.2} hits={d}/{d} checksum={d}\n",
        .{
            dense_resident_us,
            dense_reopen_us,
            dense_reopen_us - dense_resident_us,
            if (dense_resident_us > 0) dense_reopen_us / dense_resident_us else 0.0,
            dense_resident.hits_total,
            dense_reopen.hits_total,
            dense_resident.checksum ^ dense_reopen.checksum,
        },
    );

    {
        const warm = try resident.queryHybrid(query_vec, queries[2].text, k, alloc);
        alloc.free(warm);
    }
    const hybrid_resident = try benchLiveStoreResident(
        resident,
        query_vec,
        queries[2].text,
        k,
        iters,
        .hybrid,
        alloc,
    );
    const hybrid_reopen = try benchLiveStoreReopen(
        alloc,
        collection_dir,
        model_id,
        dim,
        query_vec,
        queries[2].text,
        k,
        iters,
        .hybrid,
    );
    const hybrid_resident_us = hybrid_resident.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1)));
    const hybrid_reopen_us = hybrid_reopen.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1)));
    stdoutWrite(
        "[serve-embed.rag.hybrid] resident={d:.2} us/query reopen={d:.2} us/query delta={d:.2} us/query x={d:.2} hits={d}/{d} checksum={d}\n",
        .{
            hybrid_resident_us,
            hybrid_reopen_us,
            hybrid_reopen_us - hybrid_resident_us,
            if (hybrid_resident_us > 0) hybrid_reopen_us / hybrid_resident_us else 0.0,
            hybrid_resident.hits_total,
            hybrid_reopen.hits_total,
            hybrid_resident.checksum ^ hybrid_reopen.checksum,
        },
    );
}

fn benchForwardPrepareBatch(
    alloc: std.mem.Allocator,
    texts: []const []const u8,
    iters: u32,
) !BenchAccum {
    const prepared = try alloc.alloc(retrieval.DenseTextPrepared, texts.len);
    defer alloc.free(prepared);

    var checksum: usize = 0;
    const t0 = nowNs();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        for (prepared) |*item| item.* = .{ .text = "" };
        try retrieval.dense_text.prepareBatch(alloc, texts, prepared);
        for (prepared, 0..) |item, j| {
            checksum +%= item.text.len ^ i ^ j;
        }
        retrieval.dense_text.deinitBatch(alloc, prepared);
    }

    return .{
        .ms = msSince(t0),
        .hits_total = @as(usize, iters) * texts.len,
        .checksum = checksum,
    };
}

fn benchForwardProviderFake(
    alloc: std.mem.Allocator,
    texts: []const []const u8,
    dim: u32,
    iters: u32,
) !ForwardBenchAccum {
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = dim };
    const provider = fake.provider();

    const prepared = try alloc.alloc(retrieval.DenseTextPrepared, texts.len);
    defer {
        retrieval.dense_text.deinitBatch(alloc, prepared);
        alloc.free(prepared);
    }
    for (prepared) |*item| item.* = .{ .text = "" };
    try retrieval.dense_text.prepareBatch(alloc, texts, prepared);

    const requests = try alloc.alloc(retrieval.EmbedRequest, texts.len);
    defer alloc.free(requests);
    const results = try alloc.alloc(retrieval.EmbedResult, texts.len);
    defer alloc.free(results);
    const jobs = try alloc.alloc(retrieval.EmbedJob, texts.len);
    defer alloc.free(jobs);
    const storage = try alloc.alloc(f32, texts.len * @as(usize, dim));
    defer alloc.free(storage);

    for (prepared, 0..) |item, i| {
        const start = i * @as(usize, dim);
        requests[i] = retrieval.EmbedRequest.of(item.text);
        results[i] = .{ .vec = storage[start .. start + dim] };
    }
    for (requests, results, 0..) |request, *result, i| {
        jobs[i] = .{
            .request = request,
            .result = result,
        };
    }

    const calls_before = fake.call_count;
    var checksum: usize = 0;
    var tokens_total: u64 = 0;
    const t0 = nowNs();
    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        try provider.embed(jobs);
        for (results, 0..) |result, j| {
            tokens_total += result.tokens;
            checksum +%= vecHeadChecksum(result.vec) ^ iter ^ j;
        }
    }

    return .{
        .ms = msSince(t0),
        .checksum = checksum,
        .provider_calls = fake.call_count - calls_before,
        .tokens_total = tokens_total,
        .batch_size = texts.len,
    };
}

fn benchEmbedForwardHarness(
    alloc: std.mem.Allocator,
    corpus: [][]const u8,
    dim: u32,
    iters: u32,
) !void {
    if (corpus.len == 0) {
        stdoutWrite(
            "[embed-forward.status] native_path=unavailable closure=scaffold note=no corpus rows available for harness input\n",
            .{},
        );
        return;
    }

    const batch_size = @min(corpus.len, 8);
    const single_texts = corpus[0..1];
    const batch_texts = corpus[0..batch_size];

    stdoutWrite(
        "[embed-forward.status] native_path=unavailable closure=scaffold measured_path=provider_shell.fake note=no truthful native algebra embedding execute witness in this tree\n",
        .{},
    );

    const prepare = try benchForwardPrepareBatch(alloc, batch_texts, iters);
    stdoutWrite(
        "[embed-forward.prepare] batch={d} {d} iters, {d:.2} us/batch, {d:.2} us/text, texts={d}, checksum={d}\n",
        .{
            batch_texts.len,
            iters,
            prepare.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1))),
            prepare.ms * 1000.0 / @as(f64, @floatFromInt(@max(prepare.hits_total, 1))),
            prepare.hits_total,
            prepare.checksum,
        },
    );

    const single = try benchForwardProviderFake(alloc, single_texts, dim, iters);
    stdoutWrite(
        "[embed-forward.provider.fake.single] batch={d} {d} iters, {d:.2} us/call, {d:.2} us/text, provider_calls={d}, tokens={d}, checksum={d}\n",
        .{
            single.batch_size,
            iters,
            single.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1))),
            single.ms * 1000.0 / @as(f64, @floatFromInt(@max(single.tokens_total, 1))),
            single.provider_calls,
            single.tokens_total,
            single.checksum,
        },
    );

    const batch = try benchForwardProviderFake(alloc, batch_texts, dim, iters);
    stdoutWrite(
        "[embed-forward.provider.fake.batch] batch={d} {d} iters, {d:.2} us/call, {d:.2} us/text, provider_calls={d}, tokens={d}, checksum={d}\n",
        .{
            batch.batch_size,
            iters,
            batch.ms * 1000.0 / @as(f64, @floatFromInt(@max(iters, 1))),
            batch.ms * 1000.0 / @as(f64, @floatFromInt(@max(batch.tokens_total, 1))),
            batch.provider_calls,
            batch.tokens_total,
            batch.checksum,
        },
    );
}

fn benchRetrievalQualityHarness(alloc: std.mem.Allocator) !void {
    const summary = try quality_harness.run(alloc);
    defer summary.deinit(alloc);

    for (summary.results) |result| {
        stdoutWrite(
            "[quality] {s} status={s} dense_top={s} sparse_top={s} hybrid_top={s} note={s}\n",
            .{
                result.name,
                @tagName(result.status),
                result.dense_top orelse "-",
                result.sparse_top orelse "-",
                result.hybrid_top orelse "-",
                result.note,
            },
        );
    }

    stdoutWrite(
        "[quality.summary] passed={d} scaffolded={d} total={d}\n",
        .{
            summary.passed,
            summary.scaffolded,
            summary.results.len,
        },
    );
}

fn parseU32Flag(args: []const []const u8, name: []const u8, default_val: u32) u32 {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], name) and i + 1 < args.len) {
            return std.fmt.parseInt(u32, args[i + 1], 10) catch default_val;
        }
    }
    return default_val;
}

fn hasFlag(args: []const []const u8, name: []const u8) bool {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, name)) return true;
    }
    return false;
}

fn parseSuiteFlag(args: []const []const u8) BenchSuite {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--suite") and i + 1 < args.len) {
            return std.meta.stringToEnum(BenchSuite, args[i + 1]) orelse .all;
        }
    }
    return .all;
}

fn printHelp() void {
    stdoutWrite(
        \\retrieval-bench - reference analyzer/BM25 + vector-store + embed-forward scaffold + quality harness
        \\
        \\Usage:
        \\  zig build retrieval-bench --
        \\    [--suite all|reference|store|forward|serve|quality]
        \\    [--docs N] [--tokens-per-doc N] [--iters N] [--dim N] [--k N]
        \\
        \\Defaults:
        \\  --suite all --docs 128 --tokens-per-doc 48 --iters 2000 --dim 64 --k 8
        \\
        \\Scope:
        \\  - reference tokenizer/analyzer cost on ASCII/CJK/mixed text
        \\  - tiny BM25 build/search and dense+sparse hybrid cost
        \\  - real vector-store open/add/reopen/BM25 build cost
        \\  - truthful embed-forward scaffolds: dense prepare + fake provider shell
        \\  - vector-store dense top-k, dense hybrid-arm, sparse top-k,
        \\    sparse hybrid-arm, and hybrid query cost
        \\  - live serve-embed scheduler/cache query cost and resident-vs-reopen RAG cost
        \\  - retrieval quality witnesses for dense hygiene + hybrid complement
        \\  - no fake native-forward claims, no HTTP, no LLM decode
        \\
    , .{});
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var argv = try std.process.argsWithAllocator(alloc);
    defer argv.deinit();

    _ = argv.next();
    var raw_args = std.ArrayList([]const u8){};
    defer raw_args.deinit(alloc);

    while (argv.next()) |arg| {
        try raw_args.append(alloc, arg);
    }

    if (hasFlag(raw_args.items, "--help") or hasFlag(raw_args.items, "-h")) {
        printHelp();
        return;
    }

    const docs = parseU32Flag(raw_args.items, "--docs", 128);
    const tokens_per_doc = parseU32Flag(raw_args.items, "--tokens-per-doc", 48);
    const iters = parseU32Flag(raw_args.items, "--iters", 2000);
    const dim = parseU32Flag(raw_args.items, "--dim", 64);
    const k = parseU32Flag(raw_args.items, "--k", 8);
    const suite = parseSuiteFlag(raw_args.items);

    const spec = AnalyzerSpec.unicodeStandard();
    stdoutWrite(
        "[retrieval-bench] scope: reference analyzer/BM25 plus production-like vector-store, forward harness, serve-embed retrieval, and quality witnesses\n" ++
            "  suite={s} docs={d} tokens/doc={d} dim={d} iters={d} k={d}\n\n",
        .{ @tagName(suite), docs, tokens_per_doc, dim, iters, k },
    );

    if (suite == .all or suite == .reference) {
        for (queries) |q| {
            try benchTokenizer(spec, q.label, q.text, iters);
        }
    }

    const corpus = try buildCorpus(alloc, docs, tokens_per_doc);
    defer freeCorpus(alloc, corpus);

    const vecs = try buildDenseVectors(alloc, docs, dim);
    defer freeDenseVectors(alloc, vecs);

    if (suite == .all or suite == .reference) {
        var sparse = try benchSparse(alloc, corpus, iters, k);
        defer sparse.deinit();
        try benchHybrid(alloc, &sparse, vecs, dim, iters, k);
    }

    if (suite == .all or suite == .store) {
        try benchVectorStore(alloc, corpus, vecs, dim, iters, k);
    }

    if (suite == .all or suite == .forward) {
        try benchEmbedForwardHarness(alloc, corpus, dim, iters);
    }

    if (suite == .all or suite == .serve) {
        try benchServeLivePath(alloc, corpus, dim, iters, k);
    }

    if (suite == .all or suite == .quality) {
        try benchRetrievalQualityHarness(alloc);
    }
}
