const std = @import("std");
const retrieval = @import("retrieval");

pub const CaseStatus = enum {
    pass,
    scaffold,
};

pub const CaseResult = struct {
    name: []const u8,
    status: CaseStatus,
    note: []const u8,
    dense_top: ?[]const u8 = null,
    sparse_top: ?[]const u8 = null,
    hybrid_top: ?[]const u8 = null,
};

pub const Summary = struct {
    results: []CaseResult,
    passed: usize,
    scaffolded: usize,

    pub fn deinit(self: Summary, allocator: std.mem.Allocator) void {
        allocator.free(self.results);
    }
};

pub fn run(allocator: std.mem.Allocator) !Summary {
    const case_count: usize = 4;
    const results = try allocator.alloc(CaseResult, case_count);
    errdefer allocator.free(results);

    results[0] = try caseDenseHygieneCanonicalization(allocator);
    results[1] = try caseHybridWidthPunctuationCjkRescue(allocator);
    results[2] = try caseHybridComplement(allocator);
    results[3] = caseNativeEmbeddingScaffold();

    var passed: usize = 0;
    var scaffolded: usize = 0;
    for (results) |result| {
        switch (result.status) {
            .pass => passed += 1,
            .scaffold => scaffolded += 1,
        }
    }

    return .{
        .results = results,
        .passed = passed,
        .scaffolded = scaffolded,
    };
}

const Ranked = retrieval.bm25.Ranked;

fn initUnicodeBm25(allocator: std.mem.Allocator) retrieval.BM25Index {
    if (@hasDecl(retrieval.BM25Index, "initWithAnalyzer")) {
        return retrieval.BM25Index.initWithAnalyzer(
            allocator,
            retrieval.AnalyzerSpec.unicodeStandard(),
        );
    }
    return retrieval.BM25Index.init(
        allocator,
        retrieval.AnalyzerSpec.unicodeStandard(),
    );
}

fn caseDenseHygieneCanonicalization(allocator: std.mem.Allocator) !CaseResult {
    const raw_a = "Ｈｅｌｌｏ，世界！\r\n";
    const raw_b = "Hello,世界!\n";

    const prepared_a = try retrieval.dense_text.prepare(allocator, raw_a);
    defer prepared_a.deinit(allocator);
    const prepared_b = try retrieval.dense_text.prepare(allocator, raw_b);
    defer prepared_b.deinit(allocator);

    if (!std.mem.eql(u8, prepared_a.text, prepared_b.text)) {
        return error.QualityCaseFailed;
    }

    return .{
        .name = "dense-hygiene.canonicalization",
        .status = .pass,
        .note = "width/punctuation/newline variants converge on the dense surface without lexical rewrite",
    };
}

fn caseHybridWidthPunctuationCjkRescue(allocator: std.mem.Allocator) !CaseResult {
    const doc_ids = [_][]const u8{
        "doc-cjk",
        "dense-distractor",
        "other",
    };
    const texts = [_][]const u8{
        "ＡＩ，苹果；科技。",
        "完全无关的笔记",
        "香蕉水果",
    };
    const vec_doc_cjk = [_]f32{ 0.8, 0.6 };
    const vec_dense_distractor = [_]f32{ 1.0, 0.0 };
    const vec_other = [_]f32{ 0.0, 1.0 };
    const dense_docs = [_][]const f32{
        &vec_doc_cjk,
        &vec_dense_distractor,
        &vec_other,
    };
    const query_vec = [_]f32{ 1.0, 0.0 };
    const query_text = "AI, 苹果 科技";

    var sparse = initUnicodeBm25(allocator);
    defer sparse.deinit();
    try sparse.build(&texts);

    const dense_hits = try rankDense(allocator, &query_vec, &dense_docs, 3);
    defer allocator.free(dense_hits);
    const sparse_hits = try rankSparse(allocator, &sparse, query_text, 3);
    defer allocator.free(sparse_hits);
    const hybrid_hits = try fuseHybrid(allocator, dense_hits, sparse_hits, 3);
    defer allocator.free(hybrid_hits);

    if (dense_hits.len == 0 or sparse_hits.len == 0 or hybrid_hits.len == 0) {
        return error.QualityCaseFailed;
    }

    if (!std.mem.eql(u8, doc_ids[dense_hits[0].doc_idx], "dense-distractor")) {
        return error.QualityCaseFailed;
    }
    if (!std.mem.eql(u8, doc_ids[sparse_hits[0].doc_idx], "doc-cjk")) {
        return error.QualityCaseFailed;
    }
    if (!std.mem.eql(u8, doc_ids[hybrid_hits[0].doc_idx], "doc-cjk")) {
        return error.QualityCaseFailed;
    }

    return .{
        .name = "hybrid.width-punct-cjk-rescue",
        .status = .pass,
        .note = "sparse unicode analyzer rescues a CJK punctuation/width variant that dense alone ranks behind a distractor",
        .dense_top = doc_ids[dense_hits[0].doc_idx],
        .sparse_top = doc_ids[sparse_hits[0].doc_idx],
        .hybrid_top = doc_ids[hybrid_hits[0].doc_idx],
    };
}

fn caseHybridComplement(allocator: std.mem.Allocator) !CaseResult {
    const doc_ids = [_][]const u8{
        "dense-only",
        "both",
        "dense-mid",
        "sparse-only",
    };
    const texts = [_][]const u8{
        "banana orchard unrelated",
        "apple platform",
        "network switch fabric",
        "apple ai exact tokens",
    };
    const vec_dense_only = [_]f32{ 1.0, 0.0 };
    const vec_both = [_]f32{ 0.92, 0.38 };
    const vec_dense_mid = [_]f32{ 0.5, 0.8660254 };
    const vec_sparse_only = [_]f32{ 0.0, 1.0 };
    const dense_docs = [_][]const f32{
        &vec_dense_only,
        &vec_both,
        &vec_dense_mid,
        &vec_sparse_only,
    };
    const query_vec = [_]f32{ 1.0, 0.0 };
    const query_text = "apple ai";

    var sparse = initUnicodeBm25(allocator);
    defer sparse.deinit();
    try sparse.build(&texts);

    const dense_hits = try rankDense(allocator, &query_vec, &dense_docs, 4);
    defer allocator.free(dense_hits);
    const sparse_hits = try rankSparse(allocator, &sparse, query_text, 4);
    defer allocator.free(sparse_hits);
    const hybrid_hits = try fuseHybrid(allocator, dense_hits, sparse_hits, 4);
    defer allocator.free(hybrid_hits);

    if (dense_hits.len == 0 or sparse_hits.len == 0 or hybrid_hits.len == 0) {
        return error.QualityCaseFailed;
    }

    if (!std.mem.eql(u8, doc_ids[dense_hits[0].doc_idx], "dense-only")) {
        return error.QualityCaseFailed;
    }
    if (!std.mem.eql(u8, doc_ids[sparse_hits[0].doc_idx], "sparse-only")) {
        return error.QualityCaseFailed;
    }
    if (!std.mem.eql(u8, doc_ids[hybrid_hits[0].doc_idx], "both")) {
        return error.QualityCaseFailed;
    }

    return .{
        .name = "hybrid.complement.both-channel",
        .status = .pass,
        .note = "hybrid RRF promotes a document that is jointly strong on dense and sparse signals over single-channel extremes",
        .dense_top = doc_ids[dense_hits[0].doc_idx],
        .sparse_top = doc_ids[sparse_hits[0].doc_idx],
        .hybrid_top = doc_ids[hybrid_hits[0].doc_idx],
    };
}

fn caseNativeEmbeddingScaffold() CaseResult {
    return .{
        .name = "native-embed.multilingual-quality",
        .status = .scaffold,
        .note = "requires a truthful non-fake embedding provider lane; this harness currently constrains text and hybrid retrieval surfaces only",
    };
}

fn rankDense(
    allocator: std.mem.Allocator,
    query_vec: []const f32,
    docs: []const []const f32,
    k: u32,
) ![]Ranked {
    const all = try allocator.alloc(Ranked, docs.len);
    errdefer allocator.free(all);

    for (docs, 0..) |doc, i| {
        all[i] = .{
            .doc_idx = @intCast(i),
            .score = cosineSimilarity(query_vec, doc),
        };
    }

    std.mem.sort(Ranked, all, {}, struct {
        fn gt(_: void, a: Ranked, b: Ranked) bool {
            return a.score > b.score;
        }
    }.gt);

    if (all.len <= k) return all;
    defer allocator.free(all);
    const out = try allocator.alloc(Ranked, k);
    @memcpy(out, all[0..k]);
    return out;
}

fn rankSparse(
    allocator: std.mem.Allocator,
    index: *const retrieval.BM25Index,
    query_text: []const u8,
    k: u32,
) ![]Ranked {
    const scored = try index.search(query_text, k, null, allocator);
    defer allocator.free(scored);

    const ranked = try allocator.alloc(Ranked, scored.len);
    for (scored, 0..) |hit, i| {
        ranked[i] = .{
            .doc_idx = hit.doc_idx,
            .score = hit.score,
        };
    }
    return ranked;
}

fn fuseHybrid(
    allocator: std.mem.Allocator,
    dense_hits: []const Ranked,
    sparse_hits: []const Ranked,
    k: u32,
) ![]Ranked {
    const lists = [_][]const Ranked{
        dense_hits,
        sparse_hits,
    };
    return retrieval.bm25.rrfFuse(allocator, &lists, k);
}

fn cosineSimilarity(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);

    var dot: f32 = 0.0;
    var na: f32 = 0.0;
    var nb: f32 = 0.0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }

    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) dot / denom else 0.0;
}

const testing = std.testing;

test "quality harness current cases pass or remain scaffolded honestly" {
    const summary = try run(testing.allocator);
    defer summary.deinit(testing.allocator);

    try testing.expectEqual(@as(usize, 4), summary.results.len);
    try testing.expectEqual(@as(usize, 3), summary.passed);
    try testing.expectEqual(@as(usize, 1), summary.scaffolded);

    try testing.expectEqualStrings("dense-only", summary.results[2].dense_top.?);
    try testing.expectEqualStrings("sparse-only", summary.results[2].sparse_top.?);
    try testing.expectEqualStrings("both", summary.results[2].hybrid_top.?);
}
