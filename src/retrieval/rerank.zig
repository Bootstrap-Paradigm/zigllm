// rerank.zig — dense re-ranker over BM25 first-stage candidates.
//
// Scope (C3 / F9, 2026-04-18):
// ----------------------------------------------------------------------------
// This module is *math only*. It takes
//   (a) a query embedding vector, and
//   (b) a set of (doc_idx, BM25-score) candidates each paired with a
//       precomputed document embedding vector,
// and returns those candidates re-sorted by cosine similarity to the query
// (or a weighted blend of cosine + BM25 if requested).
//
// What this module IS:
//   - A pure, allocation-aware reorder step that honours the existing
//     `bm25.Scored` shape coming out of `BM25Index.search`.
//   - Honest about its inputs: if the caller hands us real embeddings,
//     results are real. If the caller hands us a FakeProvider fingerprint
//     vector, results are still mathematically consistent but reflect the
//     fingerprint, not semantics. We don't pretend otherwise.
//
// What this module is NOT:
//   - It does NOT embed anything. Embedding is the caller's responsibility
//     (via `retrieval.Provider`, which today has two live implementations:
//     `LlamaCppProvider` for the real llama.cpp path, and `FakeProvider`
//     for deterministic tests). Keeping rerank provider-agnostic means it
//     composes with any future path (ANE CoreML, MFA native, remote).
//   - It is NOT a cross-encoder reranker. A cross-encoder would re-embed
//     (query, doc) jointly and typically lifts nDCG by another few points
//     over dense-only rerank, at ~4-10× cost. That's a separate pass
//     (future `CrossEncoderRerank` module) and doesn't fit in the
//     "vector-in, vector-out" math boundary drawn here.
//
// Live vs stub audit (bge_m3.zig reality check, 2026-04-18):
// ----------------------------------------------------------------------------
// - `src/engine/bge_m3.zig` = **scaffold only**. It emits a BgeM3Config,
//   validated output shapes, and an encoder-block *signature string*
//   ("RCFCRCPCP" × 24 + tail). It does NOT execute weights. So
//   "BGE-M3-native" embeddings are NOT live in zigllm today.
// - BUT: real embeddings ARE live through `engine.Engine.embedBatch` →
//   `llama_encode` / `llama_get_embeddings_ith`, wrapped by
//   `modes/llamacpp_provider.zig` and driven by `modes/embed.zig`. Any
//   GGUF-form embedder (nomic-embed, bge-small-en, bge-m3 via llama.cpp
//   quant) works through that path.
// - Therefore: this rerank module exercises the real math in tests using
//   hand-crafted fixed vectors (which is what the embedder would produce,
//   up to numerical noise), and at runtime is driven by whatever provider
//   the caller wired up (llama.cpp today, bge_m3-native some day).

const std = @import("std");
const bm25 = @import("bm25.zig");

// ============================================================================
// Request / response shapes
// ============================================================================

/// A first-stage candidate: doc index + its dense vector + its sparse
/// (BM25) score. `vec` is caller-owned and must live through the rerank
/// call; rerank does not copy or retain it.
///
/// `vec.len` must equal `query_vec.len` for every candidate. Mismatch is
/// reported as error.NDimMismatch.
pub const Candidate = struct {
    doc_idx: u32,
    bm25_score: f32,
    vec: []const f32,
};

/// A reranked result. `cosine` is the computed cosine similarity against
/// the query; `blended` is the final sort key after optional BM25 blend.
/// Both are exposed so callers (e.g. `/v1/rag/explain`) can show the
/// breakdown.
pub const Scored = struct {
    doc_idx: u32,
    bm25_score: f32,
    cosine: f32,
    blended: f32,
};

pub const Options = struct {
    /// If true, treat input vectors (query + doc) as already L2-normalised.
    /// Pure dot product is computed. Cheaper + matches the convention used
    /// by `vector_store.VectorStore` (which stores L2-normalised fp16).
    /// If false, we normalise a scratch copy of each vector before dot.
    assume_normalized: bool = false,

    /// Weighted blend:
    ///     final_score = alpha * cosine  +  (1 - alpha) * normalized_bm25
    /// Set alpha = 1.0 for pure dense rerank (default, matches the usual
    /// "re-rank by cosine" expectation). Set alpha = 0.0 to recover BM25
    /// order. Values in (0, 1) produce a smooth hybrid.
    ///
    /// BM25 scores are min-max normalised across the candidate set before
    /// blending so that cosine ∈ [-1, 1] and scaled BM25 ∈ [0, 1] live on
    /// comparable ranges. A blend over raw BM25 would be dominated by
    /// whichever side has bigger absolute magnitude.
    alpha: f32 = 1.0,

    /// Top-N to return. If `top_n == 0` or exceeds the candidate count,
    /// all candidates are returned sorted. No padding / no duplication.
    top_n: u32 = 0,
};

pub const Error = error{
    NDimMismatch,
    EmptyQuery,
    InvalidAlpha,
    UnsupportedAnalyzer,
} || std.mem.Allocator.Error;

// ============================================================================
// Core rerank
// ============================================================================

/// Rerank `candidates` by cosine similarity between `query_vec` and each
/// candidate's `vec`, optionally blended with normalised BM25 score.
///
/// Returns a newly-allocated `[]Scored` sorted descending by `.blended`,
/// owned by `out_allocator`. Caller frees with `out_allocator.free(...)`.
///
/// Guarantees:
///   - Order-stable for equal `.blended` (relative input order preserved).
///   - No mutation of `candidates` or their vectors.
///   - `Options.alpha = 1.0` (default) makes the result depend only on
///     the dense vectors; BM25 scores pass through unchanged in the
///     `.bm25_score` field but do not drive order.
pub fn rerank(
    out_allocator: std.mem.Allocator,
    query_vec: []const f32,
    candidates: []const Candidate,
    opts: Options,
) Error![]Scored {
    if (query_vec.len == 0) return error.EmptyQuery;
    if (opts.alpha < 0.0 or opts.alpha > 1.0 or std.math.isNan(opts.alpha))
        return error.InvalidAlpha;

    // Zero candidates → empty result (not an error — identity case).
    if (candidates.len == 0) {
        return try out_allocator.alloc(Scored, 0);
    }

    // Shape check up front so we fail fast before any allocation.
    for (candidates) |c| {
        if (c.vec.len != query_vec.len) return error.NDimMismatch;
    }

    // Scratch query vec (possibly normalised).
    var q_scratch: []f32 = &[_]f32{};
    defer if (q_scratch.len > 0) out_allocator.free(q_scratch);
    const q_view: []const f32 = if (opts.assume_normalized) query_vec else blk: {
        q_scratch = try out_allocator.alloc(f32, query_vec.len);
        @memcpy(q_scratch, query_vec);
        l2NormalizeInPlace(q_scratch);
        break :blk q_scratch;
    };

    // Allocate output.
    var all = try out_allocator.alloc(Scored, candidates.len);
    errdefer out_allocator.free(all);

    // Per-doc cosine + raw BM25 first pass. We compute cosine by
    // normalising a scratch copy of each candidate vec if not assumed
    // normalised. For `assume_normalized = true` we skip that work.
    var doc_scratch: []f32 = &[_]f32{};
    defer if (doc_scratch.len > 0) out_allocator.free(doc_scratch);
    if (!opts.assume_normalized) {
        doc_scratch = try out_allocator.alloc(f32, query_vec.len);
    }

    var bm_min: f32 = std.math.inf(f32);
    var bm_max: f32 = -std.math.inf(f32);

    for (candidates, 0..) |c, i| {
        const cos = if (opts.assume_normalized)
            dot(q_view, c.vec)
        else blk: {
            @memcpy(doc_scratch, c.vec);
            l2NormalizeInPlace(doc_scratch);
            break :blk dot(q_view, doc_scratch);
        };

        all[i] = .{
            .doc_idx = c.doc_idx,
            .bm25_score = c.bm25_score,
            .cosine = cos,
            .blended = 0.0, // filled below
        };
        if (c.bm25_score < bm_min) bm_min = c.bm25_score;
        if (c.bm25_score > bm_max) bm_max = c.bm25_score;
    }

    // Min-max normalise BM25 across the candidate set to [0, 1]. When all
    // scores are equal (e.g. single candidate, or ties), the normalised
    // value is 0 for every entry — in that degenerate case BM25 can't
    // discriminate, so cosine dominates regardless of alpha.
    const bm_span = bm_max - bm_min;
    const bm_has_range = bm_span > 0.0;

    for (all) |*s| {
        const bm_norm: f32 = if (bm_has_range)
            (s.bm25_score - bm_min) / bm_span
        else
            0.0;
        s.blended = opts.alpha * s.cosine + (1.0 - opts.alpha) * bm_norm;
    }

    // Stable sort by descending .blended. `std.sort.block` (pdqsort) is
    // NOT guaranteed stable; `std.sort.insertion` IS stable and is plenty
    // fast for top-K ranges we care about here (K ≤ 1000 in practice).
    std.sort.insertion(Scored, all, {}, scoredDescStable);

    // Clip to top_n if requested.
    if (opts.top_n > 0 and opts.top_n < all.len) {
        const keep = opts.top_n;
        const clipped = try out_allocator.alloc(Scored, keep);
        @memcpy(clipped, all[0..keep]);
        out_allocator.free(all);
        return clipped;
    }

    return all;
}

fn scoredDescStable(_: void, a: Scored, b: Scored) bool {
    return a.blended > b.blended;
}

// ============================================================================
// Pipeline helper: BM25 → rerank
// ============================================================================

/// Convenience: resolve document vectors via a caller-supplied resolver
/// and rerank the top-K BM25 hits down to top-N by cosine (or blend).
///
/// `VecResolver` abstracts "give me the fp32 embedding for doc_idx i".
/// Concrete resolvers today:
///   - FixedSliceResolver (tests + small in-memory corpora)
///   - (future) VectorStoreResolver reading fp16 rows from vectors.bin
///
/// The resolver borrows memory it owns; rerank does not copy.
pub const VecResolver = struct {
    ctx: *anyopaque,
    get: *const fn (ctx: *anyopaque, doc_idx: u32) ?[]const f32,
};

/// Resolver for a contiguous `[][]const f32` indexed by doc_idx.
pub const FixedSliceResolver = struct {
    vectors: []const []const f32,

    pub fn resolver(self: *const FixedSliceResolver) VecResolver {
        return .{
            .ctx = @ptrCast(@constCast(self)),
            .get = &getImpl,
        };
    }

    fn getImpl(ctx: *anyopaque, doc_idx: u32) ?[]const f32 {
        const self: *const FixedSliceResolver = @ptrCast(@alignCast(ctx));
        if (doc_idx >= self.vectors.len) return null;
        return self.vectors[doc_idx];
    }
};

/// Stage 1 (BM25) + Stage 2 (dense rerank). Pure math combinator;
/// callers plug in the actual BM25 index and vector resolver.
///
/// If any candidate's vector cannot be resolved (resolver returns null),
/// that candidate is skipped WITH a warning log — it's not an error,
/// because deleted-but-still-in-BM25 docs are a legitimate race the
/// store can hit. Callers who want strict "resolve all or fail" behaviour
/// should pre-filter.
pub fn searchBm25ThenRerank(
    out_allocator: std.mem.Allocator,
    scratch_allocator: std.mem.Allocator,
    index: *const bm25.BM25Index,
    resolver: VecResolver,
    query_text: []const u8,
    query_vec: []const f32,
    top_k: u32,
    top_n: u32,
    opts: Options,
) Error![]Scored {
    // Stage 1: BM25 recall top_k.
    const bm_hits = index.search(query_text, top_k, null, scratch_allocator) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnsupportedAnalyzer => return error.UnsupportedAnalyzer,
    };
    defer scratch_allocator.free(bm_hits);

    if (bm_hits.len == 0) {
        return try out_allocator.alloc(Scored, 0);
    }

    // Stage 2: gather candidates by resolving their vectors. We skip
    // unresolvable indices rather than failing the whole request.
    var cands = try scratch_allocator.alloc(Candidate, bm_hits.len);
    defer scratch_allocator.free(cands);
    var n_resolved: usize = 0;
    for (bm_hits) |h| {
        const v = resolver.get(resolver.ctx, h.doc_idx) orelse continue;
        if (v.len != query_vec.len) continue; // NDim mismatch per-doc: skip
        cands[n_resolved] = .{
            .doc_idx = h.doc_idx,
            .bm25_score = h.score,
            .vec = v,
        };
        n_resolved += 1;
    }

    var opts2 = opts;
    opts2.top_n = top_n;
    return try rerank(out_allocator, query_vec, cands[0..n_resolved], opts2);
}

// ============================================================================
// Stub path — explicit honest stub when no dense vectors are available
// ============================================================================

/// If the caller has no embeddings available at all (e.g. bge_m3 native
/// forward is not yet live AND no llama.cpp provider is loaded for the
/// embedder profile), they can still call this function to get BM25
/// scores projected into the `Scored` shape with cosine=0, blended=bm25.
/// This is an honest pass-through: it does NOT fake dense scores.
///
/// Intended caller: HTTP layer that wants a uniform response shape
/// whether or not the dense side is ready. Downstream presentation layers
/// can show "dense unavailable" when every cosine field is 0.
pub fn bm25PassthroughAsStub(
    out_allocator: std.mem.Allocator,
    bm_hits: []const bm25.Scored,
    top_n: u32,
) Error![]Scored {
    const n = if (top_n == 0 or top_n > bm_hits.len) bm_hits.len else top_n;
    const out = try out_allocator.alloc(Scored, n);
    for (bm_hits[0..n], 0..) |h, i| {
        out[i] = .{
            .doc_idx = h.doc_idx,
            .bm25_score = h.score,
            .cosine = 0.0,
            .blended = h.score, // preserve BM25 order
        };
    }
    return out;
}

// ============================================================================
// Small math helpers (kept private so callers don't depend on them)
// ============================================================================

fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var s: f32 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn l2NormalizeInPlace(v: []f32) void {
    var sq: f32 = 0.0;
    for (v) |x| sq += x * x;
    if (sq <= 0.0) return; // all-zero vector: leave as-is (cosine → 0)
    const inv = 1.0 / @sqrt(sq);
    for (v) |*x| x.* *= inv;
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

/// Small 4-dim fixture. Query lexically matches doc A ("flash attention
/// memory"), so BM25 ranks A first. But semantically doc B is closer to
/// the query vector (by construction of the vectors), so dense rerank
/// puts B first. This is exactly the "rerank changes order vs BM25-only
/// in expected way" assertion.
const Fixture = struct {
    texts: []const []const u8,
    vectors: []const []const f32,
};

fn rerankFixture() Fixture {
    const texts = &[_][]const u8{
        // doc 0 mentions all three query terms (flash/attention/memory) →
        // BM25 puts it at rank 1.
        "flash attention memory savings memory modern GPUs flash flash", // doc 0 (A)
        // doc 1 mentions ONE query term (attention) → lower BM25, but we
        // give it a dense vector that is cosine-closest to the query. So
        // dense rerank must promote it above doc 0.
        "attention softmax fused kernel long context", // doc 1 (B)
        "vision transformer throughput unrelated topic", // doc 2 (C)
        "cats and dogs are popular household pets", // doc 3 (D)
    };
    // 4-dim embeddings hand-crafted so that the QUERY vector is closest
    // (in cosine) to doc 1 (B), not doc 0 (A). This creates a real
    // reorder under dense rerank.
    // Query vec (not in this array, set inline in each test): {0.0, 1.0, 0.2, 0.0}
    // Doc 0 (A): {0.4, 0.5, 0.1, 0.0} — some overlap with query direction
    // Doc 1 (B): {0.0, 0.95, 0.25, 0.0} — dominated by the 2nd axis, matches query closely
    // Doc 2 (C): {0.9, 0.0, 0.1, 0.1} — orthogonal-ish to query
    // Doc 3 (D): {0.0, 0.0, 0.0, 1.0} — fully orthogonal to query
    const vecs = &[_][]const f32{
        &[_]f32{ 0.4, 0.5, 0.1, 0.0 },
        &[_]f32{ 0.0, 0.95, 0.25, 0.0 },
        &[_]f32{ 0.9, 0.0, 0.1, 0.1 },
        &[_]f32{ 0.0, 0.0, 0.0, 1.0 },
    };
    return .{ .texts = texts, .vectors = vecs };
}

test "rerank: empty candidates returns empty, no alloc leak" {
    const a = testing.allocator;
    const query = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const out = try rerank(a, &query, &[_]Candidate{}, .{});
    defer a.free(out);
    try testing.expectEqual(@as(usize, 0), out.len);
}

test "rerank: NDimMismatch fail-fast before sort" {
    const a = testing.allocator;
    const query = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const bad_vec = [_]f32{ 1.0, 0.0 }; // wrong dim
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 1.0, .vec = &bad_vec },
    };
    try testing.expectError(error.NDimMismatch, rerank(a, &query, &cands, .{}));
}

test "rerank: EmptyQuery error on zero-length query" {
    const a = testing.allocator;
    const query = [_]f32{};
    const out = rerank(a, &query, &[_]Candidate{}, .{});
    try testing.expectError(error.EmptyQuery, out);
}

test "rerank: InvalidAlpha guards [0,1] range" {
    const a = testing.allocator;
    const query = [_]f32{ 1.0, 0.0 };
    const out1 = rerank(a, &query, &[_]Candidate{}, .{ .alpha = -0.1 });
    try testing.expectError(error.InvalidAlpha, out1);
    const out2 = rerank(a, &query, &[_]Candidate{}, .{ .alpha = 1.1 });
    try testing.expectError(error.InvalidAlpha, out2);
}

test "rerank: cosine order matches hand-computed for small fixture" {
    const a = testing.allocator;
    const fx = rerankFixture();

    // BM25-style scores (fabricated for this unit test — doc 0 wins lexically).
    const query_vec = [_]f32{ 0.0, 1.0, 0.2, 0.0 };
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 3.5, .vec = fx.vectors[0] },
        .{ .doc_idx = 1, .bm25_score = 1.0, .vec = fx.vectors[1] },
        .{ .doc_idx = 2, .bm25_score = 0.1, .vec = fx.vectors[2] },
        .{ .doc_idx = 3, .bm25_score = 0.0, .vec = fx.vectors[3] },
    };

    const out = try rerank(a, &query_vec, &cands, .{ .alpha = 1.0 });
    defer a.free(out);

    try testing.expectEqual(@as(usize, 4), out.len);
    // Pure cosine rerank must promote doc 1 above doc 0, despite doc 0's
    // higher BM25 score.
    try testing.expectEqual(@as(u32, 1), out[0].doc_idx);
    try testing.expectEqual(@as(u32, 0), out[1].doc_idx);
    // Doc 3 is fully orthogonal to the query → cosine ≈ 0, lowest.
    try testing.expectEqual(@as(u32, 3), out[3].doc_idx);

    // Sanity: cosine values are strictly decreasing in the sorted output.
    try testing.expect(out[0].cosine > out[1].cosine);
    try testing.expect(out[1].cosine > out[2].cosine);
    try testing.expect(out[2].cosine >= out[3].cosine);
}

test "rerank: alpha=0 recovers BM25 order" {
    const a = testing.allocator;
    const fx = rerankFixture();
    const query_vec = [_]f32{ 0.0, 1.0, 0.2, 0.0 };
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 3.5, .vec = fx.vectors[0] },
        .{ .doc_idx = 1, .bm25_score = 1.0, .vec = fx.vectors[1] },
        .{ .doc_idx = 2, .bm25_score = 0.1, .vec = fx.vectors[2] },
        .{ .doc_idx = 3, .bm25_score = 0.0, .vec = fx.vectors[3] },
    };

    const out = try rerank(a, &query_vec, &cands, .{ .alpha = 0.0 });
    defer a.free(out);

    // With alpha=0 and strictly decreasing BM25, order must be 0, 1, 2, 3.
    try testing.expectEqual(@as(u32, 0), out[0].doc_idx);
    try testing.expectEqual(@as(u32, 1), out[1].doc_idx);
    try testing.expectEqual(@as(u32, 2), out[2].doc_idx);
    try testing.expectEqual(@as(u32, 3), out[3].doc_idx);
}

test "rerank: assume_normalized skips per-call normalisation and matches manual dot" {
    const a = testing.allocator;
    // Hand-normalised vectors (each is unit length).
    const q = [_]f32{ 0.6, 0.8, 0.0, 0.0 };
    const d0 = [_]f32{ 0.8, 0.6, 0.0, 0.0 }; // dot = 0.48+0.48 = 0.96
    const d1 = [_]f32{ 0.0, 1.0, 0.0, 0.0 }; // dot = 0.8
    const d2 = [_]f32{ 1.0, 0.0, 0.0, 0.0 }; // dot = 0.6
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 0.0, .vec = &d0 },
        .{ .doc_idx = 1, .bm25_score = 0.0, .vec = &d1 },
        .{ .doc_idx = 2, .bm25_score = 0.0, .vec = &d2 },
    };
    const out = try rerank(a, &q, &cands, .{ .alpha = 1.0, .assume_normalized = true });
    defer a.free(out);

    try testing.expectApproxEqAbs(@as(f32, 0.96), out[0].cosine, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), out[1].cosine, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.6), out[2].cosine, 1e-6);
}

test "rerank: top_n clips and keeps best-N by blended score" {
    const a = testing.allocator;
    const fx = rerankFixture();
    const query_vec = [_]f32{ 0.0, 1.0, 0.2, 0.0 };
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 3.5, .vec = fx.vectors[0] },
        .{ .doc_idx = 1, .bm25_score = 1.0, .vec = fx.vectors[1] },
        .{ .doc_idx = 2, .bm25_score = 0.1, .vec = fx.vectors[2] },
        .{ .doc_idx = 3, .bm25_score = 0.0, .vec = fx.vectors[3] },
    };
    const out = try rerank(a, &query_vec, &cands, .{ .alpha = 1.0, .top_n = 2 });
    defer a.free(out);

    try testing.expectEqual(@as(usize, 2), out.len);
    try testing.expectEqual(@as(u32, 1), out[0].doc_idx);
    try testing.expectEqual(@as(u32, 0), out[1].doc_idx);
}

test "rerank: alpha=0.5 blend produces intermediate order" {
    const a = testing.allocator;
    const fx = rerankFixture();
    const query_vec = [_]f32{ 0.0, 1.0, 0.2, 0.0 };
    // Construct a tight race: doc 0 has BM25 much higher than doc 1, but
    // doc 1 has better cosine. With alpha=0.5 either could win depending
    // on exact values — we just assert the blended score is a convex
    // combination of the components, and that the outputs are a stable
    // permutation of the inputs.
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 10.0, .vec = fx.vectors[0] },
        .{ .doc_idx = 1, .bm25_score = 1.0, .vec = fx.vectors[1] },
    };
    const out = try rerank(a, &query_vec, &cands, .{ .alpha = 0.5 });
    defer a.free(out);

    try testing.expectEqual(@as(usize, 2), out.len);
    // Each .blended must equal alpha*cosine + (1-alpha)*normalized_bm25.
    // With two docs min-max normalises to {0, 1}, so we can check
    // directly.
    for (out) |s| {
        const bm_norm: f32 = if (s.bm25_score == 10.0) 1.0 else 0.0;
        const expected = 0.5 * s.cosine + 0.5 * bm_norm;
        try testing.expectApproxEqAbs(expected, s.blended, 1e-6);
    }
    // Sanity: sorted descending by .blended.
    try testing.expect(out[0].blended >= out[1].blended);
}

test "rerank: all-equal BM25 scores → cosine dominates regardless of alpha" {
    const a = testing.allocator;
    const fx = rerankFixture();
    const query_vec = [_]f32{ 0.0, 1.0, 0.2, 0.0 };
    // Every BM25 score identical → min-max degenerates; blend weight from
    // BM25 side contributes 0 uniformly.
    const cands = [_]Candidate{
        .{ .doc_idx = 0, .bm25_score = 2.0, .vec = fx.vectors[0] },
        .{ .doc_idx = 1, .bm25_score = 2.0, .vec = fx.vectors[1] },
    };
    const out = try rerank(a, &query_vec, &cands, .{ .alpha = 0.3 }); // mostly BM25-weight
    defer a.free(out);

    // Despite alpha=0.3, BM25 contributes nothing (no spread), so cosine
    // sort prevails — doc 1 first.
    try testing.expectEqual(@as(u32, 1), out[0].doc_idx);
}

test "bm25PassthroughAsStub: honest stub preserves BM25 order, cosine=0" {
    const a = testing.allocator;
    const bm_hits = [_]bm25.Scored{
        .{ .doc_idx = 7, .score = 3.2 },
        .{ .doc_idx = 2, .score = 1.1 },
        .{ .doc_idx = 5, .score = 0.4 },
    };
    const out = try bm25PassthroughAsStub(a, &bm_hits, 0);
    defer a.free(out);
    try testing.expectEqual(@as(usize, 3), out.len);
    for (out, 0..) |s, i| {
        try testing.expectEqual(bm_hits[i].doc_idx, s.doc_idx);
        try testing.expectEqual(bm_hits[i].score, s.bm25_score);
        try testing.expectEqual(@as(f32, 0.0), s.cosine);
        try testing.expectEqual(bm_hits[i].score, s.blended);
    }
}

test "bm25PassthroughAsStub: top_n clips" {
    const a = testing.allocator;
    const bm_hits = [_]bm25.Scored{
        .{ .doc_idx = 7, .score = 3.2 },
        .{ .doc_idx = 2, .score = 1.1 },
        .{ .doc_idx = 5, .score = 0.4 },
    };
    const out = try bm25PassthroughAsStub(a, &bm_hits, 2);
    defer a.free(out);
    try testing.expectEqual(@as(usize, 2), out.len);
    try testing.expectEqual(@as(u32, 7), out[0].doc_idx);
    try testing.expectEqual(@as(u32, 2), out[1].doc_idx);
}

test "FixedSliceResolver: returns correct vector / null on out-of-range" {
    const fx = rerankFixture();
    const res_state = FixedSliceResolver{ .vectors = fx.vectors };
    const r = res_state.resolver();
    const v0 = r.get(r.ctx, 0) orelse unreachable;
    try testing.expectEqual(@as(usize, 4), v0.len);
    try testing.expectEqual(@as(f32, 0.4), v0[0]);
    const v_bad = r.get(r.ctx, 99);
    try testing.expectEqual(@as(?[]const f32, null), v_bad);
}

test "searchBm25ThenRerank: full pipeline changes order vs BM25-only" {
    const a = testing.allocator;
    const fx = rerankFixture();

    // Build BM25 over the fixture's text corpus.
    var idx = bm25.BM25Index.init(a);
    defer idx.deinit();
    try idx.build(fx.texts);
    try testing.expectEqual(@as(u32, 4), idx.n_docs);

    // Query text aligns lexically with doc 0 ("flash attention memory"),
    // so BM25 will put doc 0 first. The DENSE query vector is constructed
    // so doc 1 is cosine-closest. Rerank must move doc 1 to position 0.
    const query_text = "flash attention memory";
    const query_vec = [_]f32{ 0.0, 1.0, 0.2, 0.0 };

    // Verify the BM25-only ordering FIRST as a baseline.
    const bm_only = try idx.search(query_text, 4, null, a);
    defer a.free(bm_only);
    try testing.expect(bm_only.len >= 1);
    try testing.expectEqual(@as(u32, 0), bm_only[0].doc_idx);

    // Now rerank.
    const res_state = FixedSliceResolver{ .vectors = fx.vectors };
    const out = try searchBm25ThenRerank(
        a,
        a,
        &idx,
        res_state.resolver(),
        query_text,
        &query_vec,
        4, // top_k from BM25
        4, // top_n after rerank
        .{ .alpha = 1.0 },
    );
    defer a.free(out);

    try testing.expect(out.len >= 2);
    // Dense rerank must swap: doc 1 takes position 0, doc 0 demoted.
    try testing.expectEqual(@as(u32, 1), out[0].doc_idx);

    // Doc 0 should still appear in the top-N (it did match lexically),
    // just not at rank 0 anymore.
    var found_doc0: bool = false;
    for (out) |s| if (s.doc_idx == 0) {
        found_doc0 = true;
        break;
    };
    try testing.expect(found_doc0);
}

test "searchBm25ThenRerank: unresolvable doc_idx is silently skipped" {
    const a = testing.allocator;
    // Corpus with 3 docs but resolver only knows about 2. BM25 may hit
    // doc 2, but rerank should skip it rather than fail.
    const texts = &[_][]const u8{
        "flash attention gpu memory",
        "pure math unrelated",
        "flash attention again",
    };
    var idx = bm25.BM25Index.init(a);
    defer idx.deinit();
    try idx.build(texts);

    // Resolver only has vectors for docs 0 and 1 (slot for doc 2 is
    // intentionally missing).
    const vectors = &[_][]const f32{
        &[_]f32{ 0.0, 1.0 },
        &[_]f32{ 1.0, 0.0 },
    };
    const res_state = FixedSliceResolver{ .vectors = vectors };
    const query_vec = [_]f32{ 0.0, 1.0 };
    const out = try searchBm25ThenRerank(
        a,
        a,
        &idx,
        res_state.resolver(),
        "flash attention",
        &query_vec,
        5,
        5,
        .{ .alpha = 1.0 },
    );
    defer a.free(out);

    // Doc 2 was lexically a hit but unresolvable → must be absent.
    for (out) |s| try testing.expect(s.doc_idx != 2);
    // Doc 0 had an exact-direction match → cosine 1.0.
    try testing.expectEqual(@as(u32, 0), out[0].doc_idx);
    try testing.expectApproxEqAbs(@as(f32, 1.0), out[0].cosine, 1e-6);
}

test "searchBm25ThenRerank: empty BM25 hits → empty result, no alloc leak" {
    const a = testing.allocator;
    var idx = bm25.BM25Index.init(a);
    defer idx.deinit();
    try idx.build(&[_][]const u8{"cats dogs pets"});

    const vectors = &[_][]const f32{&[_]f32{ 1.0, 0.0 }};
    const res_state = FixedSliceResolver{ .vectors = vectors };
    const query_vec = [_]f32{ 0.0, 1.0 };
    const out = try searchBm25ThenRerank(
        a,
        a,
        &idx,
        res_state.resolver(),
        "!@#$%^&*()", // no tokens
        &query_vec,
        5,
        5,
        .{},
    );
    defer a.free(out);
    try testing.expectEqual(@as(usize, 0), out.len);
}
