// cascade_attention.zig — Numerical core of FlashInfer-style cascade attention.
//
// Problem:
//   N requests share a common prefix (system prompt) of length P. Each has a
//   diverging tail of length T_i. Naively we compute attn(Q_i, K[0..P+T_i])
//   for each i, redoing the prefix N times.
//
// Cascade (Ye et al., arXiv:2501.01005 §4.2):
//   1. Compute attn over prefix once:   out_pref[i], lse_pref[i]
//   2. Compute attn over tail per-i:    out_tail[i], lse_tail[i]
//   3. Merge via log-sum-exp correction (numerically equivalent to full attn):
//        lse_m = logsumexp(lse_pref, lse_tail)
//        out_m = exp(lse_pref - lse_m)*out_pref + exp(lse_tail - lse_m)*out_tail
//
// This module implements the *merge*, the *naive reference*, and property
// tests that assert cascade ≡ naive within fp32 epsilon. Phase 1 stays
// numerical (pure Zig); wiring into MFA attention kernel is a separate step.
//
// Complexity we're NOT solving here:
//   - Causal masking across the prefix boundary is trivial because prefix
//     precedes tail in time. Tail queries attend to the full prefix, prefix
//     queries only attend to earlier prefix (handled inside the prefix pass).
//   - Multi-level cascades (shared-within-shared) not in this module.

const std = @import("std");

pub const CascadeError = error{
    DimensionMismatch,
    EmptyInput,
};

/// Merge two partial attention results over the same query Q.
/// Each pass produced (out, lse) where lse = log(sum_j exp(scores_j)).
/// The merge is:
///   w_a = exp(lse_a - lse_max)
///   w_b = exp(lse_b - lse_max)
///   out = (w_a*out_a + w_b*out_b) / (w_a + w_b)
///   lse = lse_max + log(w_a + w_b)
/// This is mathematically equal to computing softmax over the union of tokens.
///
/// out_a, out_b, out_out have length head_dim. lse scalars.
pub fn mergeStates(
    out_a: []const f32,
    lse_a: f32,
    out_b: []const f32,
    lse_b: f32,
    out_out: []f32,
    head_dim: usize,
) CascadeError!f32 {
    if (out_a.len != head_dim or out_b.len != head_dim or out_out.len != head_dim) {
        return error.DimensionMismatch;
    }

    // Handle -inf sentinels for empty halves (no tokens on one side).
    const a_empty = std.math.isNegativeInf(lse_a);
    const b_empty = std.math.isNegativeInf(lse_b);
    if (a_empty and b_empty) return error.EmptyInput;
    if (a_empty) {
        @memcpy(out_out, out_b);
        return lse_b;
    }
    if (b_empty) {
        @memcpy(out_out, out_a);
        return lse_a;
    }

    const lse_max = if (lse_a > lse_b) lse_a else lse_b;
    const w_a = @exp(lse_a - lse_max);
    const w_b = @exp(lse_b - lse_max);
    const w_sum = w_a + w_b;

    var i: usize = 0;
    while (i < head_dim) : (i += 1) {
        out_out[i] = (w_a * out_a[i] + w_b * out_b[i]) / w_sum;
    }
    return lse_max + @log(w_sum);
}

/// Reference: single-head scaled dot-product attention over (Q, K, V).
/// Q: [n_q, head_dim]. K, V: [n_kv, head_dim]. out: [n_q, head_dim].
/// lse_out: [n_q], optional (pass empty slice to skip). scale = 1/sqrt(head_dim).
///
/// Causal: true means query i only attends to kv j where j <= i.
/// When causal is false, all queries attend to all kv entries.
pub fn attentionReference(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    lse_out: []f32,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
) CascadeError!void {
    if (q.len != n_q * head_dim) return error.DimensionMismatch;
    if (k.len != n_kv * head_dim or v.len != n_kv * head_dim) return error.DimensionMismatch;
    if (out.len != n_q * head_dim) return error.DimensionMismatch;

    const write_lse = lse_out.len != 0;
    if (write_lse and lse_out.len != n_q) return error.DimensionMismatch;

    // scratch for scores (one row at a time)
    var scores_buf: [4096]f32 = undefined;
    if (n_kv > scores_buf.len) return error.DimensionMismatch;

    var qi: usize = 0;
    while (qi < n_q) : (qi += 1) {
        const q_row = q[qi * head_dim .. (qi + 1) * head_dim];
        const max_kv = if (causal) qi + 1 else n_kv;

        if (max_kv == 0) {
            @memset(out[qi * head_dim .. (qi + 1) * head_dim], 0);
            if (write_lse) lse_out[qi] = -std.math.inf(f32);
            continue;
        }

        var kj: usize = 0;
        var s_max: f32 = -std.math.inf(f32);
        while (kj < max_kv) : (kj += 1) {
            const k_row = k[kj * head_dim .. (kj + 1) * head_dim];
            var dot: f32 = 0;
            var d: usize = 0;
            while (d < head_dim) : (d += 1) dot += q_row[d] * k_row[d];
            const s = dot * scale;
            scores_buf[kj] = s;
            if (s > s_max) s_max = s;
        }

        var denom: f32 = 0;
        kj = 0;
        while (kj < max_kv) : (kj += 1) {
            scores_buf[kj] = @exp(scores_buf[kj] - s_max);
            denom += scores_buf[kj];
        }

        var d: usize = 0;
        while (d < head_dim) : (d += 1) {
            var acc: f32 = 0;
            kj = 0;
            while (kj < max_kv) : (kj += 1) {
                acc += scores_buf[kj] * v[kj * head_dim + d];
            }
            out[qi * head_dim + d] = acc / denom;
        }

        if (write_lse) lse_out[qi] = s_max + @log(denom);
    }
}

// ================== tests ==================

const testing = std.testing;

fn fillLinspace(buf: []f32, start: f32, step: f32) void {
    var i: usize = 0;
    while (i < buf.len) : (i += 1) buf[i] = start + step * @as(f32, @floatFromInt(i));
}

test "mergeStates handles empty sides via -inf sentinel" {
    var out_a = [_]f32{ 1, 2, 3 };
    var out_b = [_]f32{ 4, 5, 6 };
    var out_m = [_]f32{ 0, 0, 0 };
    const lse = try mergeStates(&out_a, -std.math.inf(f32), &out_b, 0.5, &out_m, 3);
    try testing.expectEqual(@as(f32, 0.5), lse);
    try testing.expectEqualSlices(f32, &out_b, &out_m);
}

test "cascade equals naive on split KV (single query head)" {
    const n_prefix = 7;
    const n_tail = 5;
    const head_dim = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    var q: [1 * 8]f32 = undefined;
    var k_full: [(7 + 5) * 8]f32 = undefined;
    var v_full: [(7 + 5) * 8]f32 = undefined;
    fillLinspace(&q, 0.01, 0.03);
    fillLinspace(&k_full, -0.2, 0.005);
    fillLinspace(&v_full, 0.05, 0.004);

    // naive: attn over the full concatenation
    var out_naive: [1 * 8]f32 = undefined;
    var lse_naive: [1]f32 = undefined;
    try attentionReference(&q, &k_full, &v_full, &out_naive, &lse_naive, 1, n_prefix + n_tail, head_dim, scale, false);

    // cascade: split into prefix [0..7) and tail [7..12)
    var out_pref: [1 * 8]f32 = undefined;
    var lse_pref: [1]f32 = undefined;
    try attentionReference(&q, k_full[0 .. n_prefix * head_dim], v_full[0 .. n_prefix * head_dim], &out_pref, &lse_pref, 1, n_prefix, head_dim, scale, false);

    var out_tail: [1 * 8]f32 = undefined;
    var lse_tail: [1]f32 = undefined;
    try attentionReference(&q, k_full[n_prefix * head_dim ..], v_full[n_prefix * head_dim ..], &out_tail, &lse_tail, 1, n_tail, head_dim, scale, false);

    var out_merged: [1 * 8]f32 = undefined;
    const lse_merged = try mergeStates(&out_pref, lse_pref[0], &out_tail, lse_tail[0], &out_merged, head_dim);

    // lse match
    try testing.expectApproxEqAbs(lse_naive[0], lse_merged, 1e-5);

    // output match
    var i: usize = 0;
    while (i < head_dim) : (i += 1) {
        try testing.expectApproxEqAbs(out_naive[i], out_merged[i], 1e-5);
    }
}

test "cascade equals naive over multiple queries with random data" {
    const n_prefix = 19;
    const n_tail = 11;
    const n_q = 4;
    const head_dim = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    var prng = std.Random.DefaultPrng.init(0xfeedface);
    const r = prng.random();

    var q_buf: [n_q * head_dim]f32 = undefined;
    var k_buf: [(n_prefix + n_tail) * head_dim]f32 = undefined;
    var v_buf: [(n_prefix + n_tail) * head_dim]f32 = undefined;
    for (&q_buf) |*x| x.* = r.float(f32) * 2 - 1;
    for (&k_buf) |*x| x.* = r.float(f32) * 2 - 1;
    for (&v_buf) |*x| x.* = r.float(f32) * 2 - 1;

    var out_naive: [n_q * head_dim]f32 = undefined;
    var lse_naive: [n_q]f32 = undefined;
    try attentionReference(&q_buf, &k_buf, &v_buf, &out_naive, &lse_naive, n_q, n_prefix + n_tail, head_dim, scale, false);

    var out_pref: [n_q * head_dim]f32 = undefined;
    var lse_pref: [n_q]f32 = undefined;
    try attentionReference(&q_buf, k_buf[0 .. n_prefix * head_dim], v_buf[0 .. n_prefix * head_dim], &out_pref, &lse_pref, n_q, n_prefix, head_dim, scale, false);

    var out_tail: [n_q * head_dim]f32 = undefined;
    var lse_tail: [n_q]f32 = undefined;
    try attentionReference(&q_buf, k_buf[n_prefix * head_dim ..], v_buf[n_prefix * head_dim ..], &out_tail, &lse_tail, n_q, n_tail, head_dim, scale, false);

    var out_merged: [n_q * head_dim]f32 = undefined;
    var qi: usize = 0;
    while (qi < n_q) : (qi += 1) {
        _ = try mergeStates(
            out_pref[qi * head_dim .. (qi + 1) * head_dim],
            lse_pref[qi],
            out_tail[qi * head_dim .. (qi + 1) * head_dim],
            lse_tail[qi],
            out_merged[qi * head_dim .. (qi + 1) * head_dim],
            head_dim,
        );
    }

    var i: usize = 0;
    while (i < n_q * head_dim) : (i += 1) {
        try testing.expectApproxEqAbs(out_naive[i], out_merged[i], 1e-4);
    }
}

test "cascade equals naive with causal masking on prefix-only split" {
    // When causal masking is on, tail queries still attend to the FULL prefix,
    // but prefix queries only see earlier prefix. The cascade form only saves
    // work for queries whose position is past the prefix — so we test with
    // queries positioned strictly after the prefix (typical serving case:
    // decode queries at position P, P+1, ... attending back to system prompt).
    const n_prefix = 10;
    const n_tail = 6;
    const n_q = n_tail; // one decode query per tail position
    const head_dim = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    var prng = std.Random.DefaultPrng.init(0xdeadbeef);
    const r = prng.random();

    var q_buf: [n_q * head_dim]f32 = undefined;
    var k_buf: [(n_prefix + n_tail) * head_dim]f32 = undefined;
    var v_buf: [(n_prefix + n_tail) * head_dim]f32 = undefined;
    for (&q_buf) |*x| x.* = r.float(f32) * 2 - 1;
    for (&k_buf) |*x| x.* = r.float(f32) * 2 - 1;
    for (&v_buf) |*x| x.* = r.float(f32) * 2 - 1;

    // Naive: queries are at positions [P, P+1, ..., P+n_q-1] attending
    // causally over full [K_pref || K_tail]. Build the per-query max_kv
    // ourselves via our reference with causal=true — but our causal reference
    // ties query position to kv position starting at 0. To simulate the
    // "queries at positions P..P+n_q" case, we concat K_pref || K_tail and
    // run causal over the full thing, where query row qi corresponds to
    // sequence position P+qi; our reference's causal mask qi -> j<=qi would
    // allow j up to qi only. So we instead splice: treat "query at position
    // P+qi" as a non-causal attention over K[0..P+qi+1], which is the tail
    // up to that point plus the whole prefix.
    var out_naive: [n_q * head_dim]f32 = undefined;
    var qi: usize = 0;
    while (qi < n_q) : (qi += 1) {
        const kv_len: usize = n_prefix + qi + 1;
        var o_row: [head_dim]f32 = undefined;
        var lse_row: [1]f32 = undefined;
        try attentionReference(
            q_buf[qi * head_dim .. (qi + 1) * head_dim],
            k_buf[0 .. kv_len * head_dim],
            v_buf[0 .. kv_len * head_dim],
            &o_row,
            &lse_row,
            1,
            kv_len,
            head_dim,
            scale,
            false,
        );
        @memcpy(out_naive[qi * head_dim .. (qi + 1) * head_dim], &o_row);
    }

    // Cascade: prefix pass uses full prefix for every query (no causal in prefix
    // since tail queries are past it); tail pass is causal within the tail.
    var out_pref: [n_q * head_dim]f32 = undefined;
    var lse_pref: [n_q]f32 = undefined;
    try attentionReference(
        &q_buf,
        k_buf[0 .. n_prefix * head_dim],
        v_buf[0 .. n_prefix * head_dim],
        &out_pref,
        &lse_pref,
        n_q,
        n_prefix,
        head_dim,
        scale,
        false,
    );

    var out_tail: [n_q * head_dim]f32 = undefined;
    var lse_tail: [n_q]f32 = undefined;
    try attentionReference(
        &q_buf,
        k_buf[n_prefix * head_dim ..],
        v_buf[n_prefix * head_dim ..],
        &out_tail,
        &lse_tail,
        n_q,
        n_tail,
        head_dim,
        scale,
        true, // causal within tail
    );

    var out_merged: [n_q * head_dim]f32 = undefined;
    qi = 0;
    while (qi < n_q) : (qi += 1) {
        _ = try mergeStates(
            out_pref[qi * head_dim .. (qi + 1) * head_dim],
            lse_pref[qi],
            out_tail[qi * head_dim .. (qi + 1) * head_dim],
            lse_tail[qi],
            out_merged[qi * head_dim .. (qi + 1) * head_dim],
            head_dim,
        );
    }

    var i: usize = 0;
    while (i < n_q * head_dim) : (i += 1) {
        try testing.expectApproxEqAbs(out_naive[i], out_merged[i], 1e-4);
    }
}
