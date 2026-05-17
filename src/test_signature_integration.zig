// test_signature_integration.zig — Wave 8.3 correctness-parity gate.
//
// Proves: the new signature-hash dispatch path (`matchBySignature`) returns
// the same KernelId multiset as the existing shape-dispatch path
// (`matchByShape` → `SignatureIndex.lookupExact` + platform filter) on every
// (signature, target) pair in a realistic corpus.
//
// If this file is green, the bench harness's `correctness_diffs` counter MUST
// be 0 — the bench is a latency measurement on top of a correctness-proven
// equivalence. If this file is ever red, the signature path ships a bug; the
// wave 8.3 decision reverts to "archive".
//
// Run: `zig test src/test_signature_integration.zig` from experiments/zigllm/.
//
// Tests follow the S1..S10 schedule in the Wave 8.3 plan mandate. Each test
// invokes both paths on the SAME input and asserts bit-equivalent results
// (modulo KernelId ordering — we canonicalize by sorting before compare).

const std = @import("std");
const registry_mod = @import("kernel_registry.zig");
const algebra_match = @import("ir/pass/algebra_match.zig");
const signature_mod = @import("ir/pass/signature.zig");

// ---- Helpers ---------------------------------------------------------------

/// Sort a KernelId slice in ascending order so multiset equality is a
/// straightforward `std.mem.eql` after this call.
fn sortIds(ids: []algebra_match.KernelId) void {
    std.mem.sort(algebra_match.KernelId, ids, {}, std.sort.asc(algebra_match.KernelId));
}

/// The corpus of test signatures. Drawn from the canonical list in
/// 127_kernel_algebra_compiler.md §4 + the shipped `kernel_schema/kernels/*`
/// directory. 20+ entries cover all 5-case chars + realistic multi-char
/// fused signatures.
const TEST_SIGNATURES = [_][]const u8{
    // Single-char (6 math classes)
    "C",  // contraction (gemm, mla_absorption, ane_gemm, ...)
    "R",  // reduction (rms_norm, layer_norm, softmax, topk, fused_rms_residual)
    "P",  // pointwise (gelu, silu, cast, swiglu, ...)
    "T",  // permutation (rotary_embedding)
    "D",  // datadep (embedding, scatter_gather)
    "F",  // fused (flash_attention, mfa_flash_attention, paged_attention, ssm_scan, rwkv_wkv)
    // 2-char composites from canon 127:118-125
    "CP",
    "RP",
    "CR",
    "PP",
    // 3-char contiguous
    "CRC",    // attention pattern
    "CRP",    // matmul → rms → silu
    "RPC",
    "PCP",
    // Longer / fused-shape
    "CRCP",
    "RPCPCP", // fused_rms_gate_up
    "CCC",    // stacked GEMMs
    "RRPP",   // layer_norm shape
    "CPCP",
    "CRCPF",
    // Adversarial (should not match anything → both paths return empty)
    "Z",
    "XYZ",
    "QQ",
};

const TARGETS = [_]algebra_match.Target{ .metal, .cuda, .cpu, .ane, .any };

fn assertSameKernels(
    allocator: std.mem.Allocator,
    sig: []const u8,
    cands: []const algebra_match.SignatureCandidate,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    target: algebra_match.Target,
) !void {
    const via_sig = try algebra_match.matchBySignature(sig, cands, target, allocator);
    defer allocator.free(via_sig);
    const via_shape = try algebra_match.matchByShape(sig, registry, index, target, allocator);
    defer allocator.free(via_shape);

    const via_sig_mut = try allocator.dupe(algebra_match.KernelId, via_sig);
    defer allocator.free(via_sig_mut);
    const via_shape_mut = try allocator.dupe(algebra_match.KernelId, via_shape);
    defer allocator.free(via_shape_mut);

    sortIds(via_sig_mut);
    sortIds(via_shape_mut);

    try std.testing.expectEqualSlices(algebra_match.KernelId, via_shape_mut, via_sig_mut);
}

// ---- S1: signature hash determinism ---------------------------------------

test "S1: sigHash is deterministic (same input → same hash, 10 calls)" {
    const sig = "CRCP";
    const h1 = algebra_match.sigHash(sig);
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        try std.testing.expectEqual(h1, algebra_match.sigHash(sig));
    }
    // And the hash is NOT zero for any non-empty input in the corpus
    for (TEST_SIGNATURES) |s| {
        if (s.len == 0) continue;
        try std.testing.expect(algebra_match.sigHash(s) != 0);
    }
}

// ---- S2: collision-free on the corpus -------------------------------------

test "S2: no hash collisions across the test corpus" {
    // All DISTINCT signature strings must hash to distinct u64s.
    // (A collision here would not be a correctness bug — matchBySignature's
    // strcmp guards against it — but it would degrade perf, and we want to
    // confirm the FNV-1a choice is healthy for our dictionary.)
    var i: usize = 0;
    while (i < TEST_SIGNATURES.len) : (i += 1) {
        var j: usize = i + 1;
        while (j < TEST_SIGNATURES.len) : (j += 1) {
            const si = TEST_SIGNATURES[i];
            const sj = TEST_SIGNATURES[j];
            if (std.mem.eql(u8, si, sj)) continue;
            const hi = algebra_match.sigHash(si);
            const hj = algebra_match.sigHash(sj);
            if (hi == hj) {
                std.debug.print("COLLISION: sigHash(\"{s}\") == sigHash(\"{s}\") == 0x{x}\n", .{ si, sj, hi });
                return error.HashCollisionInCorpus;
            }
        }
    }
}

// ---- S3: correctness parity across corpus × targets -----------------------

test "S3: signature-match and shape-match pick same winners on 20+ corpus" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    for (TEST_SIGNATURES) |sig| {
        for (TARGETS) |t| {
            try assertSameKernels(a, sig, cands, &registry, &index, t);
        }
    }
}

// ---- S4: no false matches -------------------------------------------------

test "S4: signature with no match returns empty slice (not a wrong kernel)" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    // A signature we know doesn't exist in the bundled kernel set.
    const nowhere = "ZZZZZZZ";
    const hits = try algebra_match.matchBySignature(nowhere, cands, .metal, a);
    defer a.free(hits);
    try std.testing.expectEqual(@as(usize, 0), hits.len);
}

// ---- S5: feature flag default ---------------------------------------------

test "S5: DispatchPolicy.use_signature defaults to false" {
    // This is a module-level pub var; the constructor sets it to false and
    // nothing in tests above flips it.
    try std.testing.expectEqual(false, algebra_match.DispatchPolicy.use_signature);
}

// ---- S6: determinism across repeated calls --------------------------------

test "S6: 10 calls with same (sig, candidates, target) return same result" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    const first = try algebra_match.matchBySignature("C", cands, .metal, a);
    defer a.free(first);

    var i: usize = 0;
    while (i < 10) : (i += 1) {
        const again = try algebra_match.matchBySignature("C", cands, .metal, a);
        defer a.free(again);
        // Sort both, compare
        const a_mut = try a.dupe(algebra_match.KernelId, first);
        defer a.free(a_mut);
        const b_mut = try a.dupe(algebra_match.KernelId, again);
        defer a.free(b_mut);
        sortIds(a_mut);
        sortIds(b_mut);
        try std.testing.expectEqualSlices(algebra_match.KernelId, a_mut, b_mut);
    }
}

// ---- S7: empty candidate list ---------------------------------------------

test "S7: empty candidate list → null-equivalent (empty slice) for any sig" {
    const a = std.testing.allocator;
    const empty: []const algebra_match.SignatureCandidate = &.{};
    for (TEST_SIGNATURES) |sig| {
        const hits = try algebra_match.matchBySignature(sig, empty, .metal, a);
        defer a.free(hits);
        try std.testing.expectEqual(@as(usize, 0), hits.len);
    }
}

// ---- S8: single-candidate behavior ----------------------------------------

test "S8: single-candidate corpus: returns that one if sig matches, else empty" {
    const a = std.testing.allocator;
    const single = [_]algebra_match.SignatureCandidate{
        .{
            .sig_hash = algebra_match.sigHash("C"),
            .sig_str = "C",
            .kernel_id = 42,
            .platform_mask = .{ .metal = true, .cpu = true },
        },
    };

    // Match
    const hit = try algebra_match.matchBySignature("C", &single, .metal, a);
    defer a.free(hit);
    try std.testing.expectEqual(@as(usize, 1), hit.len);
    try std.testing.expectEqual(@as(algebra_match.KernelId, 42), hit[0]);

    // No match (different sig)
    const miss = try algebra_match.matchBySignature("R", &single, .metal, a);
    defer a.free(miss);
    try std.testing.expectEqual(@as(usize, 0), miss.len);

    // No match (platform mismatch)
    const plat_miss = try algebra_match.matchBySignature("C", &single, .cuda, a);
    defer a.free(plat_miss);
    try std.testing.expectEqual(@as(usize, 0), plat_miss.len);
}

// ---- S9: feature flag honored — flipping does not break shape path -------

test "S9: toggling use_signature flag does not break subsequent shape-path calls" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    // Toggle on, then off, and confirm shape-path still returns correct data.
    algebra_match.DispatchPolicy.use_signature = true;
    algebra_match.DispatchPolicy.use_signature = false;

    const hits = try algebra_match.matchByShape("C", &registry, &index, .metal, a);
    defer a.free(hits);
    try std.testing.expect(hits.len >= 1); // at least gemm
}

// ---- S10: corpus extension (a new kernel reflects in both paths) ---------

test "S10: extending corpus with a new signature reflects identically in both paths" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    // Pre-existing signature "C" should return N kernels from both paths.
    // (The "extension" part: we simulate by running the parity check on
    // EVERY registry entry's actual signature string — if the registry
    // changes in the future, this test still exercises all live signatures.)
    for (registry.entries) |entry| {
        for (TARGETS) |t| {
            try assertSameKernels(a, entry.signature, cands, &registry, &index, t);
        }
    }
}

// ---- Bonus: backward signature round-trip ---------------------------------

test "bonus: backwardSig transform preserves dispatch parity" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    // Run a canonical forward → backward mapping and confirm both paths
    // agree on the transformed signature.
    const fwd_sigs = [_][]const u8{ "CRP", "RPCPCP", "C", "F", "D" };
    for (fwd_sigs) |fwd| {
        const bwd = try signature_mod.backwardSignature(a, fwd);
        defer a.free(bwd);
        for (TARGETS) |t| {
            try assertSameKernels(a, bwd, cands, &registry, &index, t);
        }
    }
}

// ============================================================================
// Wave 8.3-v2: V2a (precomputed-u64) + V2b (SIMD) correctness parity tests.
//
// V2a/V2b MUST return the same KernelId multiset as v1 signature dispatch on
// every (query, target) pair. A failing test here means v2 ships a bug and
// the bench's "wins" verdict for that variant is invalid.
// ============================================================================

/// Assert V2a picks the same kernels as v1.
fn assertV2aEqV1(
    allocator: std.mem.Allocator,
    sig: []const u8,
    cands: []const algebra_match.SignatureCandidate,
    target: algebra_match.Target,
) !void {
    const v1 = try algebra_match.matchBySignature(sig, cands, target, allocator);
    defer allocator.free(v1);

    const sig_hash = algebra_match.sigHash(sig);
    const v2a = try algebra_match.matchBySignatureFromU64(sig_hash, cands, target, allocator);
    defer allocator.free(v2a);

    const v1_mut = try allocator.dupe(algebra_match.KernelId, v1);
    defer allocator.free(v1_mut);
    const v2a_mut = try allocator.dupe(algebra_match.KernelId, v2a);
    defer allocator.free(v2a_mut);
    sortIds(v1_mut);
    sortIds(v2a_mut);
    try std.testing.expectEqualSlices(algebra_match.KernelId, v1_mut, v2a_mut);
}

/// Assert V2b picks the same kernels as v1.
fn assertV2bEqV1(
    allocator: std.mem.Allocator,
    sig: []const u8,
    cands: []const algebra_match.SignatureCandidate,
    target: algebra_match.Target,
) !void {
    const v1 = try algebra_match.matchBySignature(sig, cands, target, allocator);
    defer allocator.free(v1);

    const v2b = try algebra_match.matchBySignatureSimd(sig, cands, target, allocator);
    defer allocator.free(v2b);

    const v1_mut = try allocator.dupe(algebra_match.KernelId, v1);
    defer allocator.free(v1_mut);
    const v2b_mut = try allocator.dupe(algebra_match.KernelId, v2b);
    defer allocator.free(v2b_mut);
    sortIds(v1_mut);
    sortIds(v2b_mut);
    try std.testing.expectEqualSlices(algebra_match.KernelId, v1_mut, v2b_mut);
}

// ---- V1: V2a (precomputed) correctness parity across whole corpus -------

test "V2a S1: matchBySignatureFromU64Into agrees with v1 on every corpus query" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    for (TEST_SIGNATURES) |sig| {
        for (TARGETS) |t| {
            try assertV2aEqV1(a, sig, cands, t);
        }
    }
}

// ---- V2: V2b (SIMD) correctness parity across whole corpus --------------

test "V2b S2: matchBySignatureSimdInto agrees with v1 on every corpus query" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    for (TEST_SIGNATURES) |sig| {
        for (TARGETS) |t| {
            try assertV2bEqV1(a, sig, cands, t);
        }
    }
}

// ---- V3: V2a Into-variant zero-alloc path matches alloc-variant ---------

test "V2a S3: *FromU64Into and *FromU64 return same results (zero-alloc vs alloc)" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    var out_buf: [64]algebra_match.KernelId = undefined;
    for (TEST_SIGNATURES) |sig| {
        const sig_hash = algebra_match.sigHash(sig);
        for (TARGETS) |t| {
            const alloc_res = try algebra_match.matchBySignatureFromU64(sig_hash, cands, t, a);
            defer a.free(alloc_res);
            const n = try algebra_match.matchBySignatureFromU64Into(sig_hash, cands, t, &out_buf);
            try std.testing.expectEqual(alloc_res.len, n);
            // Sort both and compare.
            const alloc_mut = try a.dupe(algebra_match.KernelId, alloc_res);
            defer a.free(alloc_mut);
            const into_mut = try a.dupe(algebra_match.KernelId, out_buf[0..n]);
            defer a.free(into_mut);
            sortIds(alloc_mut);
            sortIds(into_mut);
            try std.testing.expectEqualSlices(algebra_match.KernelId, alloc_mut, into_mut);
        }
    }
}

// ---- V4: V2b Into-variant zero-alloc path matches alloc-variant ---------

test "V2b S4: *SimdInto and *Simd return same results (zero-alloc vs alloc)" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    var out_buf: [64]algebra_match.KernelId = undefined;
    for (TEST_SIGNATURES) |sig| {
        for (TARGETS) |t| {
            const alloc_res = try algebra_match.matchBySignatureSimd(sig, cands, t, a);
            defer a.free(alloc_res);
            const n = try algebra_match.matchBySignatureSimdInto(sig, cands, t, &out_buf);
            try std.testing.expectEqual(alloc_res.len, n);
            const alloc_mut = try a.dupe(algebra_match.KernelId, alloc_res);
            defer a.free(alloc_mut);
            const into_mut = try a.dupe(algebra_match.KernelId, out_buf[0..n]);
            defer a.free(into_mut);
            sortIds(alloc_mut);
            sortIds(into_mut);
            try std.testing.expectEqualSlices(algebra_match.KernelId, alloc_mut, into_mut);
        }
    }
}

// ---- V5: V2a empty candidate list edge case -----------------------------

test "V2a S5: empty candidate list returns 0 hits for any precomputed sig" {
    const empty: []const algebra_match.SignatureCandidate = &.{};
    var out_buf: [8]algebra_match.KernelId = undefined;
    const sigs = [_]u64{ 0, 0xcbf29ce484222325, 0xdeadbeef, 0xffffffffffffffff };
    for (sigs) |s| {
        for (TARGETS) |t| {
            const n = try algebra_match.matchBySignatureFromU64Into(s, empty, t, &out_buf);
            try std.testing.expectEqual(@as(usize, 0), n);
        }
    }
}

// ---- V6: V2b empty candidate list edge case (covers tail path too) ------

test "V2b S6: empty + odd-length candidate list handled correctly" {
    const a = std.testing.allocator;
    // Empty
    const empty: []const algebra_match.SignatureCandidate = &.{};
    var out_buf: [8]algebra_match.KernelId = undefined;
    for (TEST_SIGNATURES) |sig| {
        const n = try algebra_match.matchBySignatureSimdInto(sig, empty, .metal, &out_buf);
        try std.testing.expectEqual(@as(usize, 0), n);
    }

    // Odd-length single-candidate list — exercises the tail path of V2b
    // (the 2-wide NEON loop can't consume it; tail scalar code must).
    const single = [_]algebra_match.SignatureCandidate{
        .{
            .sig_hash = algebra_match.sigHash("C"),
            .sig_str = "C",
            .kernel_id = 77,
            .platform_mask = .{ .metal = true, .cpu = true },
        },
    };

    // Match the single entry (tail path must see it)
    const hit = try algebra_match.matchBySignatureSimd("C", &single, .metal, a);
    defer a.free(hit);
    try std.testing.expectEqual(@as(usize, 1), hit.len);
    try std.testing.expectEqual(@as(algebra_match.KernelId, 77), hit[0]);

    // No match (different sig)
    const miss = try algebra_match.matchBySignatureSimd("R", &single, .metal, a);
    defer a.free(miss);
    try std.testing.expectEqual(@as(usize, 0), miss.len);
}

// ---- V7: polymorphic class-prefix dispatch ------------------------------

test "V7: matchBySignatureClassInto returns all kernels with signature prefix" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    var out_buf: [128]algebra_match.KernelId = undefined;

    // "C" prefix matches all contraction-class kernels (single-char C, plus
    // multi-char starting with C like "CRP" etc. if present). Must be a
    // superset of the exact-match V2a/V2b result.
    const n_exact = try algebra_match.matchBySignatureSimdInto("C", cands, .metal, &out_buf);
    var exact_buf: [128]algebra_match.KernelId = undefined;
    @memcpy(exact_buf[0..n_exact], out_buf[0..n_exact]);

    const n_class = try algebra_match.matchBySignatureClassInto("C", cands, .metal, &out_buf);
    try std.testing.expect(n_class >= n_exact);

    // Each exact hit must appear in the class result.
    for (exact_buf[0..n_exact]) |kid| {
        var found: bool = false;
        for (out_buf[0..n_class]) |ckid| {
            if (ckid == kid) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
}

// ---- V8: V2a skipping-hash path preserves hash-collision-free corpus -----

test "V8: V2a on collision-free corpus never picks a kernel with different sig_str" {
    // Per S2, the corpus is collision-free. V2a drops the strcmp guard
    // intentionally (that is how it saves ~3 ns). This test confirms no
    // corpus query picks up a kernel whose sig_str differs from the
    // intended signature — proving the 'collision-free' assumption holds
    // end-to-end across the registry.
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    for (TEST_SIGNATURES) |sig| {
        const sig_hash = algebra_match.sigHash(sig);
        const hits = try algebra_match.matchBySignatureFromU64(sig_hash, cands, .any, a);
        defer a.free(hits);
        for (hits) |kid| {
            const entry = registry.entries[kid];
            try std.testing.expectEqualStrings(sig, entry.signature);
        }
    }
}

// ---- V9: extractSigHashes helper --------------------------------------

test "V9: extractSigHashes returns sig_hash field of every candidate" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const cands = try algebra_match.buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    const hashes = try algebra_match.extractSigHashes(cands, a);
    defer a.free(hashes);

    try std.testing.expectEqual(cands.len, hashes.len);
    for (cands, 0..) |c, i| {
        try std.testing.expectEqual(c.sig_hash, hashes[i]);
    }
}
