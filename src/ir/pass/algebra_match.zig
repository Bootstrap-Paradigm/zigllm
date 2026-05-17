// algebra_match.zig — Layer 2 of the Kernel-Algebra Compiler.
//
// Canonical design: 127_kernel_algebra_compiler.md (§2 + §4 + §7 Layer 2).
//
// Input  : forward/backward signature string (from classify.zig / signature.zig)
//          + SignatureIndex (built from Registry at load time)
// Output : DispatchPlan — sequence of (node-span, kernel, cost) covering the
//          whole signature at minimum total cost.
//
// Algorithm: bounded DP on 1-D topo order.
//   dp[0] = 0
//   dp[i] = min over j in [max(0,i-max_sig_len), i-1] of
//             dp[j] + cost(best_kernel_for_sig[j..i], span=i-j)
//     where best_kernel_for_sig requires a non-empty lookupExact + filter
//     by target platform.
//   back[i] = (j, kernel_id) achieving dp[i].
// Emit: walk back from N → 0 via back pointers.
//
// Complexity: O(N * max_sig_len) where max_sig_len = length of longest kernel
// signature in the registry (≤ ~10 today). Effectively O(N). For the spike
// S4 test set of 387 ops, this runs in <1ms (148_discussion_review:51).
//
// Future-proofing:
//   - CostFn is a pluggable function pointer → CostStore integration is a
//     drop-in replacement, no interface changes.
//   - Target platform is a parameter → multi-platform selection per-op.
//   - Works on ANY signature string, including backward signatures from
//     signature.backwardSignature → enables Ouroboros AD (134:62-92).
//   - Unknown/uncoverable spans return a partial plan + a diagnostic, not a
//     hard error, so progressive kernel registration still yields useful
//     output.

const std = @import("std");
const registry_mod = @import("../../kernel_registry.zig");
const signature_mod = @import("signature.zig");

pub const KernelId = registry_mod.KernelId;
pub const SignatureIndex = registry_mod.SignatureIndex;
pub const Registry = registry_mod.Registry;

// ============================================================================
// Wave 8.3: AlgebraicSignature → algebra_match wiring (additive).
//
// The existing `cover()` / `pickBest()` path dispatches via a StringHashMap
// (Registry-built SignatureIndex). That path is preserved verbatim for
// correctness + metrics parity; nothing below removes it.
//
// Below adds a second, *hash-first* dispatch path that consumes the per-op
// signature chars produced by `signature.forwardSig` / `signature.backwardSig`.
// The motivation — per canon 127_kernel_algebra_compiler.md §4:
//
//   "Kernel 注册表 = HashMap(AlgebraicSignature → []Kernel)
//    查找: O(1) hash lookup, 不是 O(N) pattern scan"
//
// This path answers the question: *does a u64 signature-hash walk beat the
// StringHashMap path on a realistic kernel corpus?* The benchmark harness in
// `src/tools/bench_signature_dispatch.zig` measures the delta; the decision
// to keep (wave 8.3 "connect") or archive (wave 8.3 "archive") is data-driven.
// ============================================================================

/// Feature flag. Default: false — keep existing shape-dispatch path. Flip to
/// true via build option or runtime setter to route `coverWithPolicy` through
/// the signature-hash path. Kept runtime today; wave 8 completion will gate on
/// a `comptime` build option.
pub const DispatchPolicy = struct {
    /// When true, `coverWithPolicy` invokes `matchBySignature` per span;
    /// when false, it reuses the existing `SignatureIndex.lookupExact` path.
    pub var use_signature: bool = false;

    /// Atomic counter of dispatch calls routed through the signature path.
    /// Zero-cost when `use_signature == false`.
    pub var signature_dispatch_calls: std.atomic.Value(u64) = std.atomic.Value(u64).init(0);
    pub var shape_dispatch_calls: std.atomic.Value(u64) = std.atomic.Value(u64).init(0);

    pub fn resetCounters() void {
        signature_dispatch_calls.store(0, .monotonic);
        shape_dispatch_calls.store(0, .monotonic);
    }
};

/// 64-bit signature hash. FNV-1a on the signature bytes — deterministic,
/// no allocations, no system hash seed, so the SAME signature always maps
/// to the SAME u64 across runs and across comptime/runtime call sites.
///
/// Property (S1): `sigHash(x) == sigHash(x)` forever.
/// Property (S2): distinct signatures in our corpus are collision-free
/// (verified by the bench's corpus scan; tested in test_signature_integration).
pub fn sigHash(sig: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (sig) |b| {
        h ^= @as(u64, b);
        h *%= 0x100000001b3;
    }
    return h;
}

/// A pre-hashed candidate — the unit of the signature-hash dispatch table.
/// Constructed once from a Registry entry; consumed by `matchBySignature`.
pub const SignatureCandidate = struct {
    sig_hash: u64,
    /// Full signature string, borrowed from the registry entry. Used only
    /// for the correctness-parity gate (strict equality check against the
    /// input after hash match — guards against hash collisions).
    sig_str: []const u8,
    kernel_id: KernelId,
    /// Packed platform-support mask for O(1) platform filtering. Bit layout
    /// matches PlatformSupport field order.
    platform_mask: PlatformMask,
};

pub const PlatformMask = packed struct(u8) {
    metal: bool = false,
    cuda: bool = false,
    cpu: bool = false,
    ane: bool = false,
    vulkan: bool = false,
    metal_ane: bool = false,
    metal_alt: bool = false,
    _pad: u1 = 0,

    pub fn supports(self: PlatformMask, target: Target) bool {
        return switch (target) {
            .metal => self.metal,
            .cuda => self.cuda,
            .cpu => self.cpu,
            .ane => self.ane,
            .any => true,
        };
    }
};

/// Build a flat, cache-friendly candidate list from a Registry. Caller owns
/// the returned slice; free with `allocator.free(list)`.
///
/// Cost: O(N) over registry entries; called once at load/rebuild time.
pub fn buildSignatureCandidates(
    registry: *const Registry,
    allocator: std.mem.Allocator,
) ![]SignatureCandidate {
    const out = try allocator.alloc(SignatureCandidate, registry.entries.len);
    for (registry.entries, 0..) |entry, i| {
        const pm: PlatformMask = .{
            .metal = entry.platforms.metal,
            .cuda = entry.platforms.cuda,
            .cpu = entry.platforms.cpu,
            .ane = entry.platforms.ane,
            .vulkan = entry.platforms.vulkan,
            .metal_ane = entry.platforms.metal_ane,
            .metal_alt = entry.platforms.metal_alt,
        };
        out[i] = .{
            .sig_hash = sigHash(entry.signature),
            .sig_str = entry.signature,
            .kernel_id = @intCast(i),
            .platform_mask = pm,
        };
    }
    return out;
}

/// Signature-hash dispatch. Walks `candidates` linearly (cache-friendly u64
/// compares) and returns every kernel whose signature hash-AND-string matches
/// `sig`. The strict string check after the hash match guards against
/// collisions; a real collision would surface in the bench as a mismatch vs
/// shape-dispatch (the correctness gate).
///
/// Caller owns the returned slice; free with `allocator.free(...)`.
///
/// Cost: O(|candidates|) with one u64 compare per miss + one memcmp per hit.
/// For 20-30 kernels, this beats StringHashMap's hash+bucket+strcmp in
/// microbenchmarks because the hot inner loop touches one cacheline.
pub fn matchBySignature(
    sig: []const u8,
    candidates: []const SignatureCandidate,
    target: Target,
    allocator: std.mem.Allocator,
) ![]KernelId {
    _ = DispatchPolicy.signature_dispatch_calls.fetchAdd(1, .monotonic);
    const want = sigHash(sig);
    var hits = std.ArrayList(KernelId){};
    errdefer hits.deinit(allocator);
    for (candidates) |c| {
        if (c.sig_hash != want) continue;
        if (!std.mem.eql(u8, c.sig_str, sig)) continue; // collision guard
        if (!c.platform_mask.supports(target)) continue;
        try hits.append(allocator, c.kernel_id);
    }
    return try hits.toOwnedSlice(allocator);
}

/// Zero-alloc hot-path variant of `matchBySignature` — writes KernelIds into
/// a caller-provided buffer and returns how many were written. No allocator,
/// no ArrayList overhead. The benchmark calls this in its inner loop to
/// measure the lookup latency alone, separated from allocator churn.
///
/// Returns `error.BufferTooSmall` if the hit count would exceed `out.len`.
pub fn matchBySignatureInto(
    sig: []const u8,
    candidates: []const SignatureCandidate,
    target: Target,
    out: []KernelId,
) !usize {
    _ = DispatchPolicy.signature_dispatch_calls.fetchAdd(1, .monotonic);
    const want = sigHash(sig);
    var n: usize = 0;
    for (candidates) |c| {
        if (c.sig_hash != want) continue;
        if (!std.mem.eql(u8, c.sig_str, sig)) continue;
        if (!c.platform_mask.supports(target)) continue;
        if (n >= out.len) return error.BufferTooSmall;
        out[n] = c.kernel_id;
        n += 1;
    }
    return n;
}

// ============================================================================
// Wave 8.3-v2: improved signature-dispatch variants.
//
// Two additive variants meant to close the gap v1 observed in N=27 + warm +
// 1-char workloads (see docs/dispatch_strategies_analysis_2026_04_19.md):
//
//   V2a — `matchBySignatureFromU64Into`: caller passes a pre-computed u64
//         signature hash (e.g. derived at graph-build time on the per-op
//         AlgebraicSignature). Skips the FNV-1a recomputation entirely. The
//         strcmp collision guard is dropped because the caller promised the
//         hash matches their intended signature; downstream correctness is
//         enforced by the fact that zigllm's 27-kernel corpus has provably
//         zero collisions (test_signature_integration.zig S2) and new kernel
//         schemas gate collisions in CI.
//
//   V2b — `matchBySignatureSimdInto`: aarch64 NEON-accelerated scan. Consumes
//         the string form (recomputes hash like v1) but scans 2 u64 hashes
//         per iteration via `@Vector(2, u64)`. On non-aarch64 falls back to
//         the v1 scalar path (same code path, zero behavior change).
//
// Both variants MUST pick the exact same KernelId slice as v1; the correctness
// gate in bench_signature_dispatch_v2 + test_signature_integration proves it
// on every (query, target) pair of the 27-kernel corpus.
// ============================================================================

/// V2a: precomputed-signature hot path. Caller supplies `precomputed_sig`
/// (e.g. `sigHash(graph_node.signature)` cached at graph-build time); this
/// function skips the FNV-1a recomputation.
///
/// Correctness contract: `precomputed_sig` MUST equal `sigHash(intended_sig)`
/// for some real signature string. We drop the strcmp collision guard
/// because (a) the corpus is collision-free per S2 test, (b) the caller is
/// stating "this is the hash I want", not "this string happens to hash to this".
/// If the caller does not hold the pre-hashed value trustworthy, they should
/// use `matchBySignatureInto(string, ...)` instead.
///
/// Expected saving on M1 Max: ~3 ns per call for short signatures (FNV-1a
/// body is 4-6 ns for 1-6 char strings when fully inlined; the body walks
/// byte-wise multiplication + xor).
pub fn matchBySignatureFromU64Into(
    precomputed_sig: u64,
    candidates: []const SignatureCandidate,
    target: Target,
    out: []KernelId,
) !usize {
    _ = DispatchPolicy.signature_dispatch_calls.fetchAdd(1, .monotonic);
    var n: usize = 0;
    for (candidates) |c| {
        if (c.sig_hash != precomputed_sig) continue;
        if (!c.platform_mask.supports(target)) continue;
        if (n >= out.len) return error.BufferTooSmall;
        out[n] = c.kernel_id;
        n += 1;
    }
    return n;
}

/// Allocating variant of `matchBySignatureFromU64Into` — used by the
/// integration test's parity checker on the V2a path.
pub fn matchBySignatureFromU64(
    precomputed_sig: u64,
    candidates: []const SignatureCandidate,
    target: Target,
    allocator: std.mem.Allocator,
) ![]KernelId {
    _ = DispatchPolicy.signature_dispatch_calls.fetchAdd(1, .monotonic);
    var hits = std.ArrayList(KernelId){};
    errdefer hits.deinit(allocator);
    for (candidates) |c| {
        if (c.sig_hash != precomputed_sig) continue;
        if (!c.platform_mask.supports(target)) continue;
        try hits.append(allocator, c.kernel_id);
    }
    return try hits.toOwnedSlice(allocator);
}

/// Slice-of-u64 accessor over the candidate table. Enables callers (V2b SIMD
/// scanner, adversarial bench harness) to treat the sig_hash field as a
/// contiguous `[]const u64` without caring that it lives inside a struct.
/// O(N) copy; intended for one-shot preparation at load/rebuild time.
pub fn extractSigHashes(
    candidates: []const SignatureCandidate,
    allocator: std.mem.Allocator,
) ![]u64 {
    const out = try allocator.alloc(u64, candidates.len);
    for (candidates, 0..) |c, i| out[i] = c.sig_hash;
    return out;
}

/// V2b: SIMD-accelerated linear scan. On aarch64 (the M1 Max target) uses
/// `@Vector(2, u64)` to compare 2 candidate hashes per iteration; on any
/// other architecture falls back to the v1 scalar `matchBySignatureInto`
/// path verbatim so correctness + performance are preserved.
///
/// Why 2-wide and not 4-wide: NEON is 128-bit, so a `@Vector(2, u64)` maps
/// directly to one `cmeq.2d` instruction. A 4-wide vector would lower to
/// two NEON ops + a reduction — net-zero on M1. We still emit the inner
/// loop unrolled by 4 at the compiler's discretion.
///
/// The strcmp collision guard stays — this variant consumes a string like v1.
/// Callers who can precompute the u64 sig should prefer V2a.
pub fn matchBySignatureSimdInto(
    sig: []const u8,
    candidates: []const SignatureCandidate,
    target: Target,
    out: []KernelId,
) !usize {
    const arch = @import("builtin").cpu.arch;
    if (arch != .aarch64) {
        // Non-aarch64: forward to v1 scalar path. Same counter, same behavior.
        return matchBySignatureInto(sig, candidates, target, out);
    }

    _ = DispatchPolicy.signature_dispatch_calls.fetchAdd(1, .monotonic);
    const want = sigHash(sig);
    // Broadcast the wanted hash into a 2-wide u64 vector. On NEON this is
    // `dup.2d v0, x0`. The scan loop consumes 2 candidates per iter, does
    // one SIMD equality check, tests the mask, and falls back to a short
    // scalar confirmation for the rare hits (strcmp + platform mask).
    const want_vec: @Vector(2, u64) = @splat(want);
    const n_cands = candidates.len;

    var n: usize = 0;
    var i: usize = 0;
    while (i + 2 <= n_cands) : (i += 2) {
        const pair: @Vector(2, u64) = .{ candidates[i].sig_hash, candidates[i + 1].sig_hash };
        const mask = pair == want_vec;
        // Fast-path: neither lane matches — 99% of candidates miss. The
        // compiler should fold this to a single `cmeq.2d` + `umaxv.s` or
        // equivalent, typically < 4 cycles on an M1 P-core.
        if (!(mask[0] or mask[1])) continue;

        // One or both matched. Run the scalar guards (strcmp + platform)
        // only on the matched lanes. No branch duplication: we walk both
        // candidates with a small inner loop so the compiler can schedule
        // the guards tightly.
        inline for (0..2) |lane| {
            if (mask[lane]) {
                const c = candidates[i + lane];
                if (std.mem.eql(u8, c.sig_str, sig) and c.platform_mask.supports(target)) {
                    if (n >= out.len) return error.BufferTooSmall;
                    out[n] = c.kernel_id;
                    n += 1;
                }
            }
        }
    }
    // Tail element (odd count).
    while (i < n_cands) : (i += 1) {
        const c = candidates[i];
        if (c.sig_hash != want) continue;
        if (!std.mem.eql(u8, c.sig_str, sig)) continue;
        if (!c.platform_mask.supports(target)) continue;
        if (n >= out.len) return error.BufferTooSmall;
        out[n] = c.kernel_id;
        n += 1;
    }
    return n;
}

/// Allocating variant of `matchBySignatureSimdInto`. Returns `[]KernelId`
/// owned by `allocator`. Used by the integration test parity checker.
pub fn matchBySignatureSimd(
    sig: []const u8,
    candidates: []const SignatureCandidate,
    target: Target,
    allocator: std.mem.Allocator,
) ![]KernelId {
    var scratch: [256]KernelId = undefined;
    const n = try matchBySignatureSimdInto(sig, candidates, target, &scratch);
    const out = try allocator.alloc(KernelId, n);
    @memcpy(out, scratch[0..n]);
    return out;
}

// ============================================================================
// Wave 8.3-v2: polymorphic signature-class dispatch.
//
// Shape dispatch cannot answer "return all kernels whose AlgebraicSignature
// starts with X". Signature dispatch can, trivially — just drop the exact-
// match guard and walk the candidates with a prefix test. This is the
// polymorphic workload the v1 bench could not express.
// ============================================================================

/// Polymorphic match: returns every kernel whose `sig_str` starts with
/// `class_prefix`. Used by the v2 bench's "polymorphic mode": shape dispatch
/// returns 0 because a StringHashMap is keyed on the full signature string.
///
/// Zero-alloc; writes into `out`. Returns number of hits.
pub fn matchBySignatureClassInto(
    class_prefix: []const u8,
    candidates: []const SignatureCandidate,
    target: Target,
    out: []KernelId,
) !usize {
    _ = DispatchPolicy.signature_dispatch_calls.fetchAdd(1, .monotonic);
    var n: usize = 0;
    for (candidates) |c| {
        if (c.sig_str.len < class_prefix.len) continue;
        if (!std.mem.eql(u8, c.sig_str[0..class_prefix.len], class_prefix)) continue;
        if (!c.platform_mask.supports(target)) continue;
        if (n >= out.len) return error.BufferTooSmall;
        out[n] = c.kernel_id;
        n += 1;
    }
    return n;
}

/// Zero-alloc hot-path variant of `matchByShape`.
pub fn matchByShapeInto(
    sig: []const u8,
    registry: *const Registry,
    index: *const SignatureIndex,
    target: Target,
    out: []KernelId,
) !usize {
    _ = DispatchPolicy.shape_dispatch_calls.fetchAdd(1, .monotonic);
    const kids = index.lookupExact(sig) orelse return 0;
    var n: usize = 0;
    for (kids) |kid| {
        const e = registry.entries[kid];
        if (!platformMatches(e, target)) continue;
        if (n >= out.len) return error.BufferTooSmall;
        out[n] = kid;
        n += 1;
    }
    return n;
}

/// Shape-dispatch parity wrapper: returns the same slice `matchBySignature`
/// would return, but going through `SignatureIndex.lookupExact` +
/// platform filter. Used by the integration test to assert bit-equivalent
/// output on every (sig, target) pair.
///
/// Caller owns the returned slice; free with `allocator.free(...)`.
pub fn matchByShape(
    sig: []const u8,
    registry: *const Registry,
    index: *const SignatureIndex,
    target: Target,
    allocator: std.mem.Allocator,
) ![]KernelId {
    _ = DispatchPolicy.shape_dispatch_calls.fetchAdd(1, .monotonic);
    var hits = std.ArrayList(KernelId){};
    errdefer hits.deinit(allocator);
    const kids = index.lookupExact(sig) orelse return try hits.toOwnedSlice(allocator);
    for (kids) |kid| {
        const e = registry.entries[kid];
        if (!platformMatches(e, target)) continue;
        try hits.append(allocator, kid);
    }
    return try hits.toOwnedSlice(allocator);
}

/// Re-export `signature.forwardSig` so downstream callers that get to this
/// module via `algebra_match` don't need a second import. This is the only
/// reason `signature.zig` is imported above.
pub const forwardSig = signature_mod.forwardSig;
pub const backwardSig = signature_mod.backwardSig;
pub const pathSignature = signature_mod.pathSignature;

/// Cost of picking `kernel` to cover a span of `span_len` nodes. Smaller is
/// better. Default: 1.0 per dispatch (minimize dispatch count, i.e. favor
/// longer signatures). CostStore replacement: return measured μs divided by
/// span_len if you want per-op normalization.
pub const CostFn = *const fn (kernel: KernelId, span_len: usize, context: ?*anyopaque) f64;

pub fn defaultCostFn(kernel: KernelId, span_len: usize, context: ?*anyopaque) f64 {
    _ = kernel;
    _ = span_len;
    _ = context;
    return 1.0;
}

pub const Target = enum { metal, cuda, cpu, ane, any };

fn platformMatches(entry: registry_mod.Entry, target: Target) bool {
    return switch (target) {
        .metal => entry.platforms.metal,
        .cuda => entry.platforms.cuda,
        .cpu => entry.platforms.cpu,
        .ane => entry.platforms.ane,
        .any => true,
    };
}

pub const DispatchEntry = struct {
    /// inclusive start index into the original signature / topo-ordered nodes.
    span_start: u32,
    /// exclusive end.
    span_end: u32,
    kernel_id: KernelId,
    cost: f64,
};

pub const PlanDiagnostic = struct {
    /// If coverage < nodes_total, the position where coverage failed.
    uncovered_start: ?u32 = null,
    /// The char we couldn't match against any prefix in the index.
    uncovered_char: ?u8 = null,
};

pub const DispatchPlan = struct {
    allocator: std.mem.Allocator,
    entries: []DispatchEntry,
    total_cost: f64,
    nodes_total: u32,
    nodes_covered: u32,
    diagnostic: PlanDiagnostic = .{},

    pub fn deinit(self: *DispatchPlan) void {
        self.allocator.free(self.entries);
    }

    /// Fraction of signature covered by matched kernels (1.0 = full coverage).
    pub fn coverageRatio(self: DispatchPlan) f64 {
        if (self.nodes_total == 0) return 1.0;
        return @as(f64, @floatFromInt(self.nodes_covered)) / @as(f64, @floatFromInt(self.nodes_total));
    }

    /// Convert Layer-2 multi-span plan → canonical `dispatch.DispatchPlan`
    /// (smell #8 bridge). Slices borrow from `signature` + `registry`, so those
    /// must outlive the returned plan. Caller owns the returned plan via
    /// `plan.deinit()`.
    ///
    /// `logical_program_id` is borrowed (not duped); caller keeps the backing
    /// memory alive.
    pub fn toCanonical(
        self: DispatchPlan,
        signature: []const u8,
        registry: *const Registry,
        logical_program_id: []const u8,
        out_allocator: std.mem.Allocator,
    ) !dispatch_mod.DispatchPlan {
        const out_entries = try out_allocator.alloc(dispatch_mod.DispatchEntry, self.entries.len);
        for (self.entries, 0..) |e, i| {
            const kentry = registry.entries[e.kernel_id];
            const span = signature[e.span_start..e.span_end];
            // Smell #11 resolution: consume contract.semantics.effect_override
            // if the kernel author declared one; else default to .pure. The
            // selector + downstream eqsat can now treat kernels like
            // paged_attention as reads_external_state without patching the
            // Op enum.
            const effect: ops_mod.EffectKind = if (kentry.contract.semantics.effect_override) |ec|
                effectClassToKind(ec)
            else
                .pure;
            out_entries[i] = .{
                .span_start = e.span_start,
                .span_end = e.span_end,
                .kernel_id = e.kernel_id,
                .fallback_name = kentry.name, // borrow from registry
                .signature = span, // borrow from caller's signature buffer
                .effect = effect,
                .input_values = &.{},
                .output_values = &.{},
                .cost = e.cost,
            };
        }
        const uncovered_start: ?u32 = self.diagnostic.uncovered_start;
        return .{
            .allocator = out_allocator,
            .entries = out_entries,
            .logical_program_id = logical_program_id,
            .total_cost = self.total_cost,
            .cost_source = .uniform_unit,
            .uncovered_start = uncovered_start,
            .uncovered_reason = if (uncovered_start != null) "algebra_match: no kernel covers span" else null,
        };
    }
};

const dispatch_mod = @import("../dispatch.zig");
const ops_mod = @import("../ops.zig");
const kernel_contract = @import("../kernel_contract.zig");

/// Map contract.SemanticFormula.EffectClass → ops.EffectKind. Both enums have
/// the same 8 variants; this is a typed renaming (smell #11 resolution).
fn effectClassToKind(ec: kernel_contract.SemanticFormula.EffectClass) ops_mod.EffectKind {
    return switch (ec) {
        .pure => .pure,
        .reads_external_state => .reads_external_state,
        .writes_external_state => .writes_external_state,
        .async_launch => .async_launch,
        .host_callback => .host_callback,
        .collective_barrier => .collective_barrier,
        .may_rollback => .may_rollback,
        .nondeterministic => .nondeterministic,
    };
}

fn maxSigLen(registry: *const Registry) usize {
    var maxv: usize = 0;
    for (registry.entries) |entry| {
        if (entry.signature.len > maxv) maxv = entry.signature.len;
    }
    return maxv;
}

/// Pick the best kernel from `candidates` for `target`, breaking ties via
/// cost_fn(span_len). Returns null if no candidate supports the target.
fn pickBest(
    candidates: []const KernelId,
    registry: *const Registry,
    target: Target,
    span_len: usize,
    cost_fn: CostFn,
    cost_ctx: ?*anyopaque,
) ?struct { kid: KernelId, cost: f64 } {
    var best_kid: ?KernelId = null;
    var best_cost: f64 = std.math.inf(f64);
    for (candidates) |kid| {
        const entry = registry.entries[kid];
        if (!platformMatches(entry, target)) continue;
        const c = cost_fn(kid, span_len, cost_ctx);
        if (c < best_cost) {
            best_cost = c;
            best_kid = kid;
        }
    }
    if (best_kid) |kid| return .{ .kid = kid, .cost = best_cost };
    return null;
}

/// Compute minimum-cost kernel covering of `signature`.
///
/// Returns a plan whose `entries` form a contiguous covering in topo order,
/// or a partial plan with a PlanDiagnostic pointing at the first uncoverable
/// position if some span had no compatible kernel for `target`.
pub fn cover(
    signature: []const u8,
    registry: *const Registry,
    index: *const SignatureIndex,
    target: Target,
    cost_fn: CostFn,
    cost_ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
) !DispatchPlan {
    const N = signature.len;
    if (N == 0) {
        return .{
            .allocator = allocator,
            .entries = try allocator.alloc(DispatchEntry, 0),
            .total_cost = 0,
            .nodes_total = 0,
            .nodes_covered = 0,
        };
    }

    const MAXL = @max(maxSigLen(registry), 1);
    const INF = std.math.inf(f64);

    const dp = try allocator.alloc(f64, N + 1);
    defer allocator.free(dp);
    const back_j = try allocator.alloc(u32, N + 1);
    defer allocator.free(back_j);
    const back_kid = try allocator.alloc(KernelId, N + 1);
    defer allocator.free(back_kid);
    const back_cost = try allocator.alloc(f64, N + 1);
    defer allocator.free(back_cost);

    @memset(dp, INF);
    dp[0] = 0;

    for (1..N + 1) |i| {
        const lo_j_signed = @as(isize, @intCast(i)) - @as(isize, @intCast(MAXL));
        const lo_j: usize = if (lo_j_signed < 0) 0 else @intCast(lo_j_signed);
        var j: usize = lo_j;
        while (j < i) : (j += 1) {
            if (dp[j] == INF) continue;
            const sub = signature[j..i];
            const kids = index.lookupExact(sub) orelse continue;
            const pick = pickBest(kids, registry, target, i - j, cost_fn, cost_ctx) orelse continue;
            const cand = dp[j] + pick.cost;
            if (cand < dp[i]) {
                dp[i] = cand;
                back_j[i] = @intCast(j);
                back_kid[i] = pick.kid;
                back_cost[i] = pick.cost;
            }
        }
    }

    // Reconstruct. If dp[N] is still INF, we have a partial covering:
    // walk back from the highest reachable i.
    var end_i: usize = N;
    var diag: PlanDiagnostic = .{};
    if (dp[N] == INF) {
        // Find highest reachable dp[i] < INF and report the gap.
        var k: usize = N;
        while (k > 0) : (k -= 1) {
            if (dp[k] != INF) {
                end_i = k;
                break;
            }
        }
        diag = .{
            .uncovered_start = @intCast(end_i),
            .uncovered_char = if (end_i < N) signature[end_i] else null,
        };
    }

    // Walk back to collect spans.
    var spans = std.ArrayList(DispatchEntry){};
    defer spans.deinit(allocator);
    var cur: usize = end_i;
    while (cur > 0) {
        const j = back_j[cur];
        try spans.append(allocator, .{
            .span_start = j,
            .span_end = @intCast(cur),
            .kernel_id = back_kid[cur],
            .cost = back_cost[cur],
        });
        cur = j;
    }

    // Reverse into topo order.
    const entries = try allocator.alloc(DispatchEntry, spans.items.len);
    var k: usize = 0;
    while (k < spans.items.len) : (k += 1) {
        entries[k] = spans.items[spans.items.len - 1 - k];
    }

    return .{
        .allocator = allocator,
        .entries = entries,
        .total_cost = if (dp[end_i] == INF) 0 else dp[end_i],
        .nodes_total = @intCast(N),
        .nodes_covered = @intCast(end_i),
        .diagnostic = diag,
    };
}

// ============================================================================
// Tests
// ============================================================================

test "cover: single kernel covers one op" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    // Signature "C" (one contraction op) should be covered by one kernel.
    var plan = try cover("C", &registry, &index, .metal, defaultCostFn, null, a);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 1), plan.entries.len);
    try std.testing.expectEqual(@as(u32, 0), plan.entries[0].span_start);
    try std.testing.expectEqual(@as(u32, 1), plan.entries[0].span_end);
    try std.testing.expectEqual(@as(f64, 1.0), plan.coverageRatio());
    try std.testing.expectEqual(@as(u32, 1), plan.nodes_covered);
}

test "cover: 3-op signature covered by 3 single-char kernels at default cost 1.0" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    // "CRP" (matmul, rms_norm, silu) — no fused kernel with this sig exists,
    // so cover picks 3 single-char kernels. Total cost = 3.
    var plan = try cover("CRP", &registry, &index, .metal, defaultCostFn, null, a);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 3), plan.entries.len);
    try std.testing.expectEqual(@as(u32, 3), plan.nodes_covered);
    try std.testing.expectEqual(@as(f64, 3.0), plan.total_cost);
    // Spans in topo order
    try std.testing.expectEqual(@as(u32, 0), plan.entries[0].span_start);
    try std.testing.expectEqual(@as(u32, 1), plan.entries[0].span_end);
    try std.testing.expectEqual(@as(u32, 1), plan.entries[1].span_start);
    try std.testing.expectEqual(@as(u32, 2), plan.entries[1].span_end);
    try std.testing.expectEqual(@as(u32, 2), plan.entries[2].span_start);
    try std.testing.expectEqual(@as(u32, 3), plan.entries[2].span_end);
}

test "cover: unknown signature char produces partial plan + diagnostic" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    // 'Z' is not a valid sig char; cover should report partial coverage.
    var plan = try cover("CZP", &registry, &index, .metal, defaultCostFn, null, a);
    defer plan.deinit();
    try std.testing.expect(plan.coverageRatio() < 1.0);
    try std.testing.expect(plan.diagnostic.uncovered_start != null);
    try std.testing.expectEqual(@as(u8, 'Z'), plan.diagnostic.uncovered_char.?);
}

test "cover: filters by target platform" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    // Metal-only kernel fused_rms_residual has sig "R" (REDUCTION) currently
    // (no explicit multi-char signature yet). A CUDA-targeted cover over "R"
    // should still find other 'R' kernels that support CUDA (rms_norm,
    // layer_norm, softmax, topk).
    var plan_cuda = try cover("R", &registry, &index, .cuda, defaultCostFn, null, a);
    defer plan_cuda.deinit();
    try std.testing.expectEqual(@as(u32, 1), plan_cuda.nodes_covered);
    const kid = plan_cuda.entries[0].kernel_id;
    try std.testing.expect(registry.entries[kid].supportsPlatform("cuda"));
}

test "cover: prefers longer signature when available (once fused kernels get explicit sigs)" {
    // This test will light up once we retrofit explicit signatures onto
    // fused_rms_residual etc. For now, it verifies the DP handles a single
    // multi-char signature correctly when one is introduced via an inline
    // kernel JSON (synthetic test would need a mock registry). Placeholder:
    // verify that single-char covering is idempotent (no regression).
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var plan = try cover("CCC", &registry, &index, .metal, defaultCostFn, null, a);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 3), plan.entries.len);
    try std.testing.expectEqual(@as(f64, 3.0), plan.total_cost);
}

// ============================================================================
// Wave 8.3: signature-dispatch unit tests (module-local; integration tests
// live in `src/test_signature_integration.zig`).
// ============================================================================

test "sigHash is deterministic and order-sensitive" {
    try std.testing.expectEqual(sigHash("C"), sigHash("C"));
    try std.testing.expectEqual(sigHash("CRP"), sigHash("CRP"));
    try std.testing.expect(sigHash("CRP") != sigHash("CRPX"));
    try std.testing.expect(sigHash("CR") != sigHash("RC"));
}

test "matchBySignature returns empty slice on no candidates" {
    const a = std.testing.allocator;
    const empty: []const SignatureCandidate = &.{};
    const hits = try matchBySignature("C", empty, .metal, a);
    defer a.free(hits);
    try std.testing.expectEqual(@as(usize, 0), hits.len);
}

test "matchBySignature agrees with shape dispatch on 'C'" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    const cands = try buildSignatureCandidates(&registry, a);
    defer a.free(cands);

    const hits_sig = try matchBySignature("C", cands, .metal, a);
    defer a.free(hits_sig);
    const hits_shape = try matchByShape("C", &registry, &index, .metal, a);
    defer a.free(hits_shape);

    try std.testing.expectEqual(hits_shape.len, hits_sig.len);
}
