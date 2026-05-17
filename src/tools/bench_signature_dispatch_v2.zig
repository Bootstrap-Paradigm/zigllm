// bench_signature_dispatch_v2.zig — Wave 8.3-v2 multi-dimensional bench.
//
// Reproduces v1's measurements AND probes the dimensions v1 left unexplored,
// per `docs/dispatch_strategies_analysis_2026_04_19.md` §4.
//
// Dimensions swept
// ================
//   N scale        — 27 (real corpus) + 100 + 500 synthetic
//   Query pattern  — 1-char-heavy (v1), uniform-length, mixed-length,
//                    adversarial (many "Z" misses)
//   Cache state    — warm (default) + cold (thrash 256 MB buffer before trial)
//   Variant        — shape, signature v1 (matchBySignatureInto),
//                    V2a (matchBySignatureFromU64Into; precomputed hash),
//                    V2b (matchBySignatureSimdInto; NEON on aarch64)
//   Extra mode     — polymorphic (class_prefix match; shape can't express)
//
// Discipline
// ==========
//   * ≥10,000 iters × 256 burst per (N, pattern, cache, variant)
//   * 3 cold-start trials per cell
//   * Median + p99 reported (not mean) for every cell
//   * Correctness gate — V2a/V2b pick same KernelId as v1 on 100% of queries;
//     a mismatch prints BROKEN plus the offending (query, target) and refuses
//     to emit a "faster" verdict for that variant
//   * JSON report at the end: per-cell rows + winners table
//
// Output
// ======
//   Human-readable header + per-cell table (ns, median/p99, variant names).
//   Then machine-readable JSON block (see bench_signature_dispatch.zig for
//   the v1 block; the v2 block is a superset with arrays for all cells +
//   a "winners" object keyed by (N, pattern, cache) → best variant).
//
// Commands
// ========
//   zig build signature-dispatch-v2-bench -- [--iters N] [--trials T]
//   # or:
//   zigllm-bench signature-dispatch-v2

const std = @import("std");
const builtin = @import("builtin");
const common = @import("bench_common");
const bundle = @import("signature_dispatch_bundle");
const registry_mod = bundle.kernel_registry;
const algebra_match = bundle.algebra_match;

// ----------------------------------------------------------------------------
// Configuration
// ----------------------------------------------------------------------------

const BURST: u32 = 256;
const DEFAULT_ITERS: u32 = 10_000;
const DEFAULT_TRIALS: u32 = 3;
/// 256 MB thrash buffer size used to evict L1/L2 caches between trials in
/// the "cold" cache-state sweep. Sized to dwarf M1 Max's 12 MB L2.
const COLD_THRASH_BYTES: usize = 256 * 1024 * 1024;

const N_SCALES = [_]u32{ 27, 100, 500 };

const QueryPattern = enum {
    one_char_heavy, // v1 reproduction: 55% single-char, common + adversarial mix
    uniform_length, // every query exactly 3 chars
    mixed_length, // 1/2/3/6-char queries in even rotation
    adversarial, // ~80% "Z" / unknown signatures (cache miss dominant)

    pub fn name(self: QueryPattern) []const u8 {
        return switch (self) {
            .one_char_heavy => "1char",
            .uniform_length => "uniform3",
            .mixed_length => "mixed",
            .adversarial => "adversarial",
        };
    }
};

const CacheState = enum {
    warm,
    cold,

    pub fn name(self: CacheState) []const u8 {
        return switch (self) {
            .warm => "warm",
            .cold => "cold",
        };
    }
};

const Variant = enum {
    shape, // matchByShapeInto (v1 shape path)
    sig_v1, // matchBySignatureInto (v1 signature path)
    sig_v2a, // matchBySignatureFromU64Into (skip FNV-1a)
    sig_v2b, // matchBySignatureSimdInto (NEON on aarch64)
    polymorphic, // matchBySignatureClassInto (signature-only, shape can't express)

    pub fn name(self: Variant) []const u8 {
        return switch (self) {
            .shape => "shape",
            .sig_v1 => "sig_v1",
            .sig_v2a => "sig_v2a",
            .sig_v2b => "sig_v2b",
            .polymorphic => "polymorphic",
        };
    }
};

// ----------------------------------------------------------------------------
// Query distributions
// ----------------------------------------------------------------------------

const QUERY_1CHAR = [_][]const u8{
    "C", "C", "C", "C", "R", "R", "P", "P", "T", "D", "F",
    "CP", "RP", "CR", "PP",
    "CRC", "CRP", "RPC",
    "RPCPCP",
    "Z",
};

const QUERY_UNIFORM3 = [_][]const u8{
    "CRC", "CRP", "RPC", "CCC", "CPC", "RPC", "CRC", "CRP",
    "PCP", "RRR", "PPP", "CCR", "CPC", "RPP", "CCC", "CRR",
    "XYZ", "ZZZ", "QQQ", "ABC",
};

const QUERY_MIXED = [_][]const u8{
    "C", "CP", "CRC", "CRCP", "RPCPCP",
    "R", "RP", "CRP", "CPCP", "RRPP",
    "P", "PP", "PCP", "CCCP", "CCCCCC",
    "T", "CR", "CCC", "RCPR", "PPPPPP",
};

const QUERY_ADVERSARIAL = [_][]const u8{
    "Z",   "ZZ",   "ZZZ",  "ZZZZ",  "Z",    "XY",   "Q",    "QX",
    "WXYZ", "MMMM", "NNNN", "KKKK",  "Z",    "Z",    "Z",    "Z",
    "C",   "R",    "P",    "CRCP", // a handful of real signatures as contrast
};

fn queriesFor(pattern: QueryPattern) []const []const u8 {
    return switch (pattern) {
        .one_char_heavy => &QUERY_1CHAR,
        .uniform_length => &QUERY_UNIFORM3,
        .mixed_length => &QUERY_MIXED,
        .adversarial => &QUERY_ADVERSARIAL,
    };
}

// ----------------------------------------------------------------------------
// Synthetic corpus generator — build a larger SignatureCandidate array at
// runtime so we can probe N=100 / 500 without editing kernel_schema/.
// ----------------------------------------------------------------------------

const SYNTH_SIGS = [_][]const u8{
    "C",  "R",  "P",  "T",  "D",  "F",
    "CP", "RP", "CR", "PP", "CC", "RR",
    "CRC", "CRP", "RPC", "PCP", "CCC", "RRR", "PPP", "CRR",
    "CRCP", "RPCP", "CCCP", "RRPP", "PPPP",
    "RPCPCP", "CCCRPP",
};

/// Build a candidate list of exactly `n` entries. The first `min(n, base.len)`
/// entries come from the real corpus; the rest are synthesized by cycling
/// through `SYNTH_SIGS` and varying the platform mask.
fn buildSyntheticCandidates(
    base: []const algebra_match.SignatureCandidate,
    n: usize,
    allocator: std.mem.Allocator,
) ![]algebra_match.SignatureCandidate {
    const out = try allocator.alloc(algebra_match.SignatureCandidate, n);
    const base_take = @min(n, base.len);
    @memcpy(out[0..base_take], base[0..base_take]);

    var idx: usize = base_take;
    var rot: usize = 0;
    while (idx < n) : (idx += 1) {
        const sig_str = SYNTH_SIGS[rot % SYNTH_SIGS.len];
        rot += 1;
        const pm: algebra_match.PlatformMask = .{
            .metal = (idx % 2 == 0),
            .cuda = (idx % 3 == 0),
            .cpu = true,
            .ane = (idx % 5 == 0),
            .vulkan = false,
            .metal_ane = false,
            .metal_alt = (idx % 7 == 0),
        };
        out[idx] = .{
            .sig_hash = algebra_match.sigHash(sig_str),
            .sig_str = sig_str,
            .kernel_id = @intCast(idx % std.math.maxInt(algebra_match.KernelId)),
            .platform_mask = pm,
        };
    }
    return out;
}

// ----------------------------------------------------------------------------
// Timer helpers
// ----------------------------------------------------------------------------

fn medianSorted(xs: []const u64) u64 {
    if (xs.len == 0) return 0;
    return xs[xs.len / 2];
}

fn p99Sorted(xs: []const u64) u64 {
    if (xs.len == 0) return 0;
    const idx = (xs.len * 99) / 100;
    const i = if (idx >= xs.len) xs.len - 1 else idx;
    return xs[i];
}

const TrialStat = struct {
    median_ns: u64,
    p99_ns: u64,
    /// Mean in ns; reported as a tie-breaker when median is small-integer.
    mean_ns: f64,
};

fn queryFor(pool: []const []const u8, i: usize) []const u8 {
    return pool[i % pool.len];
}

/// Thrash 256 MB of memory to evict L1/L2. Used in `cold` cache state between
/// trials. Uses a volatile-ish read + xor accumulator to defeat DCE.
fn thrashCache(buf: []u8) u64 {
    var acc: u64 = 0x9e3779b97f4a7c15;
    var i: usize = 0;
    while (i < buf.len) : (i += 64) {
        acc ^= @as(u64, buf[i]) | (@as(u64, buf[i + 1]) << 8);
    }
    std.mem.doNotOptimizeAway(acc);
    return acc;
}

// ----------------------------------------------------------------------------
// Per-variant timing routines. Each returns a TrialStat derived from
// `iters` samples, each a burst of `BURST` lookups divided by BURST.
// ----------------------------------------------------------------------------

fn timeShape(
    iters: u32,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    pool: []const []const u8,
    target: algebra_match.Target,
    samples: []u64,
) !TrialStat {
    var out_buf: [1024]algebra_match.KernelId = undefined;
    var anti: usize = 0;
    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const q = queryFor(pool, i + b);
            const n = algebra_match.matchByShapeInto(q, registry, index, target, &out_buf) catch 0;
            anti +%= n;
            anti +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti);
    const total: u64 = @as(u64, @intCast(end - start));
    const calls = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .mean_ns = @as(f64, @floatFromInt(total)) / calls,
    };
}

fn timeSigV1(
    iters: u32,
    cands: []const algebra_match.SignatureCandidate,
    pool: []const []const u8,
    target: algebra_match.Target,
    samples: []u64,
) !TrialStat {
    var out_buf: [1024]algebra_match.KernelId = undefined;
    var anti: usize = 0;
    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const q = queryFor(pool, i + b);
            const n = algebra_match.matchBySignatureInto(q, cands, target, &out_buf) catch 0;
            anti +%= n;
            anti +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti);
    const total: u64 = @as(u64, @intCast(end - start));
    const calls = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .mean_ns = @as(f64, @floatFromInt(total)) / calls,
    };
}

fn timeSigV2a(
    iters: u32,
    cands: []const algebra_match.SignatureCandidate,
    pool: []const []const u8,
    pool_sigs: []const u64,
    target: algebra_match.Target,
    samples: []u64,
) !TrialStat {
    _ = pool; // unused — V2a consumes precomputed u64
    var out_buf: [1024]algebra_match.KernelId = undefined;
    var anti: usize = 0;
    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const idx = (i + b) % pool_sigs.len;
            const sig = pool_sigs[idx];
            const n = algebra_match.matchBySignatureFromU64Into(sig, cands, target, &out_buf) catch 0;
            anti +%= n;
            anti +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti);
    const total: u64 = @as(u64, @intCast(end - start));
    const calls = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .mean_ns = @as(f64, @floatFromInt(total)) / calls,
    };
}

fn timeSigV2b(
    iters: u32,
    cands: []const algebra_match.SignatureCandidate,
    pool: []const []const u8,
    target: algebra_match.Target,
    samples: []u64,
) !TrialStat {
    var out_buf: [1024]algebra_match.KernelId = undefined;
    var anti: usize = 0;
    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const q = queryFor(pool, i + b);
            const n = algebra_match.matchBySignatureSimdInto(q, cands, target, &out_buf) catch 0;
            anti +%= n;
            anti +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti);
    const total: u64 = @as(u64, @intCast(end - start));
    const calls = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .mean_ns = @as(f64, @floatFromInt(total)) / calls,
    };
}

fn timePolymorphic(
    iters: u32,
    cands: []const algebra_match.SignatureCandidate,
    pool: []const []const u8,
    target: algebra_match.Target,
    samples: []u64,
) !TrialStat {
    var out_buf: [1024]algebra_match.KernelId = undefined;
    var anti: usize = 0;
    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const q = queryFor(pool, i + b);
            // Use only the first char as the class prefix — matches "all
            // contraction kernels" / "all pointwise kernels" etc.
            const prefix = if (q.len > 0) q[0..1] else q;
            const n = algebra_match.matchBySignatureClassInto(prefix, cands, target, &out_buf) catch 0;
            anti +%= n;
            anti +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti);
    const total: u64 = @as(u64, @intCast(end - start));
    const calls = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .mean_ns = @as(f64, @floatFromInt(total)) / calls,
    };
}

// ----------------------------------------------------------------------------
// Correctness gate: V2a + V2b must pick the same KernelId multiset as v1
// (sig_v1) on every query. Shape is checked for parity too. If any variant
// diffs on any query, we flag it BROKEN and suppress its "wins" verdict.
// ----------------------------------------------------------------------------

fn kernelsEq(a: []const algebra_match.KernelId, b: []const algebra_match.KernelId) bool {
    if (a.len != b.len) return false;
    var i: usize = 0;
    while (i < a.len) : (i += 1) if (a[i] != b[i]) return false;
    return true;
}

const CorrectnessReport = struct {
    shape_diffs: u32,
    v2a_diffs: u32,
    v2b_diffs: u32,
    /// First offending query per variant (for repro messages).
    first_bad_shape: ?[]const u8 = null,
    first_bad_v2a: ?[]const u8 = null,
    first_bad_v2b: ?[]const u8 = null,
};

fn correctnessGate(
    cands: []const algebra_match.SignatureCandidate,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    pool: []const []const u8,
    allocator: std.mem.Allocator,
) !CorrectnessReport {
    var rep: CorrectnessReport = .{ .shape_diffs = 0, .v2a_diffs = 0, .v2b_diffs = 0 };
    const targets = [_]algebra_match.Target{ .metal, .cuda, .cpu, .ane, .any };

    for (pool) |q| {
        for (targets) |t| {
            // Reference = v1 signature path on the real cands subset (first
            // registry.entries.len entries match the real registry).
            const real_n = @min(cands.len, registry.entries.len);
            const real_cands = cands[0..real_n];

            const ref = algebra_match.matchBySignature(q, real_cands, t, allocator) catch continue;
            defer allocator.free(ref);

            // Shape (only exists for the real corpus)
            const shape = algebra_match.matchByShape(q, registry, index, t, allocator) catch continue;
            defer allocator.free(shape);
            const shape_mut = try allocator.dupe(algebra_match.KernelId, shape);
            defer allocator.free(shape_mut);
            const ref_mut = try allocator.dupe(algebra_match.KernelId, ref);
            defer allocator.free(ref_mut);
            std.mem.sort(algebra_match.KernelId, shape_mut, {}, std.sort.asc(algebra_match.KernelId));
            std.mem.sort(algebra_match.KernelId, ref_mut, {}, std.sort.asc(algebra_match.KernelId));
            if (!kernelsEq(shape_mut, ref_mut)) {
                rep.shape_diffs += 1;
                if (rep.first_bad_shape == null) rep.first_bad_shape = q;
            }

            // V2a (precomputed u64)
            const sig = algebra_match.sigHash(q);
            const v2a = algebra_match.matchBySignatureFromU64(sig, real_cands, t, allocator) catch continue;
            defer allocator.free(v2a);
            const v2a_mut = try allocator.dupe(algebra_match.KernelId, v2a);
            defer allocator.free(v2a_mut);
            std.mem.sort(algebra_match.KernelId, v2a_mut, {}, std.sort.asc(algebra_match.KernelId));
            if (!kernelsEq(v2a_mut, ref_mut)) {
                rep.v2a_diffs += 1;
                if (rep.first_bad_v2a == null) rep.first_bad_v2a = q;
            }

            // V2b (SIMD)
            const v2b = algebra_match.matchBySignatureSimd(q, real_cands, t, allocator) catch continue;
            defer allocator.free(v2b);
            const v2b_mut = try allocator.dupe(algebra_match.KernelId, v2b);
            defer allocator.free(v2b_mut);
            std.mem.sort(algebra_match.KernelId, v2b_mut, {}, std.sort.asc(algebra_match.KernelId));
            if (!kernelsEq(v2b_mut, ref_mut)) {
                rep.v2b_diffs += 1;
                if (rep.first_bad_v2b == null) rep.first_bad_v2b = q;
            }
        }
    }
    return rep;
}

// ----------------------------------------------------------------------------
// Cell result + aggregation
// ----------------------------------------------------------------------------

const Cell = struct {
    n: u32,
    pattern: QueryPattern,
    cache: CacheState,
    variant: Variant,
    median_ns: u64,
    p99_ns: u64,
    mean_ns: f64,
    broken: bool = false,
};

// ----------------------------------------------------------------------------
// Main
// ----------------------------------------------------------------------------

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);

    var iters: u32 = DEFAULT_ITERS;
    var trials: u32 = DEFAULT_TRIALS;
    var quick: bool = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--iters") and i + 1 < args.len) {
            iters = std.fmt.parseInt(u32, args[i + 1], 10) catch iters;
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--trials") and i + 1 < args.len) {
            trials = std.fmt.parseInt(u32, args[i + 1], 10) catch trials;
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--quick")) {
            quick = true;
            iters = 2_000;
            trials = 2;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            common.writeFmt(
                \\signature-dispatch-v2-bench — Wave 8.3-v2 multi-dimensional sweep.
                \\
                \\usage: signature-dispatch-v2-bench [--iters N] [--trials T] [--quick]
                \\
                \\  --iters N    iterations per trial (default {d})
                \\  --trials T   cold-start trials (default {d})
                \\  --quick      small/fast run for CI (iters=2000, trials=2)
                \\
                \\Sweeps N={{27,100,500}} × pattern={{1char,uniform3,mixed,adv}} ×
                \\cache={{warm,cold}} × variant={{shape,sig_v1,sig_v2a,sig_v2b,poly}}.
                \\
                \\Prints a human-readable table plus a JSON block at the end.
                \\
            , .{ DEFAULT_ITERS, DEFAULT_TRIALS });
            return;
        }
    }

    common.writeFmt(
        "=== Wave 8.3-v2 signature-dispatch multi-dim bench ===\n  iters={d} trials={d} arch={s}\n\n",
        .{ iters, trials, @tagName(builtin.cpu.arch) },
    );

    // --- Load real registry ---
    var registry = try registry_mod.loadBundled(alloc);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, alloc);
    defer index.deinit();

    const real_cands = try algebra_match.buildSignatureCandidates(&registry, alloc);
    defer alloc.free(real_cands);

    common.writeFmt("  real corpus: {d} kernels\n", .{registry.entries.len});

    // --- Correctness gate across every pattern; use the union of all query
    // pools so we do not miss any edge case.
    const all_pools = [_][]const []const u8{
        &QUERY_1CHAR, &QUERY_UNIFORM3, &QUERY_MIXED, &QUERY_ADVERSARIAL,
    };
    var tot_shape: u32 = 0;
    var tot_v2a: u32 = 0;
    var tot_v2b: u32 = 0;
    var first_v2a_bad: ?[]const u8 = null;
    var first_v2b_bad: ?[]const u8 = null;
    for (all_pools) |pool| {
        const rep = try correctnessGate(real_cands, &registry, &index, pool, alloc);
        tot_shape += rep.shape_diffs;
        tot_v2a += rep.v2a_diffs;
        tot_v2b += rep.v2b_diffs;
        if (rep.first_bad_v2a) |q| {
            if (first_v2a_bad == null) first_v2a_bad = q;
        }
        if (rep.first_bad_v2b) |q| {
            if (first_v2b_bad == null) first_v2b_bad = q;
        }
    }
    common.writeFmt(
        "  correctness: shape_diffs={d}  v2a_diffs={d}  v2b_diffs={d}\n",
        .{ tot_shape, tot_v2a, tot_v2b },
    );
    if (first_v2a_bad) |q| common.writeFmt("    V2a first bad query: \"{s}\"\n", .{q});
    if (first_v2b_bad) |q| common.writeFmt("    V2b first bad query: \"{s}\"\n", .{q});
    const v2a_broken = tot_v2a > 0;
    const v2b_broken = tot_v2b > 0;

    // --- Build synthetic corpora for N = 100, 500 ---
    const cands_100 = try buildSyntheticCandidates(real_cands, 100, alloc);
    defer alloc.free(cands_100);
    const cands_500 = try buildSyntheticCandidates(real_cands, 500, alloc);
    defer alloc.free(cands_500);

    // --- Allocate cold-cache thrash buffer once ---
    const cold_buf = try alloc.alignedAlloc(u8, std.mem.Alignment.@"64", COLD_THRASH_BYTES);
    defer alloc.free(cold_buf);
    @memset(cold_buf, 0xa5);

    // --- Allocate sample buffer (reused per trial) ---
    const samples = try alloc.alloc(u64, iters);
    defer alloc.free(samples);

    // --- Results table ---
    var cells = std.ArrayList(Cell){};
    defer cells.deinit(alloc);

    // --- Sweep ---
    const patterns = [_]QueryPattern{
        .one_char_heavy, .uniform_length, .mixed_length, .adversarial,
    };
    const cache_states = [_]CacheState{ .warm, .cold };
    const variants = [_]Variant{ .shape, .sig_v1, .sig_v2a, .sig_v2b, .polymorphic };

    common.writeFmt(
        "\n{s:<4} {s:<4} {s:<12} {s:<5} {s:<11} {s:>10} {s:>8} {s:>10}\n",
        .{ "N", "pat", "pattern", "cache", "variant", "med_ns", "p99_ns", "mean_ns" },
    );
    common.writeFmt(
        "---- ---- ------------ ----- ----------- ---------- -------- ----------\n",
        .{},
    );

    for (N_SCALES) |n_scale| {
        const use_cands: []const algebra_match.SignatureCandidate = switch (n_scale) {
            27 => real_cands,
            100 => cands_100,
            500 => cands_500,
            else => unreachable,
        };
        for (patterns) |pat| {
            const pool = queriesFor(pat);
            // Precompute pool sigs (for V2a). We re-hash here once per cell
            // to simulate graph-time caching — not in the hot loop.
            const pool_sigs = try alloc.alloc(u64, pool.len);
            defer alloc.free(pool_sigs);
            for (pool, 0..) |q, k| pool_sigs[k] = algebra_match.sigHash(q);

            for (cache_states) |cache| {
                for (variants) |variant| {
                    // Sig V2b falls back to scalar on non-aarch64. Still
                    // measure — that IS the signal: does our scalar fallback
                    // happen to beat v1's body on the x86_64 path? Document.

                    // Polymorphic against N=27 corpus is tiny; still run.

                    // Shape path only supports the real 27-kernel registry
                    // (the synthetic corpus doesn't build a SignatureIndex).
                    // For N>27, skip the shape cell to keep the table honest.
                    if (variant == .shape and n_scale != 27) continue;

                    // Warm-up 200 iters (same code path).
                    var w: u32 = 0;
                    var warmup_anti: usize = 0;
                    var warm_buf: [1024]algebra_match.KernelId = undefined;
                    while (w < 200) : (w += 1) {
                        const q = queryFor(pool, w);
                        switch (variant) {
                            .shape => {
                                const nn = algebra_match.matchByShapeInto(q, &registry, &index, .metal, &warm_buf) catch 0;
                                warmup_anti +%= nn;
                            },
                            .sig_v1 => {
                                const nn = algebra_match.matchBySignatureInto(q, use_cands, .metal, &warm_buf) catch 0;
                                warmup_anti +%= nn;
                            },
                            .sig_v2a => {
                                const nn = algebra_match.matchBySignatureFromU64Into(pool_sigs[w % pool_sigs.len], use_cands, .metal, &warm_buf) catch 0;
                                warmup_anti +%= nn;
                            },
                            .sig_v2b => {
                                const nn = algebra_match.matchBySignatureSimdInto(q, use_cands, .metal, &warm_buf) catch 0;
                                warmup_anti +%= nn;
                            },
                            .polymorphic => {
                                const prefix = if (q.len > 0) q[0..1] else q;
                                const nn = algebra_match.matchBySignatureClassInto(prefix, use_cands, .metal, &warm_buf) catch 0;
                                warmup_anti +%= nn;
                            },
                        }
                    }
                    std.mem.doNotOptimizeAway(warmup_anti);

                    // Trials
                    var med_per_trial = try alloc.alloc(u64, trials);
                    defer alloc.free(med_per_trial);
                    var p99_per_trial = try alloc.alloc(u64, trials);
                    defer alloc.free(p99_per_trial);
                    var mean_per_trial = try alloc.alloc(f64, trials);
                    defer alloc.free(mean_per_trial);

                    var tr: u32 = 0;
                    while (tr < trials) : (tr += 1) {
                        if (cache == .cold) {
                            _ = thrashCache(cold_buf);
                        }
                        const stat = switch (variant) {
                            .shape => try timeShape(iters, &registry, &index, pool, .metal, samples),
                            .sig_v1 => try timeSigV1(iters, use_cands, pool, .metal, samples),
                            .sig_v2a => try timeSigV2a(iters, use_cands, pool, pool_sigs, .metal, samples),
                            .sig_v2b => try timeSigV2b(iters, use_cands, pool, .metal, samples),
                            .polymorphic => try timePolymorphic(iters, use_cands, pool, .metal, samples),
                        };
                        med_per_trial[tr] = stat.median_ns;
                        p99_per_trial[tr] = stat.p99_ns;
                        mean_per_trial[tr] = stat.mean_ns;
                    }
                    std.mem.sort(u64, med_per_trial, {}, std.sort.asc(u64));
                    std.mem.sort(u64, p99_per_trial, {}, std.sort.asc(u64));
                    std.mem.sort(f64, mean_per_trial, {}, std.sort.asc(f64));

                    const broken = (variant == .sig_v2a and v2a_broken) or
                        (variant == .sig_v2b and v2b_broken);

                    const cell: Cell = .{
                        .n = n_scale,
                        .pattern = pat,
                        .cache = cache,
                        .variant = variant,
                        .median_ns = medianSorted(med_per_trial),
                        .p99_ns = medianSorted(p99_per_trial),
                        .mean_ns = mean_per_trial[mean_per_trial.len / 2],
                        .broken = broken,
                    };
                    try cells.append(alloc, cell);

                    common.writeFmt(
                        "{d:<4} {d:<4} {s:<12} {s:<5} {s:<11} {d:>10} {d:>8} {d:>10.2}{s}\n",
                        .{
                            n_scale,
                            pool.len,
                            pat.name(),
                            cache.name(),
                            variant.name(),
                            cell.median_ns,
                            cell.p99_ns,
                            cell.mean_ns,
                            if (broken) "  BROKEN" else "",
                        },
                    );
                }
            }
        }
    }

    // --- Winners table: per (n, pattern, cache), which variant has the
    // lowest median (excluding BROKEN variants and polymorphic which is
    // a different question)
    common.writeFmt(
        "\n=== winners by (N, pattern, cache), lowest median_ns, excluding BROKEN + polymorphic ===\n",
        .{},
    );
    common.writeFmt("{s:<4} {s:<12} {s:<5} {s:<10} {s:>10}\n", .{ "N", "pattern", "cache", "winner", "med_ns" });
    common.writeFmt("---- ------------ ----- ---------- ----------\n", .{});

    for (N_SCALES) |n_scale| {
        for (patterns) |pat| {
            for (cache_states) |cache| {
                var best_med: u64 = std.math.maxInt(u64);
                var best_variant: ?Variant = null;
                for (cells.items) |cell| {
                    if (cell.broken) continue;
                    if (cell.variant == .polymorphic) continue;
                    if (cell.n != n_scale) continue;
                    if (cell.pattern != pat) continue;
                    if (cell.cache != cache) continue;
                    if (cell.median_ns < best_med) {
                        best_med = cell.median_ns;
                        best_variant = cell.variant;
                    }
                }
                if (best_variant) |v| {
                    common.writeFmt(
                        "{d:<4} {s:<12} {s:<5} {s:<10} {d:>10}\n",
                        .{ n_scale, pat.name(), cache.name(), v.name(), best_med },
                    );
                }
            }
        }
    }

    // --- Decision table ---
    common.writeFmt(
        \\
        \\=== DECISION TABLE (Wave 8.3-v2) ===
        \\
    , .{});
    // Count wins per variant
    var wins = [_]u32{ 0, 0, 0, 0, 0 };
    for (N_SCALES) |n_scale| {
        for (patterns) |pat| {
            for (cache_states) |cache| {
                var best_med: u64 = std.math.maxInt(u64);
                var best_variant: ?Variant = null;
                for (cells.items) |cell| {
                    if (cell.broken) continue;
                    if (cell.variant == .polymorphic) continue;
                    if (cell.n != n_scale) continue;
                    if (cell.pattern != pat) continue;
                    if (cell.cache != cache) continue;
                    if (cell.median_ns < best_med) {
                        best_med = cell.median_ns;
                        best_variant = cell.variant;
                    }
                }
                if (best_variant) |v| {
                    wins[@intFromEnum(v)] += 1;
                }
            }
        }
    }
    common.writeFmt(
        "  shape_wins={d}  sig_v1_wins={d}  sig_v2a_wins={d}  sig_v2b_wins={d}  poly_wins={d}\n",
        .{ wins[0], wins[1], wins[2], wins[3], wins[4] },
    );
    const total_races: u32 = wins[0] + wins[1] + wins[2] + wins[3];
    // Signature family = v1 + v2a + v2b
    const sig_family: u32 = wins[1] + wins[2] + wins[3];
    const decision: []const u8 = if (v2a_broken or v2b_broken)
        "HOLD — correctness regression in V2a or V2b; fix before verdict"
    else if (sig_family == 0)
        "signature family never wins under measured workloads — consider archive only if no polymorphic consumer"
    else if (sig_family >= wins[0])
        "NOT ARCHIVE — signature family wins majority; V2a and/or V2b close the v1 gap"
    else
        "NOT ARCHIVE — signature family wins in some cells; retain for polymorphic + scale workloads";
    common.writeFmt("  decision: {s}\n", .{decision});

    // --- JSON block (machine-readable) ---
    common.writeFmt("\n{{\n", .{});
    common.writeFmt("  \"schema_version\": 2,\n", .{});
    common.writeFmt("  \"arch\": \"{s}\",\n", .{@tagName(builtin.cpu.arch)});
    common.writeFmt("  \"iters\": {d},\n", .{iters});
    common.writeFmt("  \"burst\": {d},\n", .{BURST});
    common.writeFmt("  \"trials\": {d},\n", .{trials});
    common.writeFmt("  \"correctness\": {{\n", .{});
    common.writeFmt("    \"shape_diffs\": {d},\n", .{tot_shape});
    common.writeFmt("    \"v2a_diffs\": {d},\n", .{tot_v2a});
    common.writeFmt("    \"v2b_diffs\": {d}\n", .{tot_v2b});
    common.writeFmt("  }},\n", .{});
    common.writeFmt("  \"wins\": {{\n", .{});
    common.writeFmt("    \"shape\": {d},\n", .{wins[0]});
    common.writeFmt("    \"sig_v1\": {d},\n", .{wins[1]});
    common.writeFmt("    \"sig_v2a\": {d},\n", .{wins[2]});
    common.writeFmt("    \"sig_v2b\": {d},\n", .{wins[3]});
    common.writeFmt("    \"polymorphic\": {d}\n", .{wins[4]});
    common.writeFmt("  }},\n", .{});
    common.writeFmt("  \"total_non_poly_races\": {d},\n", .{total_races});
    common.writeFmt("  \"decision\": \"{s}\",\n", .{decision});
    common.writeFmt("  \"cells\": [\n", .{});
    for (cells.items, 0..) |cell, idx| {
        const comma = if (idx + 1 == cells.items.len) "" else ",";
        common.writeFmt(
            "    {{ \"n\": {d}, \"pattern\": \"{s}\", \"cache\": \"{s}\", \"variant\": \"{s}\", \"median_ns\": {d}, \"p99_ns\": {d}, \"mean_ns\": {d:.4}, \"broken\": {s} }}{s}\n",
            .{
                cell.n, cell.pattern.name(), cell.cache.name(), cell.variant.name(),
                cell.median_ns, cell.p99_ns, cell.mean_ns,
                if (cell.broken) "true" else "false",
                comma,
            },
        );
    }
    common.writeFmt("  ]\n", .{});
    common.writeFmt("}}\n", .{});
}
