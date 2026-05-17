// bench_signature_dispatch.zig — Wave 8.3 latency bench harness.
//
// Compares the two dispatch paths in `src/ir/pass/algebra_match.zig`:
//
//   1. "shape" dispatch — existing: SignatureIndex.lookupExact (StringHashMap)
//      + platform filter. This is what production uses today.
//
//   2. "signature" dispatch — additive (Wave 8.3): matchBySignature
//      (u64 FNV-1a hash + linear SoA walk + strcmp guard + platform mask).
//
// Both paths are measured on the SAME kernel corpus with the SAME query
// distribution. The harness reports:
//
//   - median + p99 wall-clock ns per call over N=10,000 iterations
//   - memory footprint (bytes) of each path's lookup structure
//   - a correctness_diffs counter (# queries where the two paths disagree)
//
// The harness prints a machine-readable JSON block at the end. Consumers
// (CI, notebooks, the next-session reviewer) should parse that block; the
// human-readable table above it is for convenience.
//
// The recommendation embedded in the JSON is "connect" only if signature
// is ≥ 10% faster on median AND correctness_diffs == 0; else "archive".
//
// Usage:
//   zig build zigllm-bench -- signature-dispatch
//   # or directly:
//   zig build signature-dispatch-bench -- [--iters N] [--trials 3]

const std = @import("std");
const common = @import("bench_common");
const bundle = @import("signature_dispatch_bundle");
const registry_mod = bundle.kernel_registry;
const algebra_match = bundle.algebra_match;

/// The query distribution — signatures exercised during the timed loop.
/// Mix of 1-char (most common, hot path) + multi-char (rarer, tests the
/// linear walk on strcmp guard).
const QUERY_DIST = [_][]const u8{
    "C",  "C",  "C",  "C", // contraction dominates real workloads
    "R",  "R",
    "P",  "P",
    "T",  "D",  "F",
    "CP", "RP", "CR", "PP",
    "CRC", "CRP", "RPC",
    "RPCPCP",
    "Z", // adversarial: never matches
};

/// Pretty-print µs for a ns count.
fn nsToUs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1000.0;
}

/// Compute a robust median from a sorted slice.
fn medianSorted(xs: []const u64) u64 {
    if (xs.len == 0) return 0;
    return xs[xs.len / 2];
}

/// Compute a p99 from a sorted slice.
fn p99Sorted(xs: []const u64) u64 {
    if (xs.len == 0) return 0;
    const idx = (xs.len * 99) / 100;
    const i = if (idx >= xs.len) xs.len - 1 else idx;
    return xs[i];
}

const TrialStat = struct {
    median_ns: u64,
    p99_ns: u64,
    total_ns: u64,
    mean_ns: f64,
};

fn queryFor(i: usize) []const u8 {
    return QUERY_DIST[i % QUERY_DIST.len];
}

/// Measure pure lookup latency — no allocator in the hot loop. Uses the
/// `*Into(out_buf)` hot-path variants added alongside the alloc-returning
/// path. This is the latency "that matters" for real dispatch: the allocator
/// overhead is amortized by the upstream batch that owns the output buffer.
///
/// Micro-timing note: 1 ns granularity on macOS Darwin is ≥ 40 ns due to
/// mach_absolute_time quantization, so we amortize each sample over
/// `BURST` calls and divide. Use a rolling query index inside the burst so
/// the compiler can't hoist a single lookup out of the loop.
const BURST: u32 = 256;

fn timeShapeDispatch(
    iters: u32,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    allocator: std.mem.Allocator,
) !TrialStat {
    var samples = try allocator.alloc(u64, iters);
    defer allocator.free(samples);
    var out_buf: [64]algebra_match.KernelId = [_]algebra_match.KernelId{0} ** 64;
    var anti_dce: usize = 0;

    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const qq = queryFor(i + b);
            const n = try algebra_match.matchByShapeInto(qq, registry, index, .metal, &out_buf);
            anti_dce +%= n;
            anti_dce +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti_dce);

    const total: u64 = @as(u64, @intCast(end - start));
    const total_calls: f64 = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .total_ns = total,
        .mean_ns = @as(f64, @floatFromInt(total)) / total_calls,
    };
}

fn timeSignatureDispatch(
    iters: u32,
    cands: []const algebra_match.SignatureCandidate,
    allocator: std.mem.Allocator,
) !TrialStat {
    var samples = try allocator.alloc(u64, iters);
    defer allocator.free(samples);
    var out_buf: [64]algebra_match.KernelId = [_]algebra_match.KernelId{0} ** 64;
    var anti_dce: usize = 0;

    const start = std.time.nanoTimestamp();
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const t0 = std.time.nanoTimestamp();
        var b: u32 = 0;
        while (b < BURST) : (b += 1) {
            const qq = queryFor(i + b);
            const n = try algebra_match.matchBySignatureInto(qq, cands, .metal, &out_buf);
            anti_dce +%= n;
            anti_dce +%= @as(usize, out_buf[0]);
        }
        const t1 = std.time.nanoTimestamp();
        samples[i] = @as(u64, @intCast(t1 - t0)) / BURST;
    }
    const end = std.time.nanoTimestamp();
    std.mem.doNotOptimizeAway(anti_dce);

    const total: u64 = @as(u64, @intCast(end - start));
    const total_calls: f64 = @as(f64, @floatFromInt(iters)) * @as(f64, @floatFromInt(BURST));
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return .{
        .median_ns = medianSorted(samples),
        .p99_ns = p99Sorted(samples),
        .total_ns = total,
        .mean_ns = @as(f64, @floatFromInt(total)) / total_calls,
    };
}

/// Run the correctness gate — call both paths on each query, count disagreements.
/// A disagreement means the two paths return different KernelId multisets.
fn correctnessGate(
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    cands: []const algebra_match.SignatureCandidate,
    allocator: std.mem.Allocator,
) !u32 {
    var diffs: u32 = 0;
    for (QUERY_DIST) |q| {
        const targets = [_]algebra_match.Target{ .metal, .cuda, .cpu, .ane, .any };
        for (targets) |t| {
            const s = try algebra_match.matchBySignature(q, cands, t, allocator);
            defer allocator.free(s);
            const h = try algebra_match.matchByShape(q, registry, index, t, allocator);
            defer allocator.free(h);
            if (s.len != h.len) {
                diffs += 1;
                continue;
            }
            // Sort both, compare
            const s_mut = try allocator.dupe(algebra_match.KernelId, s);
            defer allocator.free(s_mut);
            const h_mut = try allocator.dupe(algebra_match.KernelId, h);
            defer allocator.free(h_mut);
            std.mem.sort(algebra_match.KernelId, s_mut, {}, std.sort.asc(algebra_match.KernelId));
            std.mem.sort(algebra_match.KernelId, h_mut, {}, std.sort.asc(algebra_match.KernelId));
            if (!std.mem.eql(algebra_match.KernelId, s_mut, h_mut)) {
                diffs += 1;
            }
        }
    }
    return diffs;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    // --- args ---
    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);

    var iters: u32 = 10_000;
    var trials: u32 = 3;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--iters") and i + 1 < args.len) {
            iters = std.fmt.parseInt(u32, args[i + 1], 10) catch iters;
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--trials") and i + 1 < args.len) {
            trials = std.fmt.parseInt(u32, args[i + 1], 10) catch trials;
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            common.writeFmt(
                \\signature-dispatch-bench — wave 8.3 latency + correctness gate
                \\
                \\usage: signature-dispatch-bench [--iters N] [--trials T]
                \\
                \\  --iters N     iterations per trial (default 10000)
                \\  --trials T    number of cold-start trials (default 3)
                \\
                \\prints a JSON recommendation block at the end.
                \\
            , .{});
            return;
        }
    }

    common.writeFmt("=== Wave 8.3 signature-dispatch bench ===\n", .{});
    common.writeFmt("  iters={d} per trial, trials={d}\n\n", .{ iters, trials });

    // --- load registry + build lookup structures ---
    var registry = try registry_mod.loadBundled(alloc);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, alloc);
    defer index.deinit();

    const cands = try algebra_match.buildSignatureCandidates(&registry, alloc);
    defer alloc.free(cands);

    common.writeFmt("  corpus: {d} kernels loaded from kernel_schema/kernels/*.json\n", .{registry.entries.len});

    // Build footprint:
    // - StringHashMap of SignatureIndex: ~bucket count * 64B + key string views
    //   The bucket count is next-pow-of-2 ≥ N*4/3 → for 27 kernels: 64 buckets.
    //   Value: std.StringHashMap.Managed with std.array_hash_map internals.
    // - SignatureCandidate list: N * sizeof(SignatureCandidate).
    const shape_approx_bytes = 64 * 64 + // buckets
        registry.entries.len * @sizeOf(usize) * 2; // key + value pointers
    const sig_footprint = cands.len * @sizeOf(algebra_match.SignatureCandidate);
    common.writeFmt("  shape-dispatch approx footprint: {d} B (StringHashMap)\n", .{shape_approx_bytes});
    common.writeFmt("  signature-dispatch footprint:    {d} B ({d} × {d}B SoA)\n\n", .{
        sig_footprint, cands.len, @sizeOf(algebra_match.SignatureCandidate),
    });

    // --- correctness gate (the "blocker" check) ---
    const diffs = try correctnessGate(&registry, &index, cands, alloc);
    common.writeFmt("  correctness_diffs: {d}  (0 = both paths agree on every (sig,target))\n\n", .{diffs});

    // --- warmup ---
    var warmup_i: usize = 0;
    while (warmup_i < 1000) : (warmup_i += 1) {
        const q = QUERY_DIST[warmup_i % QUERY_DIST.len];
        const a = try algebra_match.matchByShape(q, &registry, &index, .metal, alloc);
        alloc.free(a);
        const b = try algebra_match.matchBySignature(q, cands, .metal, alloc);
        alloc.free(b);
    }

    // --- timed trials ---
    var shape_medians = try alloc.alloc(u64, trials);
    defer alloc.free(shape_medians);
    var shape_p99s = try alloc.alloc(u64, trials);
    defer alloc.free(shape_p99s);
    var shape_means = try alloc.alloc(f64, trials);
    defer alloc.free(shape_means);
    var sig_medians = try alloc.alloc(u64, trials);
    defer alloc.free(sig_medians);
    var sig_p99s = try alloc.alloc(u64, trials);
    defer alloc.free(sig_p99s);
    var sig_means = try alloc.alloc(f64, trials);
    defer alloc.free(sig_means);

    common.writeFmt("  trial | shape_mean_ns | shape_p99 | sig_mean_ns | sig_p99 |\n", .{});
    common.writeFmt("  ------+---------------+-----------+-------------+---------+\n", .{});

    var trial_i: u32 = 0;
    while (trial_i < trials) : (trial_i += 1) {
        const shape_stat = try timeShapeDispatch(iters, &registry, &index, alloc);
        const sig_stat = try timeSignatureDispatch(iters, cands, alloc);
        shape_medians[trial_i] = shape_stat.median_ns;
        shape_p99s[trial_i] = shape_stat.p99_ns;
        shape_means[trial_i] = shape_stat.mean_ns;
        sig_medians[trial_i] = sig_stat.median_ns;
        sig_p99s[trial_i] = sig_stat.p99_ns;
        sig_means[trial_i] = sig_stat.mean_ns;
        common.writeFmt(
            "  {d:5} | {d:10.2} ns | {d:6} ns | {d:8.2} ns | {d:4} ns |\n",
            .{ trial_i, shape_stat.mean_ns, shape_stat.p99_ns, sig_stat.mean_ns, sig_stat.p99_ns },
        );
    }

    // --- aggregate (median of per-trial means — mean is the reliable stat
    // at sub-ns granularity; median is reported as a sanity check) ---
    std.mem.sort(u64, shape_medians, {}, std.sort.asc(u64));
    std.mem.sort(u64, shape_p99s, {}, std.sort.asc(u64));
    std.mem.sort(f64, shape_means, {}, std.sort.asc(f64));
    std.mem.sort(u64, sig_medians, {}, std.sort.asc(u64));
    std.mem.sort(u64, sig_p99s, {}, std.sort.asc(u64));
    std.mem.sort(f64, sig_means, {}, std.sort.asc(f64));
    const shape_med = medianSorted(shape_medians);
    const shape_p99 = medianSorted(shape_p99s);
    const shape_mean = shape_means[shape_means.len / 2];
    const sig_med = medianSorted(sig_medians);
    const sig_p99 = medianSorted(sig_p99s);
    const sig_mean = sig_means[sig_means.len / 2];

    // speedup computed on means (sub-ns precision) not integer medians.
    const speedup: f64 = if (sig_mean == 0.0) 0.0 else shape_mean / sig_mean;
    const mem_delta: i64 = @as(i64, @intCast(sig_footprint)) - @as(i64, @intCast(shape_approx_bytes));

    common.writeFmt("\n  === aggregate ===\n", .{});
    common.writeFmt("  shape_mean_ns   = {d:.2}  (median {d}, p99 {d})\n", .{ shape_mean, shape_med, shape_p99 });
    common.writeFmt("  sig_mean_ns     = {d:.2}  (median {d}, p99 {d})\n", .{ sig_mean, sig_med, sig_p99 });
    common.writeFmt("  speedup_factor  = {d:.3}x (shape / sig — >1 means sig is faster)\n", .{speedup});
    common.writeFmt("  memory_delta_B  = {d}  (signature minus shape)\n\n", .{mem_delta});

    // --- recommendation ---
    // "connect" iff signature ≥ 10% faster AND correctness_diffs == 0.
    const threshold: f64 = 1.10;
    const ok_correctness = (diffs == 0);
    const ok_speedup = (speedup >= threshold);
    const recommend_connect = ok_correctness and ok_speedup;

    const rationale: []const u8 = blk: {
        if (!ok_correctness) break :blk "correctness_diffs > 0 — signature path misroutes; must archive";
        if (!ok_speedup and speedup < 1.0) break :blk "signature path is slower than shape path on this corpus";
        if (!ok_speedup) break :blk "signature path not ≥10% faster — complexity not justified";
        break :blk "signature path is ≥10% faster AND correctness-equivalent — keep + wire";
    };

    // --- JSON block (the machine-readable contract) ---
    common.writeFmt(
        \\{{
        \\  "signature_median_ns": {d},
        \\  "signature_p99_ns": {d},
        \\  "signature_mean_ns": {d:.4},
        \\  "shape_median_ns": {d},
        \\  "shape_p99_ns": {d},
        \\  "shape_mean_ns": {d:.4},
        \\  "speedup_factor": {d:.4},
        \\  "memory_overhead_bytes": {d},
        \\  "correctness_diffs": {d},
        \\  "corpus_kernels": {d},
        \\  "iters_per_trial": {d},
        \\  "burst_per_iter": {d},
        \\  "trials": {d},
        \\  "recommendation": "{s}",
        \\  "rationale": "{s}"
        \\}}
        \\
    ,
        .{
            sig_med, sig_p99, sig_mean,
            shape_med, shape_p99, shape_mean,
            speedup,
            mem_delta,
            diffs,
            registry.entries.len,
            iters,
            BURST,
            trials,
            if (recommend_connect) "connect" else "archive",
            rationale,
        },
    );
}
