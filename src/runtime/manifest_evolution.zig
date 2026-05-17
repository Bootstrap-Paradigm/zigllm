// manifest_evolution.zig — Cross-session manifest versioning + workload learning.
//
// Two concerns, both about Evolution (plan §VII "三尺度有界收敛"):
//
//   A. Version merge:
//      Manifest vN + Manifest vN+1 → Manifest vN+1 with
//      inherited cost_measurements (keyed on backend + path + past_seq,
//      freshness wins; non-conflict entries carried through).
//
//   B. Workload learn:
//      ServeLog (batch, seq) histogram → suggest ShapeBuckets that
//      cover 95% of observed traffic. Called offline (tools/workload_learn).
//
// No LLM in the loop; these are small pure functions that take data,
// emit decisions.

const std = @import("std");
const cs = @import("coststore.zig");

pub const ShapeBucket = struct {
    batch: u32,
    seq: u32,

    pub fn fits(self: ShapeBucket, req_batch: u32, req_seq: u32) bool {
        return self.batch >= req_batch and self.seq >= req_seq;
    }
};

pub const WorkloadObservation = struct {
    batch: u32,
    seq: u32,
    count: u32 = 1,
};

pub const WorkloadHistogram = struct {
    allocator: std.mem.Allocator,
    observations: std.ArrayList(WorkloadObservation) = .{},

    pub fn init(allocator: std.mem.Allocator) WorkloadHistogram {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *WorkloadHistogram) void {
        self.observations.deinit(self.allocator);
    }

    pub fn record(self: *WorkloadHistogram, batch: u32, seq: u32) !void {
        for (self.observations.items) |*o| {
            if (o.batch == batch and o.seq == seq) {
                o.count += 1;
                return;
            }
        }
        try self.observations.append(self.allocator, .{ .batch = batch, .seq = seq });
    }

    pub fn total(self: *const WorkloadHistogram) u64 {
        var s: u64 = 0;
        for (self.observations.items) |o| s += o.count;
        return s;
    }
};

pub const BucketSuggestion = struct {
    bucket: ShapeBucket,
    coverage: u32, // how many requests this bucket would absorb
};

/// Suggest a minimal set of ShapeBuckets that cover at least `coverage_target`
/// fraction (0.0-1.0) of observed traffic. Greedy: at each step pick the
/// bucket shape that covers the most uncovered requests.
///
/// Simple algorithm for initial impl:
///   1. Sort observations by count descending.
///   2. Pick the largest (batch, seq) among the top-K observations.
///   3. Merge observations into that bucket if they fit.
///   4. Repeat until coverage_target reached OR bucket budget exhausted.
pub fn suggestBuckets(
    hist: *const WorkloadHistogram,
    coverage_target: f32,
    max_buckets: u8,
    allocator: std.mem.Allocator,
) ![]BucketSuggestion {
    const t = hist.total();
    if (t == 0) return &.{};
    const target_count: u64 = @intFromFloat(@as(f64, @floatFromInt(t)) * coverage_target);

    const remaining = try allocator.alloc(WorkloadObservation, hist.observations.items.len);
    defer allocator.free(remaining);
    @memcpy(remaining, hist.observations.items);

    var suggestions = std.ArrayList(BucketSuggestion){};
    errdefer suggestions.deinit(allocator);

    var covered: u64 = 0;
    var nbuckets: u8 = 0;
    while (covered < target_count and nbuckets < max_buckets) {
        // Greedy set-cover: for each candidate seed shape, simulate how many
        // remaining observations it would absorb, pick the MAX. This fixes the
        // degenerate case where all observations have count=1 but differ in
        // (batch, seq) — the largest (batch, seq) absorbs everyone below it.
        var best_idx: usize = 0;
        var best_absorbed: u32 = 0;
        for (remaining, 0..) |candidate, ci| {
            if (candidate.count == 0) continue;
            const cand_bucket = ShapeBucket{ .batch = candidate.batch, .seq = candidate.seq };
            var absorbed: u32 = 0;
            for (remaining) |o| {
                if (o.count > 0 and cand_bucket.fits(o.batch, o.seq)) {
                    absorbed += o.count;
                }
            }
            if (absorbed > best_absorbed) {
                best_absorbed = absorbed;
                best_idx = ci;
            }
        }
        if (best_absorbed == 0) break;

        const seed = remaining[best_idx];
        const bucket = ShapeBucket{ .batch = seed.batch, .seq = seed.seq };

        // Absorb all observations that fit in this bucket.
        for (remaining) |*o| {
            if (o.count > 0 and bucket.fits(o.batch, o.seq)) {
                o.count = 0;
            }
        }
        covered += best_absorbed;
        try suggestions.append(allocator, .{ .bucket = bucket, .coverage = best_absorbed });
        nbuckets += 1;
    }

    return suggestions.toOwnedSlice(allocator);
}

/// Merge two CostStores: entries unique to each keep; on conflict, the newer
/// epoch AND higher confidence source wins. Used when loading vN manifest
/// atop vN-1 cost data during a rolling release.
pub fn mergeCostStores(
    old: *const cs.CostStore,
    newer: *cs.CostStore,
) !void {
    for (old.entries.items) |e| {
        const existing = newer.find(e.key);
        if (existing) |ne| {
            // Higher confidence wins (regardless of which manifest version it
            // came from). Runtime actually measured data is more reliable than
            // a rolling-release simulation.
            if (e.source.confidence() > ne.source.confidence()) {
                try newer.upsert(e);
            }
            continue;
        }
        try newer.upsert(e);
    }
}

// ============================================================
// Tests
// ============================================================

test "workload: histogram records requests and totals" {
    const a = std.testing.allocator;
    var h = WorkloadHistogram.init(a);
    defer h.deinit();
    try h.record(1, 128);
    try h.record(1, 128);
    try h.record(4, 512);
    try std.testing.expectEqual(@as(u64, 3), h.total());
    try std.testing.expectEqual(@as(usize, 2), h.observations.items.len);
}

test "workload: suggestBuckets greedy selects hot shape first" {
    const a = std.testing.allocator;
    var h = WorkloadHistogram.init(a);
    defer h.deinit();
    // Heavy traffic at (1, 128); some at (4, 512); a few outliers.
    var i: usize = 0;
    while (i < 100) : (i += 1) try h.record(1, 128);
    i = 0;
    while (i < 30) : (i += 1) try h.record(4, 512);
    try h.record(8, 2048);

    const s = try suggestBuckets(&h, 0.90, 4, a);
    defer a.free(s);
    try std.testing.expect(s.len >= 1);
    try std.testing.expect(s.len <= 4);
    // The first suggested bucket should cover the dominant (1, 128) shape.
    // Either (1, 128) itself if it was picked first, or larger bucket that absorbed it.
    const first_covers = s[0].coverage;
    try std.testing.expect(first_covers >= 100);
}

test "workload: 100% coverage target retrieves all shapes eventually" {
    const a = std.testing.allocator;
    var h = WorkloadHistogram.init(a);
    defer h.deinit();
    try h.record(1, 128);
    try h.record(4, 512);
    try h.record(8, 2048);

    const s = try suggestBuckets(&h, 1.0, 8, a);
    defer a.free(s);
    var total_covered: u32 = 0;
    for (s) |bs| total_covered += bs.coverage;
    try std.testing.expectEqual(@as(u32, 3), total_covered);
}

test "workload: max_buckets caps output size" {
    const a = std.testing.allocator;
    var h = WorkloadHistogram.init(a);
    defer h.deinit();
    var i: usize = 0;
    while (i < 10) : (i += 1) try h.record(@intCast(i + 1), @intCast((i + 1) * 64));

    const s = try suggestBuckets(&h, 1.0, 3, a);
    defer a.free(s);
    try std.testing.expect(s.len <= 3);
}

test "workload: empty histogram returns no suggestions" {
    const a = std.testing.allocator;
    var h = WorkloadHistogram.init(a);
    defer h.deinit();
    const s = try suggestBuckets(&h, 0.95, 4, a);
    defer a.free(s);
    try std.testing.expectEqual(@as(usize, 0), s.len);
}

test "manifest merge: newer store inherits old entries not present" {
    const a = std.testing.allocator;
    var old = try cs.CostStore.init(a);
    defer old.deinit();
    var new = try cs.CostStore.init(a);
    defer new.deinit();

    try old.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "m", .level = .l1_independent, .shape = .{ .m = 1 }, .bs = 1 },
        .time_us = 10.0,
        .source = .measured,
    });
    try new.upsert(.{
        .key = .{ .kernel_name = "flash", .backend = "m", .level = .l1_independent, .shape = .{ .m = 1 }, .bs = 1 },
        .time_us = 5.0,
        .source = .measured,
    });

    try mergeCostStores(&old, &new);
    try std.testing.expectEqual(@as(usize, 2), new.entries.items.len);
    try std.testing.expect(new.find(.{ .kernel_name = "gemm", .backend = "m", .level = .l1_independent, .shape = .{ .m = 1 }, .bs = 1 }) != null);
    try std.testing.expect(new.find(.{ .kernel_name = "flash", .backend = "m", .level = .l1_independent, .shape = .{ .m = 1 }, .bs = 1 }) != null);
}

test "ShapeBucket.fits" {
    const b = ShapeBucket{ .batch = 8, .seq = 512 };
    try std.testing.expect(b.fits(1, 128));
    try std.testing.expect(b.fits(8, 512));
    try std.testing.expect(!b.fits(16, 128)); // batch overflow
    try std.testing.expect(!b.fits(1, 1024)); // seq overflow
}
