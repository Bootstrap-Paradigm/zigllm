// bucket_runtime.zig — Pre-compiled shape-bucket lookup at serve time.
//
// Ported from `experiments/52_bucket_runtime_spike/main.zig`. Serve-time
// cost = O(bucket_count). No JIT. On request of shape (batch, seq) we find
// the minimum-padding feasible bucket from a pre-registered list, return
// LateBoundMetadata with padding info, which drives DispatchPlan lookup.
//
// Greedy selection: choose bucket with smallest slack (batch_pad + seq_pad)
// among feasible (bucket ≥ request); tie-break on launchVolume then bucket
// shape. Exact match is an important fast-path (no padding cost).

const std = @import("std");

pub const Shape = struct {
    batch: usize,
    seq: usize,

    pub fn format(self: Shape, writer: *std.io.Writer) !void {
        try writer.print("({d},{d})", .{ self.batch, self.seq });
    }
};

pub const LateBoundMetadata = struct {
    request: Shape,
    bucket: Shape,
    padded_batch: usize,
    padded_seq: usize,
    batch_pad: usize,
    seq_pad: usize,
    exact: bool,

    pub fn launchVolume(self: LateBoundMetadata) usize {
        return self.padded_batch * self.padded_seq;
    }

    pub fn paddingRatio(self: LateBoundMetadata) f32 {
        const used = @as(f32, @floatFromInt(self.request.batch * self.request.seq));
        const padded = @as(f32, @floatFromInt(self.launchVolume()));
        if (padded == 0) return 0;
        return (padded - used) / padded;
    }
};

pub const Selection = union(enum) {
    choose: LateBoundMetadata,
    no_feasible_bucket: Shape,
};

pub const BucketRuntime = struct {
    buckets: []const Shape,

    pub fn init(buckets: []const Shape) BucketRuntime {
        return .{ .buckets = buckets };
    }

    pub fn select(self: BucketRuntime, request: Shape) Selection {
        var best: ?LateBoundMetadata = null;

        for (self.buckets) |b| {
            if (b.batch < request.batch) continue;
            if (b.seq < request.seq) continue;

            const candidate = LateBoundMetadata{
                .request = request,
                .bucket = b,
                .padded_batch = b.batch,
                .padded_seq = b.seq,
                .batch_pad = b.batch - request.batch,
                .seq_pad = b.seq - request.seq,
                .exact = b.batch == request.batch and b.seq == request.seq,
            };
            if (best == null or better(candidate, best.?)) best = candidate;
        }

        if (best) |meta| return .{ .choose = meta };
        return .{ .no_feasible_bucket = request };
    }

    fn better(a: LateBoundMetadata, b: LateBoundMetadata) bool {
        // Exact match beats everything
        if (a.exact and !b.exact) return true;
        if (!a.exact and b.exact) return false;

        const a_slack = a.batch_pad + a.seq_pad;
        const b_slack = b.batch_pad + b.seq_pad;
        if (a_slack != b_slack) return a_slack < b_slack;

        const av = a.launchVolume();
        const bv = b.launchVolume();
        if (av != bv) return av < bv;

        if (a.bucket.batch != b.bucket.batch) return a.bucket.batch < b.bucket.batch;
        return a.bucket.seq < b.bucket.seq;
    }

    /// Return all distinct bucket shapes registered (for manifest-build cross-ref).
    pub fn shapeList(self: BucketRuntime) []const Shape {
        return self.buckets;
    }
};

/// Cartesian product of two axis lists — a common way to build a small bucket set.
pub fn cartesian(
    allocator: std.mem.Allocator,
    batches: []const usize,
    seqs: []const usize,
) ![]Shape {
    const out = try allocator.alloc(Shape, batches.len * seqs.len);
    var i: usize = 0;
    for (batches) |b| for (seqs) |s| {
        out[i] = .{ .batch = b, .seq = s };
        i += 1;
    };
    return out;
}

test "bucket_runtime: exact match wins over padding" {
    const buckets = [_]Shape{
        .{ .batch = 1, .seq = 128 },
        .{ .batch = 4, .seq = 512 },
        .{ .batch = 4, .seq = 2048 },
    };
    const rt = BucketRuntime.init(&buckets);

    const sel = rt.select(.{ .batch = 4, .seq = 512 });
    switch (sel) {
        .choose => |m| {
            try std.testing.expect(m.exact);
            try std.testing.expectEqual(@as(usize, 0), m.batch_pad);
            try std.testing.expectEqual(@as(usize, 0), m.seq_pad);
        },
        else => return error.ExpectedExactMatch,
    }
}

test "bucket_runtime: minimum slack wins when no exact match" {
    const buckets = [_]Shape{
        .{ .batch = 4, .seq = 128 },
        .{ .batch = 4, .seq = 512 },
        .{ .batch = 4, .seq = 2048 },
    };
    const rt = BucketRuntime.init(&buckets);

    const sel = rt.select(.{ .batch = 3, .seq = 100 });
    switch (sel) {
        .choose => |m| {
            try std.testing.expect(!m.exact);
            try std.testing.expectEqual(@as(usize, 4), m.padded_batch);
            try std.testing.expectEqual(@as(usize, 128), m.padded_seq);
        },
        else => return error.ExpectedMatch,
    }
}

test "bucket_runtime: no feasible bucket → no_feasible_bucket" {
    const buckets = [_]Shape{ .{ .batch = 1, .seq = 128 } };
    const rt = BucketRuntime.init(&buckets);
    const sel = rt.select(.{ .batch = 4, .seq = 2048 });
    switch (sel) {
        .no_feasible_bucket => {},
        else => return error.ExpectedNoFeasible,
    }
}

test "bucket_runtime: padding ratio calculation" {
    const buckets = [_]Shape{.{ .batch = 4, .seq = 512 }};
    const rt = BucketRuntime.init(&buckets);
    const sel = rt.select(.{ .batch = 1, .seq = 128 });
    switch (sel) {
        .choose => |m| {
            const ratio = m.paddingRatio();
            // padded 2048, used 128 → ratio ≈ 0.9375
            try std.testing.expect(ratio > 0.9);
            try std.testing.expect(ratio < 1.0);
        },
        else => return error.ExpectedMatch,
    }
}

test "bucket_runtime: cartesian builds matrix of shapes" {
    const a = std.testing.allocator;
    const batches = [_]usize{ 1, 4, 8 };
    const seqs = [_]usize{ 128, 512, 2048 };
    const shapes = try cartesian(a, &batches, &seqs);
    defer a.free(shapes);
    try std.testing.expectEqual(@as(usize, 9), shapes.len);
    // Spot check a few
    try std.testing.expectEqual(Shape{ .batch = 1, .seq = 128 }, shapes[0]);
    try std.testing.expectEqual(Shape{ .batch = 8, .seq = 2048 }, shapes[8]);
}

test "bucket_runtime: tie-break picks smallest bucket volume" {
    // Two feasible buckets with same slack; smaller volume wins.
    const buckets = [_]Shape{
        .{ .batch = 4, .seq = 128 }, // slack on req (3, 100) = 1+28 = 29; volume 512
        .{ .batch = 8, .seq = 128 }, // slack = 5+28 = 33; volume 1024 — higher slack, skipped
        .{ .batch = 4, .seq = 512 }, // slack = 1+412 = 413 — skipped
    };
    const rt = BucketRuntime.init(&buckets);
    const sel = rt.select(.{ .batch = 3, .seq = 100 });
    switch (sel) {
        .choose => |m| {
            try std.testing.expectEqual(@as(usize, 4), m.bucket.batch);
            try std.testing.expectEqual(@as(usize, 128), m.bucket.seq);
        },
        else => return error.ExpectedMatch,
    }
}
