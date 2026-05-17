// embed_router.zig — routing policy over multiple Providers.
//
// Category position:
//
//   One Provider is an endomorphism on [Request] → [Vector]. The
//   *category of Providers* has objects = Provider instances and
//   morphisms = "can substitute for" (up to quality bound). A Router
//   is a NATURAL TRANSFORMATION picking one concrete morphism per
//   batch based on policy.
//
// Why this matters:
//
//   - Today's use case: two Providers — BGE-small on GPU for fast ingest,
//     Octen on GPU for quality queries. Router decides per request.
//   - Tomorrow: add ANE Provider for small-model parallel stream;
//     Router puts BGE-small on ANE + Octen on GPU simultaneously.
//   - Day after: add RemoteProvider federating to another host;
//     Router falls over on local overload.
//
// A Router is intentionally NOT the Scheduler. The Scheduler handles
// queueing/cache/dedup/chunking over ONE Provider's batch. The Router
// picks which Scheduler (and therefore which Provider) a given
// request belongs to. Composition:
//
//   submit_one(request)
//     → Router.route(request) returns *Scheduler
//     → that Scheduler runs embed() on that Provider
//
// Design invariants:
//
//   1. Routing is deterministic given router state. Two submits of the
//      same request hitting an empty router produce the same provider
//      choice (lets us test the router independently).
//   2. Routers do NOT buffer jobs. They make a decision; actual queueing
//      lives in the downstream AsyncScheduler.
//   3. Routers may MUTATE their internal state (e.g. round-robin index)
//      — so route() takes a *Router.
//   4. Output dimensions must be reconcilable. A router over providers
//      with different n_dim is only valid when the downstream consumer
//      (e.g. a matryoshka-truncating store) can handle heterogeneity.
//      For v1 we require all providers share one n_dim — asserted at
//      router construction.

const std = @import("std");
const embed_provider = @import("embed_provider.zig");
const embed_scheduler = @import("embed_scheduler.zig");

pub const Provider = embed_provider.Provider;
pub const Request = embed_provider.Request;
pub const Scheduler = embed_scheduler.Scheduler;

pub const Lane = struct {
    /// Human-readable name — matches the Provider's name by convention.
    name: []const u8,
    /// The Provider whose embed() will be called.
    provider: Provider,
    /// Relative cost weight (higher = more expensive). Used by policies
    /// that minimise cost × latency. Informational only for the default
    /// round-robin policy.
    cost_weight: f32 = 1.0,
    /// Optional quality rank (0 = highest). Policies may prefer higher-
    /// quality lanes for specific workloads (e.g. rerank at inference).
    quality_rank: u8 = 0,
};

pub const Policy = enum {
    /// Always pick the first lane. Degenerate single-provider case.
    /// Most useful for migration — serve_embed's current single-model
    /// deployment looks like Policy.first with one lane.
    first,
    /// Cycle through lanes request-by-request. Balances load when lanes
    /// have similar throughput. No feedback from measured latency.
    round_robin,
    /// Pick based on text length — short → fast lane, long → quality lane.
    /// Simple policy useful for two-provider (fast, quality) deployments.
    length_threshold,
};

pub const Config = struct {
    lanes: []const Lane,
    policy: Policy = .first,
    /// For policy=length_threshold: texts shorter than this (in bytes)
    /// go to lane index 0 (the "fast" lane); longer go to lane index 1
    /// (the "quality" lane).
    length_threshold_bytes: usize = 256,
};

pub const Router = struct {
    cfg: Config,
    /// Round-robin cursor — only used by Policy.round_robin.
    rr: usize = 0,

    pub fn init(cfg: Config) !Router {
        if (cfg.lanes.len == 0) return error.NoLanes;
        const n_dim = cfg.lanes[0].provider.n_dim;
        for (cfg.lanes) |l| {
            if (l.provider.n_dim != n_dim) return error.LaneDimMismatch;
        }
        if (cfg.policy == .length_threshold and cfg.lanes.len < 2) {
            return error.PolicyRequiresTwoLanes;
        }
        return .{ .cfg = cfg };
    }

    /// Pick the lane that should handle this request. Returns an index
    /// into `cfg.lanes`.
    pub fn route(self: *Router, request: Request) usize {
        return switch (self.cfg.policy) {
            .first => 0,
            .round_robin => blk: {
                const idx = self.rr;
                self.rr = (self.rr + 1) % self.cfg.lanes.len;
                break :blk idx;
            },
            .length_threshold => if (request.text.len < self.cfg.length_threshold_bytes)
                @as(usize, 0)
            else
                @as(usize, 1),
        };
    }

    pub fn nDim(self: *const Router) u32 {
        return self.cfg.lanes[0].provider.n_dim;
    }

    pub fn laneCount(self: *const Router) usize {
        return self.cfg.lanes.len;
    }
};

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

test "init rejects empty lanes" {
    try testing.expectError(error.NoLanes, Router.init(.{ .lanes = &.{} }));
}

test "init rejects mismatched dims" {
    var f1 = embed_provider.FakeProvider{ .n_dim = 8 };
    var f2 = embed_provider.FakeProvider{ .n_dim = 16 };
    const lanes = [_]Lane{
        .{ .name = "a", .provider = f1.provider() },
        .{ .name = "b", .provider = f2.provider() },
    };
    try testing.expectError(error.LaneDimMismatch, Router.init(.{ .lanes = &lanes }));
}

test "first policy always picks lane 0" {
    var f1 = embed_provider.FakeProvider{ .n_dim = 8 };
    var f2 = embed_provider.FakeProvider{ .n_dim = 8 };
    const lanes = [_]Lane{
        .{ .name = "a", .provider = f1.provider() },
        .{ .name = "b", .provider = f2.provider() },
    };
    var r = try Router.init(.{ .lanes = &lanes, .policy = .first });
    for (0..10) |i| {
        var buf: [8]u8 = undefined;
        const text = try std.fmt.bufPrint(&buf, "t-{d}", .{i});
        try testing.expectEqual(@as(usize, 0), r.route(Request.of(text)));
    }
}

test "round_robin cycles through lanes" {
    var f1 = embed_provider.FakeProvider{ .n_dim = 4 };
    var f2 = embed_provider.FakeProvider{ .n_dim = 4 };
    var f3 = embed_provider.FakeProvider{ .n_dim = 4 };
    const lanes = [_]Lane{
        .{ .name = "a", .provider = f1.provider() },
        .{ .name = "b", .provider = f2.provider() },
        .{ .name = "c", .provider = f3.provider() },
    };
    var r = try Router.init(.{ .lanes = &lanes, .policy = .round_robin });
    try testing.expectEqual(@as(usize, 0), r.route(Request.of("x")));
    try testing.expectEqual(@as(usize, 1), r.route(Request.of("y")));
    try testing.expectEqual(@as(usize, 2), r.route(Request.of("z")));
    try testing.expectEqual(@as(usize, 0), r.route(Request.of("w")));
}

test "length_threshold routes short → lane 0, long → lane 1" {
    var f1 = embed_provider.FakeProvider{ .n_dim = 4 };
    var f2 = embed_provider.FakeProvider{ .n_dim = 4 };
    const lanes = [_]Lane{
        .{ .name = "fast", .provider = f1.provider(), .cost_weight = 1.0 },
        .{ .name = "quality", .provider = f2.provider(), .cost_weight = 10.0, .quality_rank = 1 },
    };
    var r = try Router.init(.{
        .lanes = &lanes,
        .policy = .length_threshold,
        .length_threshold_bytes = 16,
    });

    // Short → fast lane 0.
    try testing.expectEqual(@as(usize, 0), r.route(Request.of("short")));
    // Long → quality lane 1.
    try testing.expectEqual(@as(usize, 1), r.route(Request.of("this is a much longer text that crosses threshold")));
}

test "length_threshold requires two lanes" {
    var f1 = embed_provider.FakeProvider{ .n_dim = 4 };
    const lanes = [_]Lane{
        .{ .name = "only", .provider = f1.provider() },
    };
    try testing.expectError(
        error.PolicyRequiresTwoLanes,
        Router.init(.{ .lanes = &lanes, .policy = .length_threshold }),
    );
}

test "router accessors expose invariants" {
    var f1 = embed_provider.FakeProvider{ .n_dim = 16 };
    var f2 = embed_provider.FakeProvider{ .n_dim = 16 };
    const lanes = [_]Lane{
        .{ .name = "a", .provider = f1.provider() },
        .{ .name = "b", .provider = f2.provider() },
    };
    const r = try Router.init(.{ .lanes = &lanes });
    try testing.expectEqual(@as(u32, 16), r.nDim());
    try testing.expectEqual(@as(usize, 2), r.laneCount());
}
