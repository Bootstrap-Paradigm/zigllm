// probe_table_v2.zig — ProbeTable aligned with `experiments/61_probe_calibration_loop_spike`.
//
// Simpler than the original probe_state.zig (5 states). Design rationale from
// exp 61: the *caller* only cares about what action to take right now
// (enqueued? coalesced? fallback?). Internal state only needs to distinguish
// "pending" vs "measured". Stale-ness is computed from epoch, not stored.
//
// Ticket-based result lets the caller echo back what was enqueued for logging
// / HTTP 202 headers without re-deriving the key.

const std = @import("std");

pub const ProbeKey = struct {
    machine: []const u8,
    path: []const u8, // kernel + variant, e.g., "flash_attention_fused"
    batch: u32,
    seq: u32,

    pub fn eql(a: ProbeKey, b: ProbeKey) bool {
        return a.batch == b.batch and a.seq == b.seq and
            std.mem.eql(u8, a.machine, b.machine) and
            std.mem.eql(u8, a.path, b.path);
    }
};

pub const Status = enum { pending, measured };

pub const ProbeEntry = struct {
    key: ProbeKey,
    status: Status,
    latency_us: ?f32 = null,
    epoch: u32,
};

pub const ProbeBudget = struct {
    max_pending: usize = 8,
    max_new_per_round: usize = 2,
};

pub const CalibrationPolicy = struct {
    stale_after_epochs: u32 = 1000,
    /// Caller-provided safe-fallback path tag for logging / evidence.
    safe_fallback: []const u8 = "generic_exact",
};

pub const ProbeTicket = struct {
    key: ProbeKey,
    epoch: u32,
};

pub const ResolveResult = union(enum) {
    cached: f32,
    enqueued: ProbeTicket,
    coalesced_pending: ProbeTicket,
    fallback_safe: []const u8,
};

pub const ProbeTable = struct {
    allocator: std.mem.Allocator,
    entries: std.ArrayList(ProbeEntry) = .{},
    current_epoch: u32 = 0,

    pub fn init(allocator: std.mem.Allocator) ProbeTable {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ProbeTable) void {
        self.entries.deinit(self.allocator);
    }

    pub fn advanceEpoch(self: *ProbeTable) void {
        self.current_epoch += 1;
    }

    pub fn pendingCount(self: *const ProbeTable) usize {
        var n: usize = 0;
        for (self.entries.items) |e| {
            if (e.status == .pending) n += 1;
        }
        return n;
    }

    pub fn markMeasured(self: *ProbeTable, key: ProbeKey, latency_us: f32) !void {
        for (self.entries.items) |*e| {
            if (e.key.eql(key)) {
                e.status = .measured;
                e.latency_us = latency_us;
                e.epoch = self.current_epoch;
                return;
            }
        }
        // Upsert: caller may pre-seed without resolveProbe first.
        try self.entries.append(self.allocator, .{
            .key = key,
            .status = .measured,
            .latency_us = latency_us,
            .epoch = self.current_epoch,
        });
    }

    pub fn resolveProbe(
        self: *ProbeTable,
        key: ProbeKey,
        budget: ProbeBudget,
        new_enqueues_this_round: *usize,
        policy: CalibrationPolicy,
    ) !ResolveResult {
        for (self.entries.items) |*e| {
            if (!e.key.eql(key)) continue;

            switch (e.status) {
                .pending => return .{ .coalesced_pending = .{ .key = key, .epoch = e.epoch } },
                .measured => {
                    const age = self.current_epoch - e.epoch;
                    if (age <= policy.stale_after_epochs) {
                        return .{ .cached = e.latency_us.? };
                    }
                    // Stale: requeue if budget allows.
                    if (self.pendingCount() >= budget.max_pending or
                        new_enqueues_this_round.* >= budget.max_new_per_round)
                    {
                        return .{ .fallback_safe = policy.safe_fallback };
                    }
                    e.status = .pending;
                    e.latency_us = null;
                    e.epoch = self.current_epoch;
                    new_enqueues_this_round.* += 1;
                    return .{ .enqueued = .{ .key = key, .epoch = self.current_epoch } };
                },
            }
        }

        // New key
        if (self.pendingCount() >= budget.max_pending or
            new_enqueues_this_round.* >= budget.max_new_per_round)
        {
            return .{ .fallback_safe = policy.safe_fallback };
        }

        try self.entries.append(self.allocator, .{
            .key = key,
            .status = .pending,
            .latency_us = null,
            .epoch = self.current_epoch,
        });
        new_enqueues_this_round.* += 1;
        return .{ .enqueued = .{ .key = key, .epoch = self.current_epoch } };
    }
};

test "probe_v2: fresh measured result is reused directly" {
    var pt = ProbeTable.init(std.testing.allocator);
    defer pt.deinit();
    pt.current_epoch = 10;
    try pt.markMeasured(.{ .machine = "m1-max", .path = "flash", .batch = 8, .seq = 128 }, 91);
    pt.advanceEpoch();

    var new_enqueues: usize = 0;
    const r = try pt.resolveProbe(
        .{ .machine = "m1-max", .path = "flash", .batch = 8, .seq = 128 },
        .{ .max_pending = 2, .max_new_per_round = 1 },
        &new_enqueues,
        .{ .stale_after_epochs = 4 },
    );
    switch (r) {
        .cached => |us| try std.testing.expectApproxEqAbs(@as(f32, 91), us, 0.001),
        else => return error.ExpectedCached,
    }
    try std.testing.expectEqual(@as(usize, 0), new_enqueues);
}

test "probe_v2: missing key under budget is enqueued exactly once" {
    var pt = ProbeTable.init(std.testing.allocator);
    defer pt.deinit();
    var new_enqueues: usize = 0;
    const key = ProbeKey{ .machine = "m1-max", .path = "flash", .batch = 16, .seq = 256 };
    const r = try pt.resolveProbe(key, .{ .max_pending = 2, .max_new_per_round = 1 }, &new_enqueues, .{});
    switch (r) {
        .enqueued => |t| try std.testing.expect(t.key.eql(key)),
        else => return error.ExpectedEnqueued,
    }
    try std.testing.expectEqual(@as(usize, 1), pt.entries.items.len);
    try std.testing.expectEqual(Status.pending, pt.entries.items[0].status);
}

test "probe_v2: duplicate unresolved requests coalesce to one pending" {
    var pt = ProbeTable.init(std.testing.allocator);
    defer pt.deinit();
    var new_enqueues: usize = 0;
    const key = ProbeKey{ .machine = "m1-max", .path = "flash", .batch = 16, .seq = 256 };
    _ = try pt.resolveProbe(key, .{ .max_pending = 2, .max_new_per_round = 10 }, &new_enqueues, .{});
    new_enqueues = 0; // new round
    const r = try pt.resolveProbe(key, .{ .max_pending = 2, .max_new_per_round = 10 }, &new_enqueues, .{});
    switch (r) {
        .coalesced_pending => |t| try std.testing.expect(t.key.eql(key)),
        else => return error.ExpectedCoalesced,
    }
    try std.testing.expectEqual(@as(usize, 0), new_enqueues);
    try std.testing.expectEqual(@as(usize, 1), pt.entries.items.len);
}

test "probe_v2: stale measurement is requeued under budget" {
    var pt = ProbeTable.init(std.testing.allocator);
    defer pt.deinit();
    pt.current_epoch = 1;
    try pt.markMeasured(.{ .machine = "m1-max", .path = "native_ragged", .batch = 4, .seq = 64 }, 77);

    // Advance time beyond staleness threshold.
    pt.current_epoch = 10;
    var new_enqueues: usize = 0;
    const r = try pt.resolveProbe(
        .{ .machine = "m1-max", .path = "native_ragged", .batch = 4, .seq = 64 },
        .{ .max_pending = 2, .max_new_per_round = 1 },
        &new_enqueues,
        .{ .stale_after_epochs = 4 },
    );
    switch (r) {
        .enqueued => |t| try std.testing.expectEqualStrings("native_ragged", t.key.path),
        else => return error.ExpectedEnqueued,
    }
    try std.testing.expectEqual(Status.pending, pt.entries.items[0].status);
    try std.testing.expectEqual(@as(usize, 1), new_enqueues);
}

test "probe_v2: budget exhaustion falls back to safe default" {
    var pt = ProbeTable.init(std.testing.allocator);
    defer pt.deinit();
    // Pre-populate 2 pendings.
    var dummy1: usize = 0;
    _ = try pt.resolveProbe(
        .{ .machine = "m", .path = "p1", .batch = 1, .seq = 1 },
        .{ .max_pending = 2, .max_new_per_round = 10 },
        &dummy1,
        .{},
    );
    var dummy2: usize = 0;
    _ = try pt.resolveProbe(
        .{ .machine = "m", .path = "p2", .batch = 1, .seq = 1 },
        .{ .max_pending = 2, .max_new_per_round = 10 },
        &dummy2,
        .{},
    );

    // Third distinct key with max_pending=2 must fall back.
    var new_enqueues: usize = 0;
    const r = try pt.resolveProbe(
        .{ .machine = "m", .path = "p3", .batch = 1, .seq = 1 },
        .{ .max_pending = 2, .max_new_per_round = 1 },
        &new_enqueues,
        .{ .safe_fallback = "generic_exact" },
    );
    switch (r) {
        .fallback_safe => |s| try std.testing.expectEqualStrings("generic_exact", s),
        else => return error.ExpectedFallback,
    }
    try std.testing.expectEqual(@as(usize, 0), new_enqueues);
}

test "probe_v2: markMeasured upserts (pre-seed from Manifest.cost_measurements)" {
    var pt = ProbeTable.init(std.testing.allocator);
    defer pt.deinit();
    pt.current_epoch = 5;
    try pt.markMeasured(.{ .machine = "m1-max", .path = "flash", .batch = 1, .seq = 128 }, 42.0);
    try std.testing.expectEqual(@as(usize, 1), pt.entries.items.len);
    try std.testing.expectEqual(Status.measured, pt.entries.items[0].status);

    var new: usize = 0;
    const r = try pt.resolveProbe(
        .{ .machine = "m1-max", .path = "flash", .batch = 1, .seq = 128 },
        .{},
        &new,
        .{ .stale_after_epochs = 100 },
    );
    switch (r) {
        .cached => |us| try std.testing.expectApproxEqAbs(@as(f32, 42.0), us, 0.001),
        else => return error.ExpectedCached,
    }
}
