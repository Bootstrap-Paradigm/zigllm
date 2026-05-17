// probe_state.zig — Bounded empirical probe-state machine.
//
// Combines exp 61 (resolveProbe with CalibrationPolicy) and exp 71
// (ProbeState transitions in Host Thin Shell). Runtime-owned state keyed
// by (kernel, backend, shape) that tracks whether a latency measurement
// has been made, is in flight, expired, or budget-exhausted.

const std = @import("std");

pub const ProbeKey = struct {
    machine: []const u8, // "metal-m1max", "cuda-h100", ...
    path: []const u8, // "gemm_native", "flash_attention_fused", ...
    batch: u32,
    seq: u32,

    pub fn hash(self: ProbeKey) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;
        for (self.machine) |c| {
            h ^= c;
            h *%= FNV_PRIME;
        }
        for (self.path) |c| {
            h ^= c;
            h *%= FNV_PRIME;
        }
        h ^= self.batch;
        h *%= FNV_PRIME;
        h ^= self.seq;
        h *%= FNV_PRIME;
        return h;
    }

    pub fn eql(a: ProbeKey, b: ProbeKey) bool {
        return a.batch == b.batch and a.seq == b.seq and
            std.mem.eql(u8, a.machine, b.machine) and std.mem.eql(u8, a.path, b.path);
    }
};

pub const ProbeState = enum {
    not_consulted,
    fresh_measured,
    missing_enqueued,
    pending_coalesced,
    stale_requeued,
    budget_fallback,
};

pub const ProbeEntry = struct {
    key: ProbeKey,
    state: ProbeState,
    last_measured_us: ?f32 = null,
    last_epoch: u32 = 0,
    enqueued_epoch: u32 = 0,
    pending_callers: u16 = 0,
};

pub const CalibrationPolicy = struct {
    /// An entry is stale if (current_epoch - last_epoch) >= stale_after_epochs.
    stale_after_epochs: u32 = 1000,
    /// Max in-flight probes across all entries — over budget → safe_fallback.
    max_pending: u16 = 8,
    /// Max new probes enqueued per request-round — prevents thundering herd.
    max_new_per_round: u8 = 2,
};

pub const ResolveResult = union(enum) {
    /// Cached, fresh measurement is available. Caller can proceed with it.
    cached: f32,
    /// Newly enqueued probe; caller should fall back to safe path for this req.
    enqueued,
    /// Entry already has a pending probe; caller coalesces and returns fallback.
    pending_coalesced,
    /// Entry was stale, re-enqueued. Caller falls back for this request.
    stale_requeued: f32, // last known value (for fallback estimate)
    /// Budget exhausted; caller picks the safest predefined path.
    fallback_safe,
};

pub const ProbeTable = struct {
    allocator: std.mem.Allocator,
    entries: std.ArrayList(ProbeEntry),
    current_epoch: u32 = 0,
    pending_count: u16 = 0,

    pub fn init(allocator: std.mem.Allocator) ProbeTable {
        return .{
            .allocator = allocator,
            .entries = .{},
        };
    }

    pub fn deinit(self: *ProbeTable) void {
        self.entries.deinit(self.allocator);
    }

    pub fn advanceEpoch(self: *ProbeTable) void {
        self.current_epoch += 1;
    }

    pub fn find(self: *ProbeTable, key: ProbeKey) ?*ProbeEntry {
        for (self.entries.items) |*e| if (key.eql(e.key)) return e;
        return null;
    }

    pub fn peek(self: *const ProbeTable, key: ProbeKey) ?ProbeEntry {
        for (self.entries.items) |e| if (key.eql(e.key)) return e;
        return null;
    }

    pub fn resolveProbe(
        self: *ProbeTable,
        key: ProbeKey,
        policy: CalibrationPolicy,
        new_this_round: *u8,
    ) !ResolveResult {
        if (self.find(key)) |e| {
            return switch (e.state) {
                .fresh_measured => blk: {
                    if (self.current_epoch - e.last_epoch >= policy.stale_after_epochs) {
                        e.state = .stale_requeued;
                        e.enqueued_epoch = self.current_epoch;
                        self.pending_count += 1;
                        break :blk .{ .stale_requeued = e.last_measured_us orelse 0 };
                    }
                    break :blk .{ .cached = e.last_measured_us orelse 0 };
                },
                .missing_enqueued, .pending_coalesced, .stale_requeued => blk: {
                    e.pending_callers += 1;
                    e.state = .pending_coalesced;
                    break :blk .pending_coalesced;
                },
                .budget_fallback => .fallback_safe,
                .not_consulted => .fallback_safe,
            };
        }

        // New key
        if (self.pending_count >= policy.max_pending) return .fallback_safe;
        if (new_this_round.* >= policy.max_new_per_round) return .fallback_safe;

        try self.entries.append(self.allocator, .{
            .key = key,
            .state = .missing_enqueued,
            .enqueued_epoch = self.current_epoch,
        });
        self.pending_count += 1;
        new_this_round.* += 1;
        return .enqueued;
    }

    /// Called by the calibration worker when a probe completes. Upserts:
    /// creates a fresh_measured entry if absent so callers can pre-seed the
    /// table (e.g., from `zigllm --calibrate`-filled Manifest.cost_measurements).
    pub fn markMeasured(self: *ProbeTable, key: ProbeKey, latency_us: f32) void {
        if (self.find(key)) |e| {
            e.last_measured_us = latency_us;
            e.last_epoch = self.current_epoch;
            e.state = .fresh_measured;
            if (self.pending_count > 0) self.pending_count -= 1;
            return;
        }
        self.entries.append(self.allocator, .{
            .key = key,
            .state = .fresh_measured,
            .last_measured_us = latency_us,
            .last_epoch = self.current_epoch,
        }) catch {
            // On OOM we silently drop the measurement; next resolveProbe will
            // re-enqueue. Acceptable for a calibration-time upsert.
            return;
        };
    }
};

test "probe_state: not_consulted → missing_enqueued" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();

    const k = ProbeKey{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 };
    var new: u8 = 0;
    const res = try pt.resolveProbe(k, .{}, &new);
    try std.testing.expectEqual(ResolveResult.enqueued, res);
    try std.testing.expectEqual(@as(u16, 1), pt.pending_count);
    try std.testing.expectEqual(@as(u8, 1), new);
}

test "probe_state: second request coalesces" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();
    const k = ProbeKey{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 };
    var new: u8 = 0;
    _ = try pt.resolveProbe(k, .{}, &new);
    new = 0; // new round
    const r2 = try pt.resolveProbe(k, .{}, &new);
    try std.testing.expectEqual(ResolveResult.pending_coalesced, r2);
}

test "probe_state: markMeasured transitions to fresh_measured" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();
    const k = ProbeKey{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 };
    var new: u8 = 0;
    _ = try pt.resolveProbe(k, .{}, &new);
    pt.markMeasured(k, 2.5);
    new = 0;
    const r = try pt.resolveProbe(k, .{}, &new);
    switch (r) {
        .cached => |us| try std.testing.expectApproxEqAbs(@as(f32, 2.5), us, 0.001),
        else => return error.ExpectedCached,
    }
    try std.testing.expectEqual(@as(u16, 0), pt.pending_count);
}

test "probe_state: stale entry re-enqueued after epoch advances" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();
    const k = ProbeKey{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 };
    var new: u8 = 0;
    _ = try pt.resolveProbe(k, .{}, &new);
    pt.markMeasured(k, 3.0);
    const policy = CalibrationPolicy{ .stale_after_epochs = 2 };
    // Advance beyond staleness.
    pt.advanceEpoch();
    pt.advanceEpoch();
    pt.advanceEpoch();
    new = 0;
    const r = try pt.resolveProbe(k, policy, &new);
    switch (r) {
        .stale_requeued => |prev| try std.testing.expectApproxEqAbs(@as(f32, 3.0), prev, 0.001),
        else => return error.ExpectedStaleRequeued,
    }
}

test "probe_state: budget caps new probes per round" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();
    const policy = CalibrationPolicy{ .max_new_per_round = 1 };
    var new: u8 = 0;
    const k1 = ProbeKey{ .machine = "metal", .path = "p1", .batch = 1, .seq = 128 };
    const k2 = ProbeKey{ .machine = "metal", .path = "p2", .batch = 1, .seq = 128 };
    _ = try pt.resolveProbe(k1, policy, &new);
    const r = try pt.resolveProbe(k2, policy, &new);
    try std.testing.expectEqual(ResolveResult.fallback_safe, r);
}

test "probe_state: max_pending cap prevents thundering herd" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();
    const policy = CalibrationPolicy{ .max_pending = 2, .max_new_per_round = 100 };
    var new: u8 = 0;
    _ = try pt.resolveProbe(.{ .machine = "m", .path = "a", .batch = 1, .seq = 1 }, policy, &new);
    _ = try pt.resolveProbe(.{ .machine = "m", .path = "b", .batch = 1, .seq = 1 }, policy, &new);
    // Third new probe must fall back.
    const r = try pt.resolveProbe(.{ .machine = "m", .path = "c", .batch = 1, .seq = 1 }, policy, &new);
    try std.testing.expectEqual(ResolveResult.fallback_safe, r);
}

test "probe_state: peek reads a measured entry without mutating it" {
    const a = std.testing.allocator;
    var pt = ProbeTable.init(a);
    defer pt.deinit();
    const key = ProbeKey{ .machine = "metal", .path = "gemm", .batch = 1, .seq = 128 };
    pt.markMeasured(key, 2.75);
    const entry = pt.peek(key) orelse return error.ExpectedEntry;
    try std.testing.expectEqual(ProbeState.fresh_measured, entry.state);
    try std.testing.expectApproxEqAbs(@as(f32, 2.75), entry.last_measured_us.?, 0.001);
}
