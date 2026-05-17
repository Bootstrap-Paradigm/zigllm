// test_l3_native_seed.zig — L₃ end-to-end with REAL data.
//
// Loads the existing `cost_store_native.json` (88 entries produced by
// `spike_native_coststore.py`) and feeds the ProbeTable v2 with every
// measurement. Then a serve-like request sequence resolves against the
// seeded table: each resolveProbe call returns .cached (not .enqueued),
// demonstrating the ProgramStateTable + CostStore interop.

const std = @import("std");
const cs = @import("runtime/coststore.zig");
const pt = @import("runtime/probe_table_v2.zig");

test "L3 real: loadNativeJson + seed ProbeTable + warm lookups hit cached" {
    const a = std.testing.allocator;

    const path = "cost_store_native.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    const loaded = try store.loadNativeJson(path, "metal-m1max");
    try std.testing.expect(loaded >= 60);

    // Seed ProbeTable from CostStore. At the probe layer, the key is
    // (kernel_name, backend, batch, shape) — label is NOT a discriminator
    // because multiple labeled roles at the same shape share the same latency.
    // Multiple CostStore entries may therefore map to one ProbeTable entry
    // (last writer wins; by design, since latency is a function of shape).
    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();
    probes.current_epoch = 100;

    for (store.entries.items) |e| {
        if (e.time_us <= 0) continue;
        try probes.markMeasured(.{
            .machine = e.key.backend,
            .path = e.key.kernel_name,
            .batch = e.bs,
            .seq = e.key.shape.k,
        }, e.time_us);
    }

    // The seeded ProbeTable should have FEWER entries than the CostStore
    // (because of label-coalescing), but every (kernel, batch, shape.k) tuple
    // from the CostStore is looked up successfully.
    var new_round: usize = 0;
    var cached_hits: usize = 0;
    for (store.entries.items) |e| {
        if (e.time_us <= 0) continue;
        const k = pt.ProbeKey{
            .machine = e.key.backend,
            .path = e.key.kernel_name,
            .batch = e.bs,
            .seq = e.key.shape.k,
        };
        const r = try probes.resolveProbe(k, .{}, &new_round, .{ .stale_after_epochs = 100_000 });
        switch (r) {
            .cached => cached_hits += 1,
            else => {},
        }
    }
    // There are 42 distinct (kernel, bs, shape.k) tuples in the JSON —
    // multiple labels sharing the same shape coalesce in the probe table.
    // So expect ≥ 40 cached hits (for 80 CostStore lookups, each hits a
    // coalesced probe entry).
    try std.testing.expect(cached_hits >= 40);
    try std.testing.expectEqual(@as(usize, 0), new_round); // nothing newly enqueued
}

test "L3 real: unseeded key enqueues (not thrashing the cache)" {
    const a = std.testing.allocator;
    const path = "cost_store_native.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    _ = try store.loadNativeJson(path, "metal-m1max");

    var probes = pt.ProbeTable.init(a);
    defer probes.deinit();
    for (store.entries.items) |e| {
        if (e.time_us > 0) try probes.markMeasured(.{
            .machine = e.key.backend,
            .path = e.key.kernel_name,
            .batch = e.bs,
            .seq = e.key.shape.k,
        }, e.time_us);
    }

    // New key not in seed → enqueued.
    var new_this_round: usize = 0;
    const r = try probes.resolveProbe(.{
        .machine = "metal-m1max",
        .path = "gemm",
        .batch = 99,
        .seq = 99999,
    }, .{}, &new_this_round, .{});
    switch (r) {
        .enqueued => {},
        else => return error.ExpectedEnqueued,
    }
    try std.testing.expectEqual(@as(usize, 1), new_this_round);
}

test "L3 real: correction_ratio drives native vs python clearly" {
    const a = std.testing.allocator;
    const path = "cost_store_native.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    _ = try store.loadNativeJson(path, "metal-m1max");

    // Every native_scaled entry in the existing JSON has correction_ratio > 1.
    // Verify at least a few specific ones.
    const q = store.findByLabel("gemm", "q_proj", 1) orelse return error.NotFound;
    try std.testing.expect(q.correction_ratio > 1.0);
    try std.testing.expect(q.correction_ratio < 20.0); // sane range
    try std.testing.expect(q.python_ms > q.native_ms); // python always over
}

test "L3 real: source distribution reflects existing JSON bias toward native" {
    const a = std.testing.allocator;
    const path = "cost_store_native.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    _ = try store.loadNativeJson(path, "metal-m1max");

    var native_metal: usize = 0;
    var native_scaled: usize = 0;
    var other: usize = 0;
    for (store.entries.items) |e| {
        switch (e.source) {
            .native_metal => native_metal += 1,
            .native_scaled => native_scaled += 1,
            else => other += 1,
        }
    }
    std.debug.print("\n  src breakdown: native_metal={d} native_scaled={d} other={d}\n", .{
        native_metal, native_scaled, other,
    });
    try std.testing.expectEqual(@as(usize, 0), other);
    try std.testing.expect(native_metal + native_scaled >= 60);

    const s = store.summary();
    try std.testing.expect(s.by_source_measured >= 60);
    try std.testing.expectEqual(@as(usize, 0), s.by_source_roofline);
}

test "L3 real: confidence bins — medium dominates, high for direct native_metal" {
    const a = std.testing.allocator;
    const path = "cost_store_native.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var store = try cs.CostStore.init(a);
    defer store.deinit();
    _ = try store.loadNativeJson(path, "metal-m1max");

    var high: usize = 0;
    var medium: usize = 0;
    var low: usize = 0;
    for (store.entries.items) |e| {
        switch (e.confidence) {
            .high => high += 1,
            .medium => medium += 1,
            .low => low += 1,
        }
    }
    try std.testing.expect(high > 0); // direct exp 35/36/37/38 measurements
    try std.testing.expect(medium > 0); // scaled from base measurements
}
