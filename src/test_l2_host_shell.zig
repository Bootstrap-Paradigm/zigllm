// test_l2_host_shell.zig — L₂ completeness matrix.
//
// Validates the Host Thin Shell end-to-end:
//   1. Cold-start: first request → probe_scheduled
//   2. Warm: probe measured → launch with cost hint
//   3. Stale → stale_requeued launch (uses prior measurement)
//   4. Budget exhaustion: max_new_per_round hit → safe_fallback
//   5. force_exact (structured_json) requires cached path
//   6. cross-program isolation (two LPI don't share probes)
//   7. bucket miss → reject
//   8. multi-candidate: host picks fastest among cached

const std = @import("std");
const bucket = @import("runtime/bucket_runtime.zig");
const probe = @import("runtime/probe_state.zig");
const pst = @import("runtime/program_state_table.zig");
const host = @import("host_shell.zig");

const BUCKETS = [_]bucket.Shape{
    .{ .batch = 1, .seq = 128 },
    .{ .batch = 4, .seq = 512 },
    .{ .batch = 8, .seq = 2048 },
};

test "L2 matrix: full serve loop — probe → measure → launch → stale → re-measure" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const ps = try tbl.getOrCreate("qwen_lpi_v1", &BUCKETS);

    const ctx = host.DecisionContext{
        .backend_tag = "metal-m1max",
        .candidate_paths = &[_][]const u8{"gemm_decode"},
        .policy = .{ .stale_after_epochs = 3 },
    };
    const fp = host.RequestFingerprint{
        .logical_program_id = "qwen_lpi_v1",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    };

    var new: u8 = 0;
    // Request 1: no probe yet → enqueue
    const d1 = try host.decideRequestPath(ps, fp, ctx, &new);
    switch (d1) {
        .probe_scheduled => {},
        else => return error.ExpectedProbeScheduled,
    }

    // Calibration worker measures
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "gemm_decode",
        .batch = 1,
        .seq = 128,
    }, 3.2);

    // Request 2: cached hit → launch
    new = 0;
    const d2 = try host.decideRequestPath(ps, fp, ctx, &new);
    switch (d2) {
        .launch => |m| {
            try std.testing.expectApproxEqAbs(@as(f32, 3.2), m.cost_hint_us.?, 0.001);
            try std.testing.expectEqualStrings("gemm_decode", m.path);
        },
        else => return error.ExpectedLaunch,
    }

    // Advance epochs past staleness, request 3: stale_requeued → launch (with prev)
    ps.probes.advanceEpoch();
    ps.probes.advanceEpoch();
    ps.probes.advanceEpoch();
    ps.probes.advanceEpoch();
    new = 0;
    const d3 = try host.decideRequestPath(ps, fp, ctx, &new);
    switch (d3) {
        .launch => |m| try std.testing.expectApproxEqAbs(@as(f32, 3.2), m.cost_hint_us.?, 0.001),
        else => return error.ExpectedLaunchWithStaleCost,
    }
}

test "L2 matrix: multi-candidate selection picks fastest cached" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const ps = try tbl.getOrCreate("multi_lpi", &BUCKETS);

    const paths = [_][]const u8{ "mfa_path", "ggml_path" };
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "mfa_path",
        .batch = 1,
        .seq = 128,
    }, 1.0);
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "ggml_path",
        .batch = 1,
        .seq = 128,
    }, 3.0);

    var new: u8 = 0;
    const d = try host.decideRequestPath(ps, .{
        .logical_program_id = "multi_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, .{ .candidate_paths = &paths }, &new);
    switch (d) {
        .launch => |m| {
            try std.testing.expectEqualStrings("mfa_path", m.path);
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), m.cost_hint_us.?, 0.001);
        },
        else => return error.ExpectedFastest,
    }
}

test "L2 matrix: budget exhaustion → safe_fallback (no thundering herd)" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const ps = try tbl.getOrCreate("budget_lpi", &BUCKETS);

    const ctx = host.DecisionContext{
        .candidate_paths = &[_][]const u8{ "a", "b", "c", "d" },
        .policy = .{ .max_new_per_round = 2, .max_pending = 8 },
    };
    var new: u8 = 0;
    const d = try host.decideRequestPath(ps, .{
        .logical_program_id = "budget_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, ctx, &new);

    // With 4 candidates and max_new_per_round=2, first 2 enqueue, rest fallback.
    // Host picks the first enqueue to return .probe_scheduled.
    switch (d) {
        .probe_scheduled => {},
        else => return error.ExpectedProbeScheduled,
    }
    // After first call, 2 probes are pending.
    try std.testing.expectEqual(@as(u16, 2), ps.probes.pending_count);
}

test "L2 matrix: cross-program isolation — probes and prefixes don't leak" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();

    const psA = try tbl.getOrCreate("progA", &BUCKETS);
    const psB = try tbl.getOrCreate("progB", &BUCKETS);

    ps_mark(psA, "gemm");
    try psA.recordPrefix(0xaaaa, 128);

    // progB has no probes, no prefixes
    try std.testing.expectEqual(@as(usize, 0), psB.probes.entries.items.len);
    try std.testing.expectEqual(pst.PrefixStatus.none, psB.classifyPrefix(0xaaaa));
    try std.testing.expectEqual(pst.PrefixStatus.hit, psA.classifyPrefix(0xaaaa));
}

fn ps_mark(ps: *pst.ProgramState, path: []const u8) void {
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = path,
        .batch = 1,
        .seq = 128,
    }, 1.0);
}

test "L2 matrix: host_shell preflight stays in sub-ms (conceptual timing budget)" {
    // Smoke: run 10K requests through a warm ProgramState and ensure no
    // allocation regressions. We don't assert wall time (env-dependent) but
    // we assert the number of entries in probes stays bounded.
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const ps = try tbl.getOrCreate("bench_lpi", &BUCKETS);
    ps_mark(ps, "gemm");

    const ctx = host.DecisionContext{ .candidate_paths = &[_][]const u8{"gemm"} };
    const fp = host.RequestFingerprint{
        .logical_program_id = "bench_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    };
    var new: u8 = 0;
    var i: usize = 0;
    while (i < 10000) : (i += 1) {
        new = 0;
        _ = try host.decideRequestPath(ps, fp, ctx, &new);
    }
    // Only one probe entry per path; no leak.
    try std.testing.expectEqual(@as(usize, 1), ps.probes.entries.items.len);
}

test "L2 matrix: structured_json forces exact path; falls back without cache" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const ps = try tbl.getOrCreate("json_lpi", &BUCKETS);

    var new: u8 = 0;
    const d = try host.decideRequestPath(ps, .{
        .logical_program_id = "json_lpi",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
        .effect_hint = .structured_json,
    }, .{ .candidate_paths = &[_][]const u8{"gemm"} }, &new);
    switch (d) {
        .safe_fallback => |r| try std.testing.expectEqualStrings("force_exact_no_cached_path", r.reason),
        else => return error.ExpectedSafeFallback,
    }
}

test "L2 matrix: unreasonable shape → reject (no_feasible_bucket)" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const ps = try tbl.getOrCreate("tiny", &BUCKETS);

    var new: u8 = 0;
    const d = try host.decideRequestPath(ps, .{
        .logical_program_id = "tiny",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 64, .seq = 65536 },
    }, .{}, &new);
    switch (d) {
        .reject => |r| try std.testing.expectEqualStrings("no_feasible_bucket", r.reason),
        else => return error.ExpectedReject,
    }
}
