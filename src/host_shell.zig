// host_shell.zig — Host Thin Shell: millisecond serve-time request router.
//
// Ported from `experiments/71_host_entry_runtime_slice_spike/main.zig`. At a
// serve-time request we compute a fingerprint, look up the ProgramState
// (keyed by logical_program_id), classify the prefix, select a ShapeBucket,
// consult the ProbeTable, and emit one of:
//
//   LaunchMeta { bucket, path, prefix_status, cost_hint } — proceed to execute
//   ProbeScheduled { ticket }                              — return HTTP 202
//   SafeFallback { reason }                                — conservative path
//   Reject { reason }                                      — bounded reject
//
// Every decision carries an Evidence packet (typed_action + witness) — the
// host never invents state; the Language Functor downstream only translates
// evidence to wording, not policy.

const std = @import("std");
const probe = @import("runtime/probe_state.zig");
const bucket = @import("runtime/bucket_runtime.zig");
const pst = @import("runtime/program_state_table.zig");

pub const EffectKindHint = enum {
    plain,
    structured_json,
    host_callback,
    spec_decode,
};

pub const RequestFingerprint = struct {
    logical_program_id: []const u8,
    model_hash: u64,
    quant_layout: u32,
    prefix_hash: u64,
    kv_layout: u32,
    shape: bucket.Shape,
    effect_hint: EffectKindHint = .plain,

    pub fn stableHash(self: RequestFingerprint) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const P: u64 = 0x100000001b3;
        for (self.logical_program_id) |c| { h ^= c; h *%= P; }
        h ^= self.model_hash; h *%= P;
        h ^= self.quant_layout; h *%= P;
        h ^= self.prefix_hash; h *%= P;
        h ^= self.kv_layout; h *%= P;
        h ^= @as(u64, self.shape.batch); h *%= P;
        h ^= @as(u64, self.shape.seq); h *%= P;
        return h;
    }
};

pub const LaunchMeta = struct {
    bucket_meta: bucket.LateBoundMetadata,
    path: []const u8,
    prefix_status: pst.PrefixStatus,
    cost_hint_us: ?f32,
    fingerprint_hash: u64,
};

pub const Decision = union(enum) {
    launch: LaunchMeta,
    probe_scheduled: struct { fingerprint_hash: u64 },
    safe_fallback: struct { reason: []const u8, fingerprint_hash: u64 },
    reject: struct { reason: []const u8 },
};

pub const DecisionContext = struct {
    policy: probe.CalibrationPolicy = .{},
    backend_tag: []const u8 = "metal-m1max",
    /// Which candidate paths are considered for this request. Host compares
    /// their CostStore entries and picks the fastest available.
    candidate_paths: []const []const u8 = &.{ "flash_attention_fused", "ggml_decode" },
};

pub fn decideRequestPath(
    ps: *pst.ProgramState,
    fp: RequestFingerprint,
    ctx: DecisionContext,
    new_probes_this_round: *u8,
) !Decision {
    // 1. Bucket selection — no feasible bucket = bounded reject.
    const sel = ps.bucket_runtime.select(fp.shape);
    const bmeta = switch (sel) {
        .choose => |m| m,
        .no_feasible_bucket => return .{ .reject = .{ .reason = "no_feasible_bucket" } },
    };

    // 2. Prefix classification.
    const prefix_status = ps.classifyPrefix(fp.prefix_hash);

    // 3. Effect-based path filter. Structured-output or host-callback force
    //    the "exact" path (no speculation, no approximation).
    const force_exact = switch (fp.effect_hint) {
        .structured_json, .host_callback => true,
        .plain, .spec_decode => false,
    };

    // 4. Consult ProbeTable for each candidate path; pick fastest cached.
    //    If all miss, enqueue one probe per round and return fallback.
    var best_path: ?[]const u8 = null;
    var best_us: ?f32 = null;
    var any_enqueued = false;
    var any_pending = false;

    for (ctx.candidate_paths) |path| {
        const key = probe.ProbeKey{
            .machine = ctx.backend_tag,
            .path = path,
            .batch = @intCast(bmeta.bucket.batch),
            .seq = @intCast(bmeta.bucket.seq),
        };
        const res = try ps.probes.resolveProbe(key, ctx.policy, new_probes_this_round);
        switch (res) {
            .cached => |us| {
                if (best_us == null or us < best_us.?) {
                    best_path = path;
                    best_us = us;
                }
            },
            .stale_requeued => |prev| {
                // Stale: still usable for this request, but a re-probe is scheduled.
                if (best_us == null or prev < best_us.?) {
                    best_path = path;
                    best_us = prev;
                }
            },
            .enqueued => any_enqueued = true,
            .pending_coalesced => any_pending = true,
            .fallback_safe => {},
        }
    }

    // 5. force_exact overrides: only pick a cached path; otherwise fallback.
    if (force_exact and best_path == null) {
        return .{ .safe_fallback = .{
            .reason = "force_exact_no_cached_path",
            .fingerprint_hash = fp.stableHash(),
        } };
    }

    // 6. If we have a best cached path, launch.
    if (best_path) |path| {
        return .{ .launch = .{
            .bucket_meta = bmeta,
            .path = path,
            .prefix_status = prefix_status,
            .cost_hint_us = best_us,
            .fingerprint_hash = fp.stableHash(),
        } };
    }

    // 7. Nothing cached yet; if we enqueued a new probe, tell caller so they
    //    can surface HTTP 202.
    if (any_enqueued) {
        return .{ .probe_scheduled = .{ .fingerprint_hash = fp.stableHash() } };
    }
    if (any_pending) {
        return .{ .safe_fallback = .{
            .reason = "probe_pending_coalesced",
            .fingerprint_hash = fp.stableHash(),
        } };
    }

    // 8. Budget exhausted for all candidates.
    return .{ .safe_fallback = .{
        .reason = "all_probes_budget_exhausted",
        .fingerprint_hash = fp.stableHash(),
    } };
}

// ============================================================
// Tests — cover the decision tree branches.
// ============================================================

test "host_shell: first request → probe_scheduled" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("qwen2_h896", &buckets);

    var new: u8 = 0;
    const d = try decideRequestPath(
        ps,
        .{
            .logical_program_id = "qwen2_h896",
            .model_hash = 1,
            .quant_layout = 0,
            .prefix_hash = 0,
            .kv_layout = 0,
            .shape = .{ .batch = 1, .seq = 64 },
        },
        .{ .candidate_paths = &[_][]const u8{"gemm"} },
        &new,
    );
    switch (d) {
        .probe_scheduled => {},
        else => return error.ExpectedProbeScheduled,
    }
}

test "host_shell: second request with measured probe → launch with cost hint" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("qwen2_h896", &buckets);

    const ctx = DecisionContext{ .candidate_paths = &[_][]const u8{"gemm"} };
    var new: u8 = 0;
    _ = try decideRequestPath(ps, .{
        .logical_program_id = "qwen2_h896",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, ctx, &new);

    // Simulate probe completion.
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "gemm",
        .batch = 1,
        .seq = 128,
    }, 2.5);

    new = 0;
    const d = try decideRequestPath(ps, .{
        .logical_program_id = "qwen2_h896",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, ctx, &new);
    switch (d) {
        .launch => |m| {
            try std.testing.expectEqualStrings("gemm", m.path);
            try std.testing.expectApproxEqAbs(@as(f32, 2.5), m.cost_hint_us.?, 0.001);
        },
        else => return error.ExpectedLaunch,
    }
}

test "host_shell: no feasible bucket → reject" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 64 }};
    const ps = try tbl.getOrCreate("tiny", &buckets);

    var new: u8 = 0;
    const d = try decideRequestPath(ps, .{
        .logical_program_id = "tiny",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 4, .seq = 2048 }, // too big
    }, .{}, &new);
    switch (d) {
        .reject => |r| try std.testing.expectEqualStrings("no_feasible_bucket", r.reason),
        else => return error.ExpectedReject,
    }
}

test "host_shell: prefix hit reflects in launch meta" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("q", &buckets);

    // Pre-measure + pre-record prefix
    ps.probes.markMeasured(.{
        .machine = "metal-m1max",
        .path = "gemm",
        .batch = 1,
        .seq = 128,
    }, 1.0);
    try ps.recordPrefix(0xbeef, 32);

    var new: u8 = 0;
    const d = try decideRequestPath(ps, .{
        .logical_program_id = "q",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0xbeef,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, .{ .candidate_paths = &[_][]const u8{"gemm"} }, &new);
    switch (d) {
        .launch => |m| try std.testing.expectEqual(pst.PrefixStatus.hit, m.prefix_status),
        else => return error.ExpectedLaunch,
    }
}

test "host_shell: structured_json effect forces exact path; no cached → safe_fallback" {
    const a = std.testing.allocator;
    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("q", &buckets);

    // No probes measured yet. Structured_json → cannot approximate.
    var new: u8 = 0;
    const d = try decideRequestPath(ps, .{
        .logical_program_id = "q",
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

test "host_shell: stable fingerprint hash is deterministic" {
    const fp1 = RequestFingerprint{
        .logical_program_id = "qwen",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0xcafe,
        .kv_layout = 0,
        .shape = .{ .batch = 2, .seq = 256 },
    };
    const fp2 = RequestFingerprint{
        .logical_program_id = "qwen",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0xcafe,
        .kv_layout = 0,
        .shape = .{ .batch = 2, .seq = 256 },
    };
    try std.testing.expectEqual(fp1.stableHash(), fp2.stableHash());

    const fp3 = RequestFingerprint{
        .logical_program_id = "qwen",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0xcafe,
        .kv_layout = 0,
        .shape = .{ .batch = 3, .seq = 256 }, // different shape
    };
    try std.testing.expect(fp1.stableHash() != fp3.stableHash());
}
