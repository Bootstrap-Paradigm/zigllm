// host_shell_evidence.zig — Wraps decideRequestPath with EvidenceArchive.
//
// Every decision (launch / probe_scheduled / safe_fallback / reject) emits
// one EvidencePacket to the archive. Language Functor downstream reads
// this to explain "why did the system do X for your request?" — but NEVER
// writes back to the decision path (observation-only; plan §V).

const std = @import("std");
const host = @import("host_shell.zig");
const pst = @import("runtime/program_state_table.zig");
const ea = @import("runtime/evidence_archive.zig");
const spine = @import("host_shell_spine.zig");

pub const EvidenceEpoch = struct {
    epoch: u32 = 0,

    pub fn tick(self: *EvidenceEpoch) u32 {
        const cur = self.epoch;
        self.epoch += 1;
        return cur;
    }
};

/// Wrap decideRequestPath: emit a packet for each decision outcome.
/// Returns the same Decision, side-effect: archive.append of one packet.
pub fn decideAndArchive(
    ps: *pst.ProgramState,
    fp: host.RequestFingerprint,
    ctx: host.DecisionContext,
    new_probes: *u8,
    archive: *ea.EvidenceArchive,
    epoch: u32,
) !host.Decision {
    var result = try spine.decideAndPlan(ps, fp, ctx, new_probes, std.heap.page_allocator);
    defer result.deinit();
    const decision = result.decision;
    const ts = std.time.nanoTimestamp();
    const fp_hash = fp.stableHash();

    const kind: ea.PacketKind = switch (decision) {
        .launch => .launch,
        .probe_scheduled => .probe_scheduled,
        .safe_fallback => .safe_fallback,
        .reject => .rejected,
    };

    var detail_buf: [256]u8 = undefined;
    const detail = switch (decision) {
        .launch => |m| try std.fmt.bufPrint(
            &detail_buf,
            "plan={s} candidates={d} chosen={s} path={s} prefix={s} cost_us={d:.2}",
            .{
                @tagName(result.plan.state()),
                result.plan.candidates.items.len,
                result.plan.selectedCandidate().?.kernel_name,
                m.path,
                @tagName(m.prefix_status),
                m.cost_hint_us orelse 0,
            },
        ),
        .probe_scheduled => try std.fmt.bufPrint(
            &detail_buf,
            "plan={s} candidates={d} new_probes={d}",
            .{ @tagName(result.plan.state()), result.plan.candidates.items.len, new_probes.* },
        ),
        .safe_fallback => |r| try std.fmt.bufPrint(
            &detail_buf,
            "plan={s} candidates={d} reason={s}",
            .{ @tagName(result.plan.state()), result.plan.candidates.items.len, r.reason },
        ),
        .reject => |r| try std.fmt.bufPrint(
            &detail_buf,
            "plan={s} candidates={d} reason={s}",
            .{ @tagName(result.plan.state()), result.plan.candidates.items.len, r.reason },
        ),
    };

    try archive.append(.{
        .kind = kind,
        .timestamp_ns = ts,
        .logical_program_id = fp.logical_program_id,
        .fingerprint_hash = fp_hash,
        .detail = detail,
    }, epoch);

    return decision;
}

// ============================================================
// Tests
// ============================================================

const bucket = @import("runtime/bucket_runtime.zig");

test "shell_evidence: cached launch writes one 'launch' packet" {
    const a = std.testing.allocator;
    const root = "test_ev_launch";
    defer std.fs.cwd().deleteTree(root) catch {};

    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("qwen_v1", &buckets);
    ps.probes.markMeasured(.{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 }, 1.5);

    var archive = try ea.EvidenceArchive.init(a, root);
    defer archive.deinit();

    var new_probes: u8 = 0;
    const d = try decideAndArchive(
        ps,
        .{
            .logical_program_id = "qwen_v1",
            .model_hash = 1,
            .quant_layout = 0,
            .prefix_hash = 0,
            .kv_layout = 0,
            .shape = .{ .batch = 1, .seq = 64 },
        },
        .{ .candidate_paths = &[_][]const u8{"gemm"} },
        &new_probes,
        &archive,
        42,
    );
    switch (d) {
        .launch => {},
        else => return error.ExpectedLaunch,
    }

    const n = try archive.countLinesFor("qwen_v1", 42);
    try std.testing.expectEqual(@as(usize, 1), n);
}

test "shell_evidence: probe_scheduled packet emitted on cold request" {
    const a = std.testing.allocator;
    const root = "test_ev_probe";
    defer std.fs.cwd().deleteTree(root) catch {};

    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("cold_v1", &buckets);

    var archive = try ea.EvidenceArchive.init(a, root);
    defer archive.deinit();

    var new_probes: u8 = 0;
    const d = try decideAndArchive(
        ps,
        .{
            .logical_program_id = "cold_v1",
            .model_hash = 1,
            .quant_layout = 0,
            .prefix_hash = 0,
            .kv_layout = 0,
            .shape = .{ .batch = 1, .seq = 64 },
        },
        .{ .candidate_paths = &[_][]const u8{"gemm"} },
        &new_probes,
        &archive,
        1,
    );
    switch (d) {
        .probe_scheduled => {},
        else => return error.ExpectedProbe,
    }
    try std.testing.expectEqual(@as(usize, 1), try archive.countLinesFor("cold_v1", 1));
}

test "shell_evidence: 100 sequential requests produce 100 packets" {
    const a = std.testing.allocator;
    const root = "test_ev_stress";
    defer std.fs.cwd().deleteTree(root) catch {};

    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("stress_v1", &buckets);
    ps.probes.markMeasured(.{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 }, 1.0);

    var archive = try ea.EvidenceArchive.init(a, root);
    defer archive.deinit();

    var i: usize = 0;
    while (i < 100) : (i += 1) {
        var new_probes: u8 = 0;
        _ = try decideAndArchive(
            ps,
            .{
                .logical_program_id = "stress_v1",
                .model_hash = 1,
                .quant_layout = 0,
                .prefix_hash = 0,
                .kv_layout = 0,
                .shape = .{ .batch = 1, .seq = 64 },
            },
            .{ .candidate_paths = &[_][]const u8{"gemm"} },
            &new_probes,
            &archive,
            99,
        );
    }
    try std.testing.expectEqual(@as(usize, 100), try archive.countLinesFor("stress_v1", 99));
}

test "shell_evidence: epoch separation — same LPI different epochs distinct files" {
    const a = std.testing.allocator;
    const root = "test_ev_epoch";
    defer std.fs.cwd().deleteTree(root) catch {};

    var tbl = pst.ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("multi_epoch", &buckets);
    ps.probes.markMeasured(.{ .machine = "metal-m1max", .path = "gemm", .batch = 1, .seq = 128 }, 1.0);

    var archive = try ea.EvidenceArchive.init(a, root);
    defer archive.deinit();

    var new_probes: u8 = 0;
    _ = try decideAndArchive(ps, .{
        .logical_program_id = "multi_epoch",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, .{ .candidate_paths = &[_][]const u8{"gemm"} }, &new_probes, &archive, 1);
    new_probes = 0;
    _ = try decideAndArchive(ps, .{
        .logical_program_id = "multi_epoch",
        .model_hash = 1,
        .quant_layout = 0,
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 64 },
    }, .{ .candidate_paths = &[_][]const u8{"gemm"} }, &new_probes, &archive, 2);

    try std.testing.expectEqual(@as(usize, 1), try archive.countLinesFor("multi_epoch", 1));
    try std.testing.expectEqual(@as(usize, 1), try archive.countLinesFor("multi_epoch", 2));
}
