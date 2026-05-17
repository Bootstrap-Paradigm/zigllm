// obligation_board.zig — CLI that seeds and prints the M0 ObligationSet.
//
// Observation-plane tool (plan v4.2 Part I Plane 4). Does NOT mint
// support, does NOT mint policy. Purely reads and pretty-prints.
//
// Usage:
//   zig build obligation-board           # grouped summary
//   zig build obligation-board -- --json # raw JSONL of all 60 obligations
//
// This tool is bootstrap debt; it retires when `zigllm doctor` is built
// in M4 (see `obligation_seeder_retired` obligation).

const std = @import("std");
const bundle = @import("obligation_bundle");
const obligation = bundle.obligation;
const seeder = bundle.obligation_seeder;

const Set = obligation.ObligationSet;
const Kind = obligation.ObligationKind;
const Prio = obligation.Priority;
const Plane = obligation.OwnerPlane;
const Milestone = obligation.MilestoneId;
const Phase = obligation.AdPhase;

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    var emit_jsonl = false;
    var filter_plane: ?Plane = null;
    var filter_milestone: ?Milestone = null;
    var filter_priority: ?Prio = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--json") or std.mem.eql(u8, a, "-j")) {
            emit_jsonl = true;
        } else if (std.mem.eql(u8, a, "--plane") and i + 1 < args.len) {
            i += 1;
            filter_plane = parsePlane(args[i]) orelse {
                std.debug.print("unknown plane: {s}\n", .{args[i]});
                std.process.exit(2);
            };
        } else if (std.mem.eql(u8, a, "--milestone") and i + 1 < args.len) {
            i += 1;
            filter_milestone = parseMilestone(args[i]) orelse {
                std.debug.print("unknown milestone: {s}\n", .{args[i]});
                std.process.exit(2);
            };
        } else if (std.mem.eql(u8, a, "--priority") and i + 1 < args.len) {
            i += 1;
            filter_priority = parsePriority(args[i]) orelse {
                std.debug.print("unknown priority: {s}\n", .{args[i]});
                std.process.exit(2);
            };
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try printHelp();
            return;
        }
    }

    var set = Set.init(allocator);
    defer set.deinit();
    try seeder.seedAll(&set);
    // Apply post-M0 discharges so the board reflects current live state.
    try seeder.applyKnownDischarges(&set);

    var stdout_buf: [4096]u8 = undefined;
    const stdout_file = std.fs.File.stdout();
    const writer = stdout_file.deprecatedWriter();

    if (emit_jsonl) {
        try emitJsonl(&set, writer, filter_plane, filter_milestone, filter_priority);
    } else {
        try emitSummary(&set, writer, &stdout_buf, filter_plane, filter_milestone, filter_priority);
    }
}

fn parsePlane(s: []const u8) ?Plane {
    if (std.mem.eql(u8, s, "semantic")) return .semantic;
    if (std.mem.eql(u8, s, "resource")) return .resource;
    if (std.mem.eql(u8, s, "execution")) return .execution;
    if (std.mem.eql(u8, s, "observation")) return .observation;
    if (std.mem.eql(u8, s, "policy")) return .policy;
    return null;
}

fn parseMilestone(s: []const u8) ?Milestone {
    if (std.mem.eql(u8, s, "m0")) return .m0_constitution_freeze;
    if (std.mem.eql(u8, s, "m1")) return .m1_contract_unification;
    if (std.mem.eql(u8, s, "m2")) return .m2_runtime_unification;
    if (std.mem.eql(u8, s, "m3")) return .m3_consumer_closure;
    if (std.mem.eql(u8, s, "m4")) return .m4_claim_discipline;
    if (std.mem.eql(u8, s, "m5")) return .m5_frontier_reattachment;
    if (std.mem.eql(u8, s, "indefinite")) return .indefinite;
    return null;
}

fn parsePriority(s: []const u8) ?Prio {
    if (std.mem.eql(u8, s, "p0")) return .p0;
    if (std.mem.eql(u8, s, "p1")) return .p1;
    if (std.mem.eql(u8, s, "p2")) return .p2;
    return null;
}

fn matches(
    o: obligation.Obligation,
    fp: ?Plane,
    fm: ?Milestone,
    fpri: ?Prio,
) bool {
    if (fp) |p| if (o.owner_plane != p) return false;
    if (fm) |m| {
        const om = o.discharge_milestone orelse return m == .indefinite;
        if (om != m) return false;
    }
    if (fpri) |p| if (o.priority != p) return false;
    return true;
}

fn emitJsonl(
    set: *const Set,
    writer: anytype,
    fp: ?Plane,
    fm: ?Milestone,
    fpri: ?Prio,
) !void {
    // Deterministic id order.
    var it = set.obligations.iterator();
    var ids = std.ArrayList(u64){};
    defer ids.deinit(std.heap.page_allocator);
    while (it.next()) |kv| {
        try ids.append(std.heap.page_allocator, kv.key_ptr.*);
    }
    std.mem.sort(u64, ids.items, {}, std.sort.asc(u64));
    for (ids.items) |id| {
        const o = set.obligations.get(id).?;
        if (!matches(o, fp, fm, fpri)) continue;
        try o.jsonLine(writer);
    }
}

fn emitSummary(
    set: *const Set,
    writer: anytype,
    scratch: *[4096]u8,
    fp: ?Plane,
    fm: ?Milestone,
    fpri: ?Prio,
) !void {
    _ = scratch;
    const total = set.outstandingCount();
    const fwd = set.outstandingCountByPhase(.forward);
    const bwd = set.outstandingCountByPhase(.backward);

    try writer.print("\n== zigllm obligation board (M0 bootstrap) ==\n", .{});
    try writer.print("outstanding: {d} total ({d} forward, {d} backward)\n", .{ total, fwd, bwd });
    try writer.print("by priority (forward): P0={d} P1={d} P2={d}\n", .{
        set.outstandingCountByPriority(.p0, .forward),
        set.outstandingCountByPriority(.p1, .forward),
        set.outstandingCountByPriority(.p2, .forward),
    });
    try writer.print("by priority (backward): P0={d} P1={d} P2={d}\n\n", .{
        set.outstandingCountByPriority(.p0, .backward),
        set.outstandingCountByPriority(.p1, .backward),
        set.outstandingCountByPriority(.p2, .backward),
    });

    // Group by discharge milestone.
    const milestones = [_]Milestone{
        .m0_constitution_freeze,
        .m1_contract_unification,
        .m2_runtime_unification,
        .m3_consumer_closure,
        .m4_claim_discipline,
        .m5_frontier_reattachment,
        .indefinite,
    };
    for (milestones) |m| {
        try writer.print("--- {s} ---\n", .{m.asString()});
        var any = false;
        // Iterate in id order for determinism.
        var it = set.obligations.iterator();
        var ids = std.ArrayList(u64){};
        defer ids.deinit(std.heap.page_allocator);
        while (it.next()) |kv| {
            try ids.append(std.heap.page_allocator, kv.key_ptr.*);
        }
        std.mem.sort(u64, ids.items, {}, std.sort.asc(u64));
        for (ids.items) |id| {
            const o = set.obligations.get(id).?;
            // Skip discharged + superseded — print OUTSTANDING only.
            // (Honest display: without this, the board showed all 60
            //  seeded obligations forever even after discharge.)
            if (o.discharged_at_ns != null) continue;
            if (o.superseded_by != null) continue;

            const om = o.discharge_milestone orelse .indefinite;
            if (om != m) continue;
            if (!matches(o, fp, fm, fpri)) continue;
            any = true;
            try writer.print(
                "  [{s} {s} {s} ad={s}] {s}\n    bearer: {s}\n    unlock: {s}\n",
                .{
                    o.priority.asString(),
                    if (o.blocking) "BLOCK" else "     ",
                    o.owner_plane.asString(),
                    o.ad_phase.asString(),
                    o.kind.asString(),
                    o.bearer,
                    o.unlock_condition,
                },
            );
        }
        if (!any) try writer.print("  (none)\n", .{});
        try writer.print("\n", .{});
    }

    try writer.print("(M0 bootstrap tool; retires when `zigllm doctor` is built in M4.)\n\n", .{});
}

fn printHelp() !void {
    const stdout_file = std.fs.File.stdout();
    const writer = stdout_file.deprecatedWriter();
    try writer.print(
        \\obligation-board — M0 bootstrap view of outstanding obligations.
        \\
        \\Usage:
        \\  obligation-board                     Grouped summary (default)
        \\  obligation-board --json              JSONL, stable id order
        \\  obligation-board --plane <p>         Filter by owner plane (semantic|resource|execution|observation|policy)
        \\  obligation-board --milestone <m>     Filter by discharge milestone (m0|m1|...|m5|indefinite)
        \\  obligation-board --priority <p>      Filter by priority (p0|p1|p2)
        \\  obligation-board -h | --help
        \\
        \\Policy-plane tool output: READ-ONLY. Does not mint support; does
        \\not influence control paths. See plan v4.2 Part I Plane 4 +
        \\`ci/language_functor_gate.sh`.
        \\
    , .{});
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "obligation_board: matches filter" {
    var set = Set.init(std.testing.allocator);
    defer set.deinit();
    try seeder.seedAll(&set);

    // Every P0 forward obligation should be blocking.
    var it = set.obligations.iterator();
    while (it.next()) |kv| {
        const o = kv.value_ptr.*;
        if (o.priority == .p0 and o.ad_phase == .forward) {
            try std.testing.expect(o.blocking);
        }
    }
}
