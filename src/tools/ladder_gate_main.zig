// tools/ladder_gate_main.zig — CI gate that turns the Closure Ladder
// from a tag into a law (BACKLOG_2026_04_18 A4).
//
// Each obligation in the seeded ObligationSet carries an
// `expected_closure: ClosureLevel`. We project every obligation to an
// observed closure state:
//
//   discharged  → expected_closure  (the bearer has reached the rung
//                                    it promised — the claim is paid)
//   superseded  → top (.runtime)    (the bearer was replaced; its
//                                    own closure is no longer binding)
//   outstanding → bot (.absent)     (the rung is still promissory)
//
// `meet_over_all` folds the poset meet (greatest lower bound) over
// every observed state. As outstanding obligations get discharged or
// superseded, meet rises monotonically in the poset, so CI can assert:
//
//     lte(meet_prev, meet_now)
//
// A regression is a commit that drops the meet below its prior rank.
//
// This file is a standalone binary (plan v4.2 "separate-binaries are
// contract"). Observation-plane: it READS obligation state and WRITES
// `.ladder_state.json`. It never mints policy.

const std = @import("std");
const bundle = @import("obligation_bundle");
const obligation = bundle.obligation;
const seeder = bundle.obligation_seeder;
const ladder = bundle.closure_ladder;

const Set = obligation.ObligationSet;
const ClosureLevel = obligation.ClosureLevel;

// Observed closure state of a single obligation — see module header
// for the projection rules.
fn observedClosure(o: obligation.Obligation) ClosureLevel {
    if (o.discharged_at_ns != null) return o.expected_closure;
    if (o.superseded_by != null) return ladder.top();
    return ladder.bot();
}

// meet_over_all: fold the poset meet across every obligation's
// observed closure. Empty set returns top (neutral for meet).
fn meetOverAll(set: *const Set) ClosureLevel {
    var acc: ClosureLevel = ladder.top();
    var it = set.obligations.iterator();
    while (it.next()) |kv| {
        acc = ladder.meet(acc, observedClosure(kv.value_ptr.*));
    }
    return acc;
}

const CliOpts = struct {
    out_path: []const u8 = ".ladder_state.json",
    compare_path: ?[]const u8 = null,
};

// Parses argv in place; returned CliOpts borrows slices from `args`
// (caller keeps `args` alive for the whole program run).
fn parseArgs(args: []const [:0]u8) !CliOpts {
    var opts: CliOpts = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--out") and i + 1 < args.len) {
            i += 1;
            opts.out_path = args[i];
        } else if (std.mem.eql(u8, a, "--compare") and i + 1 < args.len) {
            i += 1;
            opts.compare_path = args[i];
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try printHelp();
            std.process.exit(0);
        } else {
            std.debug.print("unknown arg: {s}\n", .{a});
            std.process.exit(2);
        }
    }
    return opts;
}

fn printHelp() !void {
    const writer = std.fs.File.stdout().deprecatedWriter();
    try writer.print(
        \\zigllm-ladder-gate — Closure-Ladder CI gate (BACKLOG A4).
        \\
        \\Computes `meet_over_all` across the obligation set using the
        \\closure_ladder poset + meet. Writes the result + per-obligation
        \\observed closure to a JSON file. If --compare is given, fails
        \\non-zero when `meet_value` has regressed in the poset.
        \\
        \\Usage:
        \\  zigllm-ladder-gate [--out <path>] [--compare <prior.json>]
        \\
        \\  --out <path>        Output file (default: .ladder_state.json)
        \\  --compare <path>    Fail if meet_value(current) < meet_value(prior)
        \\
        \\Exit codes:
        \\  0  ok (or improved)
        \\  1  regression (meet strictly lower than prior)
        \\  2  tool error (bad arg, I/O, malformed prior JSON)
        \\
    , .{});
}

fn writeState(
    set: *const Set,
    meet_value: ClosureLevel,
    computed_at_ns: i64,
    path: []const u8,
) !void {
    var file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    const w = file.deprecatedWriter();

    try w.print(
        "{{\n  \"meet_value\": \"{s}\",\n  \"computed_at_ns\": {d},\n  \"per_obligation\": {{\n",
        .{ meet_value.asString(), computed_at_ns },
    );

    // Deterministic key order: sort ids ascending.
    var ids_buf = std.ArrayList(obligation.ObligationId){};
    defer ids_buf.deinit(std.heap.page_allocator);
    var it = set.obligations.iterator();
    while (it.next()) |kv| {
        try ids_buf.append(std.heap.page_allocator, kv.key_ptr.*);
    }
    std.mem.sort(obligation.ObligationId, ids_buf.items, {}, std.sort.asc(obligation.ObligationId));

    for (ids_buf.items, 0..) |id, idx| {
        const o = set.obligations.get(id).?;
        const state = observedClosure(o);
        const comma = if (idx + 1 < ids_buf.items.len) "," else "";
        // Key: "<kind>::<bearer>::<ad_phase>" — matches the dedup key so
        // the artifact round-trips against the next run.
        try w.print(
            "    \"{s}::{s}::{s}\": \"{s}\"{s}\n",
            .{
                o.kind.asString(),
                o.bearer,
                o.ad_phase.asString(),
                state.asString(),
                comma,
            },
        );
    }
    try w.print("  }}\n}}\n", .{});
}

// Parse the `meet_value` scalar out of a prior state JSON file.
fn readPriorMeet(allocator: std.mem.Allocator, path: []const u8) !ClosureLevel {
    const text = try std.fs.cwd().readFileAlloc(allocator, path, 32 * 1024 * 1024);
    defer allocator.free(text);

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch
        return error.InvalidJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidJson;
    const obj = parsed.value.object;
    const mv = obj.get("meet_value") orelse return error.MissingField;
    if (mv != .string) return error.WrongType;
    return parseClosure(mv.string) orelse error.UnknownClosure;
}

fn parseClosure(s: []const u8) ?ClosureLevel {
    inline for (@typeInfo(ClosureLevel).@"enum".fields) |f| {
        if (std.mem.eql(u8, s, f.name)) return @field(ClosureLevel, f.name);
    }
    return null;
}

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .{};
    defer _ = gpa.deinit();
    const a = gpa.allocator();

    const args = try std.process.argsAlloc(a);
    defer std.process.argsFree(a, args);
    const opts = parseArgs(args) catch |err| {
        std.debug.print("ladder-gate: arg parse failed: {any}\n", .{err});
        std.process.exit(2);
    };

    var set = Set.init(a);
    defer set.deinit();
    seeder.seedAll(&set) catch |err| {
        std.debug.print("ladder-gate: seedAll failed: {any}\n", .{err});
        std.process.exit(2);
    };
    seeder.applyKnownDischarges(&set) catch |err| {
        std.debug.print("ladder-gate: applyKnownDischarges failed: {any}\n", .{err});
        std.process.exit(2);
    };

    const meet_now = meetOverAll(&set);
    const now_ns: i64 = @intCast(std.time.nanoTimestamp());

    writeState(&set, meet_now, now_ns, opts.out_path) catch |err| {
        std.debug.print("ladder-gate: write {s} failed: {any}\n", .{ opts.out_path, err });
        std.process.exit(2);
    };

    const stderr = std.fs.File.stderr().deprecatedWriter();
    try stderr.print(
        "ladder-gate: meet_over_all={s} obligations={d} out={s}\n",
        .{ meet_now.asString(), set.obligations.count(), opts.out_path },
    );

    if (opts.compare_path) |prior| {
        const meet_prev = readPriorMeet(a, prior) catch |err| {
            try stderr.print("ladder-gate: compare: read prior {s} failed: {any}\n", .{ prior, err });
            std.process.exit(2);
        };
        // Regression = meet_now < meet_prev in the poset.
        // Equivalently: lte(meet_prev, meet_now) must hold.
        if (!ladder.lte(meet_prev, meet_now)) {
            try stderr.print(
                "ladder-gate: REGRESSION prior={s} now={s} (meet dropped)\n",
                .{ meet_prev.asString(), meet_now.asString() },
            );
            std.process.exit(1);
        }
        try stderr.print(
            "ladder-gate: ok prior={s} <= now={s}\n",
            .{ meet_prev.asString(), meet_now.asString() },
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "observedClosure: discharged → expected, superseded → top, outstanding → bot" {
    const obl_discharged: obligation.Obligation = .{
        .id = 1,
        .kind = .double_registry,
        .priority = .p0,
        .blocking = true,
        .ad_phase = .forward,
        .proof_class = .aspirational,
        .owner_plane = .semantic,
        .expected_closure = .artifact,
        .expected_truth = .declared_w_obligations,
        .bearer = "x",
        .unlock_condition = "u",
        .discharge_milestone = .m1_contract_unification,
        .created_at_ns = 0,
        .superseded_by = null,
        .discharged_at_ns = 1234,
        .discharge_note = null,
    };
    try std.testing.expectEqual(ClosureLevel.artifact, observedClosure(obl_discharged));

    var obl_super = obl_discharged;
    obl_super.discharged_at_ns = null;
    obl_super.superseded_by = 42;
    try std.testing.expectEqual(ladder.top(), observedClosure(obl_super));

    var obl_out = obl_discharged;
    obl_out.discharged_at_ns = null;
    try std.testing.expectEqual(ladder.bot(), observedClosure(obl_out));
}

test "meetOverAll: [full, full, full] stays at full; any outstanding drags to bot" {
    var set = Set.init(std.testing.allocator);
    defer set.deinit();

    const id_a = try set.append(
        .double_registry, .p0, true, .forward, .aspirational, .semantic,
        .runtime, .ordinary_live, "a", "u", .m1_contract_unification,
    );
    const id_b = try set.append(
        .handwritten_rewrite, .p0, true, .forward, .aspirational, .semantic,
        .runtime, .ordinary_live, "b", "u", .m1_contract_unification,
    );
    const id_c = try set.append(
        .missing_cost_formula, .p1, false, .forward, .aspirational, .semantic,
        .runtime, .ordinary_live, "c", "u", .m1_contract_unification,
    );

    // All outstanding → meet = bot (absent).
    try std.testing.expectEqual(ladder.bot(), meetOverAll(&set));

    // Discharge all → meet = .runtime.
    try set.discharge(id_a, null, null);
    try set.discharge(id_b, null, null);
    try set.discharge(id_c, null, null);
    try std.testing.expectEqual(ClosureLevel.runtime, meetOverAll(&set));

    // If one ob regresses to a lower expected_closure, meet falls to
    // that rung (proves meet uses poset rank, not count).
    const id_d = try set.append(
        .premature_abstraction, .p2, false, .forward, .aspirational, .resource,
        .object, .declared_w_obligations, "d", "u", .m2_runtime_unification,
    );
    try set.discharge(id_d, null, null);
    try std.testing.expectEqual(ClosureLevel.object, meetOverAll(&set));
}

test "meetOverAll: superseded obligations count as top (don't drag meet down)" {
    var set = Set.init(std.testing.allocator);
    defer set.deinit();

    const id_a = try set.append(
        .double_registry, .p0, true, .forward, .aspirational, .semantic,
        .runtime, .ordinary_live, "a_v1", "replaced", .m1_contract_unification,
    );
    const id_b = try set.append(
        .double_registry, .p0, true, .forward, .aspirational, .semantic,
        .runtime, .ordinary_live, "a_v2", "current", .m1_contract_unification,
    );
    try set.supersede(id_a, id_b);
    try set.discharge(id_b, null, null);

    // a is superseded (→ top), b is discharged at runtime (→ runtime).
    // meet = runtime.
    try std.testing.expectEqual(ClosureLevel.runtime, meetOverAll(&set));
}

test "parseClosure: round-trips every ClosureLevel variant" {
    inline for (@typeInfo(ClosureLevel).@"enum".fields) |f| {
        const c = @field(ClosureLevel, f.name);
        const got = parseClosure(c.asString()) orelse return error.Unreachable;
        try std.testing.expectEqual(c, got);
    }
    try std.testing.expectEqual(@as(?ClosureLevel, null), parseClosure("nonsense"));
}

test "seeded+discharged state: meet_over_all is well-defined over the real registry" {
    // Smoke: the actual seeded+discharged obligation set produces a
    // closure-ladder value (doesn't crash, returns a real enum). This
    // pins regression in applyKnownDischarges shape.
    var set = Set.init(std.testing.allocator);
    defer set.deinit();
    try seeder.seedAll(&set);
    try seeder.applyKnownDischarges(&set);
    const meet_now = meetOverAll(&set);
    // Any ClosureLevel is fine; this test just proves the fold runs.
    _ = meet_now;
    try std.testing.expect(set.obligations.count() > 0);
}
