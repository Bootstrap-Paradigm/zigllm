// support_matrix.zig — M4 Phase 4-a · Policy-plane "what we support" deriver.
//
// Contract (plan v4.2 Part V M4):
//   SupportMatrix is a pure function from (obligations, consumers,
//   test_status) → SupportClaim rows. Every external claim ("zigllm
//   supports JSON mode", "MLX live", etc.) must trace to a row here.
//   No handwritten README or help strings — they all read from this.
//
// Design:
//   • Pure — no IO, no globals, no allocator lifecycle beyond what the
//     caller provides.
//   • Deterministic — same input produces same output, always.
//     Critical for the "SupportMatrix derivation deterministic and
//     reproducible" SLO (plan v4.2 Part VIII).
//   • Decomposed — derive() builds Rows from facts; formatting is
//     separate (zigllm doctor / zigllm support read the same Rows).
//
// Plane: Policy (outward-facing claims).
// Dependencies: std + obligation.zig + dispatch_consumer.zig.

const std = @import("std");
const obl = @import("obligation.zig");
const dc = @import("dispatch_consumer.zig");
const truth_lattice = @import("truth_lattice.zig");

/// One support row per capability we want to advertise.
pub const SupportClaim = struct {
    /// e.g. "json_mode", "prefix_cache", "llamacpp_consumer", "mlx_consumer"
    capability: []const u8,
    truth_class: dc.TruthClass,
    evidence: []const u8, // short explanation for humans
    outstanding_obligations: []const obl.ObligationKind,
};

pub const SupportMatrix = struct {
    claims: []SupportClaim,
    /// Counts for the quick summary.
    count_by_truth: [5]usize, // indexed by @intFromEnum(TruthClass)

    pub fn countFor(self: SupportMatrix, t: dc.TruthClass) usize {
        return self.count_by_truth[@intFromEnum(t)];
    }

    pub fn deinit(self: *SupportMatrix, allocator: std.mem.Allocator) void {
        for (self.claims) |c| {
            allocator.free(c.capability);
            allocator.free(c.evidence);
            allocator.free(c.outstanding_obligations);
        }
        allocator.free(self.claims);
    }
};

pub const DeriveInput = struct {
    obligations: *const obl.ObligationSet,
    registry: *const dc.ConsumerRegistry,
    /// Is the test-l17 aggregate currently green? (Caller-supplied.)
    tests_green: bool,
};

pub fn derive(allocator: std.mem.Allocator, in: DeriveInput) !SupportMatrix {
    var rows = std.ArrayListUnmanaged(SupportClaim){};
    errdefer {
        for (rows.items) |r| allocator.free(r.outstanding_obligations);
        rows.deinit(allocator);
    }

    // 1. Per-consumer capability rows.
    for (in.registry.consumers.items) |consumer| {
        const cap = consumer.capabilities();
        // Find obligations bearing against this consumer's name.
        var obligations_for = std.ArrayListUnmanaged(obl.ObligationKind){};
        defer obligations_for.deinit(allocator);
        try gatherObligationsByBearerSubstring(&in.obligations.*, cap.name, &obligations_for, allocator);

        var row_cap_buf: [96]u8 = undefined;
        const cap_name = try std.fmt.bufPrint(&row_cap_buf, "consumer.{s}", .{cap.name});
        const obligations_owned = try obligations_for.toOwnedSlice(allocator);
        try rows.append(allocator, .{
            .capability = try allocator.dupe(u8, cap_name),
            .truth_class = cap.truth_class,
            .evidence = try allocator.dupe(u8, cap.short_description),
            .outstanding_obligations = obligations_owned,
        });
    }

    // 2. Well-known capability rows derived from obligations + tests.
    // These are the main-line claims users care about.
    const WellKnown = struct {
        cap: []const u8,
        evidence_when_clean: []const u8,
        evidence_when_dirty: []const u8,
        blocker_kinds: []const obl.ObligationKind,
        baseline_truth_when_clean: dc.TruthClass,
        baseline_truth_when_dirty: dc.TruthClass,
    };

    const well_known = [_]WellKnown{
        .{
            .cap = "structured_output.json_mode",
            .evidence_when_clean = "ConstraintRegistry.json preset; 12 tests green",
            .evidence_when_dirty = "ConstraintRegistry in place; serve wiring pending",
            .blocker_kinds = &.{.constraint_fragmented},
            .baseline_truth_when_clean = .ordinary_live,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
        .{
            .cap = "request.lease_linear",
            .evidence_when_clean = "ExecutionLease 4-state; 9 tests incl. 1000-walkthrough stress",
            .evidence_when_dirty = "ExecutionLease module live; serve wiring pending",
            .blocker_kinds = &.{.no_execution_lease},
            .baseline_truth_when_clean = .ordinary_live,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
        .{
            .cap = "prefix.sharing",
            .evidence_when_clean = "PrefixStore unified; LRU + longest-prefix; 11 tests",
            .evidence_when_dirty = "PrefixStore live; template_cache wiring pending",
            .blocker_kinds = &.{.runtime_prefix_truth_split},
            .baseline_truth_when_clean = .ordinary_live,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
        .{
            .cap = "lane.diffusion.online_request_world",
            .evidence_when_clean = "DiffusionState + image route survive the live request shell",
            .evidence_when_dirty = "Diffusion artifacts exist; live request shell incarnation pending",
            .blocker_kinds = &.{.diffusion_lane_unmaterialized},
            .baseline_truth_when_clean = .ordinary_live,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
        .{
            .cap = "kernel_contract.formula_dsl",
            .evidence_when_clean = "FormulaExpr DSL; 30 tests; 54/54 kernel JSON formulas parse+typecheck",
            .evidence_when_dirty = "DSL present; coverage incomplete",
            .blocker_kinds = &.{ .missing_cost_formula, .string_formula_unparseable },
            .baseline_truth_when_clean = .measured,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
        .{
            .cap = "kernel_contract.single_registry",
            .evidence_when_clean = "pckc_registry deleted; kernel_registry canonical",
            .evidence_when_dirty = "Dual registry outstanding",
            .blocker_kinds = &.{.double_registry},
            .baseline_truth_when_clean = .ordinary_live,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
        .{
            .cap = "memory_plan.truth_classes",
            .evidence_when_clean = "MemoryReport exact/safe/heuristic separation + invariant test",
            .evidence_when_dirty = "Memory numbers mix proven and estimated",
            .blocker_kinds = &.{.approx_memory_pollutes_proof},
            .baseline_truth_when_clean = .deduced,
            .baseline_truth_when_dirty = .declared_with_obligations,
        },
    };

    for (well_known) |wk| {
        var blockers_for = std.ArrayListUnmanaged(obl.ObligationKind){};
        defer blockers_for.deinit(allocator);
        for (wk.blocker_kinds) |bk| {
            if (obligationOutstanding(in.obligations, bk)) {
                try blockers_for.append(allocator, bk);
            }
        }
        const is_clean = blockers_for.items.len == 0 and in.tests_green;
        // Lattice-driven downgrade: clean baseline ⊓ blocker-demotion.
        // Equivalent to the prior if/else, but the law is verified in
        // truth_lattice.zig — meet(clean, declared_with_obligations)
        // is always ≤ clean and ≤ declared_with_obligations, so
        // blockers can never *upgrade* a weaker baseline by accident.
        const truth = if (is_clean)
            wk.baseline_truth_when_clean
        else
            truth_lattice.meet(wk.baseline_truth_when_clean, wk.baseline_truth_when_dirty);
        const evidence = if (is_clean) wk.evidence_when_clean else wk.evidence_when_dirty;
        const blockers_owned = try blockers_for.toOwnedSlice(allocator);
        try rows.append(allocator, .{
            .capability = try allocator.dupe(u8, wk.cap),
            .truth_class = truth,
            .evidence = try allocator.dupe(u8, evidence),
            .outstanding_obligations = blockers_owned,
        });
    }

    // 3. Compute truth-class histogram.
    var hist: [5]usize = [_]usize{0} ** 5;
    for (rows.items) |r| {
        hist[@intFromEnum(r.truth_class)] += 1;
    }

    const owned_rows = try rows.toOwnedSlice(allocator);
    return .{
        .claims = owned_rows,
        .count_by_truth = hist,
    };
}

fn obligationOutstanding(set: *const obl.ObligationSet, kind: obl.ObligationKind) bool {
    var it = set.obligations.iterator();
    while (it.next()) |kv| {
        const o = kv.value_ptr.*;
        if (o.kind == kind and o.discharged_at_ns == null and o.superseded_by == null) {
            return true;
        }
    }
    return false;
}

fn gatherObligationsByBearerSubstring(
    set: *const obl.ObligationSet,
    needle: []const u8,
    out: *std.ArrayListUnmanaged(obl.ObligationKind),
    allocator: std.mem.Allocator,
) !void {
    var it = set.obligations.iterator();
    while (it.next()) |kv| {
        const o = kv.value_ptr.*;
        if (o.discharged_at_ns != null or o.superseded_by != null) continue;
        if (std.mem.indexOf(u8, o.bearer, needle) != null) {
            try out.append(allocator, o.kind);
        }
    }
}

/// Free-form pretty printer used by `zigllm doctor` / `zigllm support`.
pub fn writeHuman(
    matrix: SupportMatrix,
    writer: anytype,
) !void {
    try writer.print(
        "SupportMatrix: {d} capabilities (deduced={d}, declared_w_obl={d}, measured={d}, ordinary_live={d}, metadata_only={d})\n",
        .{
            matrix.claims.len,
            matrix.countFor(.deduced),
            matrix.countFor(.declared_with_obligations),
            matrix.countFor(.measured),
            matrix.countFor(.ordinary_live),
            matrix.countFor(.metadata_only),
        },
    );
    for (matrix.claims) |c| {
        try writer.print(
            "  [{s:22}] {s:40} — {s}\n",
            .{ c.truth_class.asString(), c.capability, c.evidence },
        );
        if (c.outstanding_obligations.len > 0) {
            try writer.print("    obligations: ", .{});
            for (c.outstanding_obligations, 0..) |k, i| {
                if (i > 0) try writer.print(", ", .{});
                try writer.print("{s}", .{@tagName(k)});
            }
            try writer.print("\n", .{});
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "derive: empty registry + no obligations still produces well-known rows" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m.deinit(allocator);

    // 7 well-known rows; 0 consumer rows.
    try std.testing.expectEqual(@as(usize, 7), m.claims.len);
}

test "derive: well-known rows go ordinary_live when no blocker outstanding" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m.deinit(allocator);

    // With no outstanding blockers, json_mode / lease / prefix / diffusion lane /
    // single_registry should be .ordinary_live; formula_dsl .measured;
    // memory_plan .deduced.
    try std.testing.expect(m.countFor(.ordinary_live) >= 5);
    try std.testing.expect(m.countFor(.measured) >= 1);
    try std.testing.expect(m.countFor(.deduced) >= 1);
}

test "derive: blockers demote truth_class to declared_with_obligations" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    _ = try set.append(
        .no_execution_lease,
        .p0,
        true,
        .forward,
        .aspirational,
        .resource,
        .path,
        .declared_w_obligations,
        "src/modes/serve.zig",
        "tbd",
        .m2_runtime_unification,
    );
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m.deinit(allocator);

    // request.lease_linear row should be demoted.
    var found = false;
    for (m.claims) |c| {
        if (std.mem.eql(u8, c.capability, "request.lease_linear")) {
            try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, c.truth_class);
            try std.testing.expect(c.outstanding_obligations.len >= 1);
            found = true;
        }
    }
    try std.testing.expect(found);
}

test "derive: diffusion blocker demotes online diffusion request world" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    _ = try set.append(
        .diffusion_lane_unmaterialized,
        .p2,
        false,
        .forward,
        .aspirational,
        .execution,
        .artifact,
        .declared_w_obligations,
        "src/engine/dit.zig + future diffusion lane",
        "tbd",
        .indefinite,
    );
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m.deinit(allocator);

    var found = false;
    for (m.claims) |c| {
        if (std.mem.eql(u8, c.capability, "lane.diffusion.online_request_world")) {
            try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, c.truth_class);
            try std.testing.expectEqual(@as(usize, 1), c.outstanding_obligations.len);
            try std.testing.expectEqual(obl.ObligationKind.diffusion_lane_unmaterialized, c.outstanding_obligations[0]);
            found = true;
        }
    }
    try std.testing.expect(found);
}

test "derive: tests_green=false demotes everything to declared_w_obl" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = false, // critical
    });
    defer m.deinit(allocator);

    // Everything that depended on "no blockers" gets demoted.
    try std.testing.expectEqual(@as(usize, 0), m.countFor(.ordinary_live));
    try std.testing.expect(m.countFor(.declared_with_obligations) >= 4);
}

test "derive: per-consumer rows appear" {
    const consumers = @import("consumers.zig");
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var lla = consumers.LlamaCppConsumer.init(struct {
        fn exec(p: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
            _ = p;
            return .{ .live = .{ .tokens_emitted = 5 } };
        }
    }.exec);
    try reg.register(lla.consumer());

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m.deinit(allocator);

    // 7 well-known + 1 consumer row = 8.
    try std.testing.expectEqual(@as(usize, 8), m.claims.len);

    var llama_found = false;
    for (m.claims) |c| {
        if (std.mem.eql(u8, c.capability, "consumer.llamacpp")) {
            try std.testing.expectEqual(dc.TruthClass.ordinary_live, c.truth_class);
            llama_found = true;
        }
    }
    try std.testing.expect(llama_found);
}

test "derive: determinism — identical input produces identical matrix" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    _ = try set.append(
        .double_registry,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "src/pckc_registry.zig",
        "tbd",
        .m1_contract_unification,
    );
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m1 = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m1.deinit(allocator);
    var m2 = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m2.deinit(allocator);

    try std.testing.expectEqual(m1.claims.len, m2.claims.len);
    for (m1.claims, m2.claims) |a, b| {
        try std.testing.expectEqualStrings(a.capability, b.capability);
        try std.testing.expectEqual(a.truth_class, b.truth_class);
        try std.testing.expectEqualStrings(a.evidence, b.evidence);
        try std.testing.expectEqual(a.outstanding_obligations.len, b.outstanding_obligations.len);
    }
    try std.testing.expectEqualSlices(usize, &m1.count_by_truth, &m2.count_by_truth);
}

test "writeHuman: produces deterministic text output" {
    const allocator = std.testing.allocator;
    var set = obl.ObligationSet.init(allocator);
    defer set.deinit();
    var reg = dc.ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var m = try derive(allocator, .{
        .obligations = &set,
        .registry = &reg,
        .tests_green = true,
    });
    defer m.deinit(allocator);

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try writeHuman(m, buf.writer(allocator));
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "SupportMatrix") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "ordinary_live") != null);
}
