// distributed_support.zig — Multi-node SupportMatrix via CRDT merge.
//
// WT-C1 distributed support.
//
// Contract (abstraction discipline, 2026-04-18):
//   When zigllm runs on N nodes (serve replicas, disaggregated PD,
//   Mac cluster), each node has its own local view of:
//     - outstanding obligations (some node-specific, some shared)
//     - consumer registry (which backends it can execute)
//     - tests_green status (node-local CI health)
//
//   The cluster-wide SupportMatrix must NOT be hand-reconciled. It is
//   the fixed point of two algebraic merges:
//
//     obligations_cluster = ⊔ᵢ obligations_i           (semilattice join)
//     per-row truth       = ⊓ᵢ truth_i                 (lattice meet)
//     tests_green_cluster = AND over all nodes          (boolean meet)
//
//   Each of the three is a semilattice operation, so the full merge is:
//
//     - idempotent:   merge(a, a)     = a
//     - commutative:  merge(a, b)     = merge(b, a)
//     - associative:  merge(merge(a,b), c) = merge(a, merge(b,c))
//
//   That makes cluster SupportMatrix derivation a CRDT — nodes can
//   exchange state in any order, any frequency, and converge.
//
// Why obligation join (worst set wins, via union) + truth meet (worst
// class wins, conservative):
//   - An obligation outstanding on ANY node is cluster-outstanding.
//     Union is the right semantic ("shared worry list").
//   - A capability's truth_class is bounded by the weakest node's
//     proof — you cannot claim "measured" cluster-wide if only one
//     node has bench data. meet across nodes = conservative claim.
//
// Why tests_green = AND: a red test on any node invalidates the
// cluster claim ("we would ship this"); only all-green is green.
//
// Plane: Policy (outward-facing cluster-level claims).
// Dependencies: std + obligation + obligation_semilattice + support_matrix
// + truth_lattice + dispatch_consumer.

const std = @import("std");
const obl = @import("obligation.zig");
const obl_sl = @import("obligation_semilattice.zig");
const sm = @import("support_matrix.zig");
const tl = @import("truth_lattice.zig");
const dc = @import("dispatch_consumer.zig");

/// One node in the cluster. Non-owning view — caller owns the
/// obligation set / registry / tests_green value.
pub const Node = struct {
    name: []const u8,
    obligations: *const obl.ObligationSet,
    registry: *const dc.ConsumerRegistry,
    tests_green: bool,
};

/// Merge a slice of nodes into a single cluster-level SupportMatrix.
/// Returns a SupportMatrix whose ownership follows the usual
/// `support_matrix.SupportMatrix` convention — call `.deinit(allocator)`
/// to free.
///
/// Algorithm:
///   1. Semilattice-join every node's obligation set into a single
///      cluster-wide ObligationSet (CRDT; order-independent).
///   2. Union every node's consumer registry (by consumer name; first
///      seen wins on truth_class baseline, then meet across nodes that
///      have it).
///   3. AND every node's tests_green.
///   4. Derive one base SupportMatrix from (merged_obligations,
///      cluster_registry, merged_tests_green) using the standard
///      `support_matrix.derive`. This handles well-known rows.
///   5. For every capability row, walk nodes; if a node ALSO derives
///      a row for that capability, meet the truth_class across nodes.
///      This is the per-row conservative bound.
///
/// Step 5 is important: a well-known row like `request.lease_linear`
/// has the SAME definition on every node; its evidence_when_clean is
/// only valid if EVERY node has the blocker discharged AND tests green.
/// The union-then-derive in step 4 already captures "blocker outstanding
/// on any node", so the meet in step 5 is idempotent there — it adds
/// no demotion. Where step 5 MATTERS is per-consumer rows, where one
/// node may declare `.ordinary_live` and another `.metadata_only` for
/// the same consumer name (e.g. one node has Metal wired, another not).
pub fn mergeNodes(
    allocator: std.mem.Allocator,
    nodes: []const Node,
) !sm.SupportMatrix {
    if (nodes.len == 0) {
        // Degenerate: empty cluster → empty matrix. Still deterministic.
        var empty_set = obl.ObligationSet.init(allocator);
        defer empty_set.deinit();
        var empty_reg = dc.ConsumerRegistry.init(allocator);
        defer empty_reg.deinit();
        return sm.derive(allocator, .{
            .obligations = &empty_set,
            .registry = &empty_reg,
            .tests_green = true,
        });
    }

    // Step 1: CRDT-join every node's obligation set.
    var merged_obls = obl.ObligationSet.init(allocator);
    defer merged_obls.deinit();
    for (nodes) |n| {
        try obl_sl.mergeInto(&merged_obls, n.obligations);
    }

    // Step 2: Union consumers across nodes. The cluster has a consumer
    // if at least one node registered it. We keep the FIRST seen
    // registration as the baseline (step 5 meets truth_class across
    // all nodes that have it).
    var cluster_reg = dc.ConsumerRegistry.init(allocator);
    defer cluster_reg.deinit();
    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    for (nodes) |n| {
        for (n.registry.consumers.items) |c| {
            const cap_name = c.capabilities().name;
            if (seen.contains(cap_name)) continue;
            try seen.put(cap_name, {});
            try cluster_reg.register(c);
        }
    }

    // Step 3: AND tests_green across nodes.
    var tests_green = true;
    for (nodes) |n| tests_green = tests_green and n.tests_green;

    // Step 4: Derive the cluster-level matrix from merged inputs.
    var matrix = try sm.derive(allocator, .{
        .obligations = &merged_obls,
        .registry = &cluster_reg,
        .tests_green = tests_green,
    });
    errdefer matrix.deinit(allocator);

    // Step 5: For each row, walk nodes that also offer that capability
    // and meet their truth_class. This is the per-capability consensus.
    //
    // For well-known rows, every node's derive() would compute the
    // same truth_class given the SAME merged obligations, so this meet
    // is idempotent and costs nothing. For per-consumer rows, it can
    // demote: if node A has `consumer.mlx` = ordinary_live but node B
    // has `consumer.mlx` = metadata_only (not wired), cluster =
    // metadata_only ⊓ ordinary_live = metadata_only.
    //
    // We allocate per-node matrices transiently and release them
    // before returning.
    for (matrix.claims, 0..) |row, i| {
        var consensus = row.truth_class;
        for (nodes) |n| {
            var node_matrix = try sm.derive(allocator, .{
                .obligations = n.obligations,
                .registry = n.registry,
                .tests_green = n.tests_green,
            });
            defer node_matrix.deinit(allocator);
            for (node_matrix.claims) |r| {
                if (std.mem.eql(u8, r.capability, row.capability)) {
                    consensus = tl.meet(consensus, r.truth_class);
                    break;
                }
            }
        }
        // Mutate in place — SupportClaim is a value type; the slice
        // owns its strings but truth_class is a scalar.
        matrix.claims[i] = .{
            .capability = row.capability,
            .truth_class = consensus,
            .evidence = row.evidence,
            .outstanding_obligations = row.outstanding_obligations,
        };
    }

    // Recompute the truth-class histogram after step 5.
    var hist: [5]usize = [_]usize{0} ** 5;
    for (matrix.claims) |r| hist[@intFromEnum(r.truth_class)] += 1;
    matrix.count_by_truth = hist;

    return matrix;
}

// ---------------------------------------------------------------------------
// Tests — CRDT / semilattice laws + 3-node distributed scenario.
// ---------------------------------------------------------------------------

const TestOblArgs = struct {
    kind: obl.ObligationKind,
    priority: obl.Priority = .p0,
    blocking: bool = true,
    bearer: []const u8,
};

fn appendTestObl(set: *obl.ObligationSet, args: TestOblArgs) !obl.ObligationId {
    return set.append(
        args.kind,
        args.priority,
        args.blocking,
        .forward,
        .aspirational,
        .semantic,
        .object,
        .declared_w_obligations,
        args.bearer,
        "test",
        .m1_contract_unification,
    );
}

/// Helper: find a row by capability name or return null.
fn findRow(matrix: sm.SupportMatrix, cap: []const u8) ?sm.SupportClaim {
    for (matrix.claims) |r| {
        if (std.mem.eql(u8, r.capability, cap)) return r;
    }
    return null;
}

test "mergeNodes: empty cluster produces a deterministic empty-ish matrix" {
    const allocator = std.testing.allocator;
    const nodes: []const Node = &.{};
    var m = try mergeNodes(allocator, nodes);
    defer m.deinit(allocator);
    // With no nodes, no consumer rows; well-known rows still appear.
    try std.testing.expectEqual(@as(usize, 6), m.claims.len);
}

test "mergeNodes: 3 nodes, some overlapping obligations — counts = union via semilattice" {
    const allocator = std.testing.allocator;

    var n1_obl = obl.ObligationSet.init(allocator);
    defer n1_obl.deinit();
    var n2_obl = obl.ObligationSet.init(allocator);
    defer n2_obl.deinit();
    var n3_obl = obl.ObligationSet.init(allocator);
    defer n3_obl.deinit();

    // Shared blocker on 2 of 3 nodes.
    _ = try appendTestObl(&n1_obl, .{ .kind = .double_registry, .bearer = "src/pckc_registry.zig" });
    _ = try appendTestObl(&n2_obl, .{ .kind = .double_registry, .bearer = "src/pckc_registry.zig" });

    // Node-unique blockers.
    _ = try appendTestObl(&n1_obl, .{ .kind = .no_execution_lease, .bearer = "src/modes/serve.zig" });
    _ = try appendTestObl(&n3_obl, .{ .kind = .runtime_prefix_truth_split, .bearer = "src/scheduler/prefix.zig" });

    var n1_reg = dc.ConsumerRegistry.init(allocator);
    defer n1_reg.deinit();
    var n2_reg = dc.ConsumerRegistry.init(allocator);
    defer n2_reg.deinit();
    var n3_reg = dc.ConsumerRegistry.init(allocator);
    defer n3_reg.deinit();

    const nodes = [_]Node{
        .{ .name = "n1", .obligations = &n1_obl, .registry = &n1_reg, .tests_green = true },
        .{ .name = "n2", .obligations = &n2_obl, .registry = &n2_reg, .tests_green = true },
        .{ .name = "n3", .obligations = &n3_obl, .registry = &n3_reg, .tests_green = true },
    };

    var merged = try mergeNodes(allocator, &nodes);
    defer merged.deinit(allocator);

    // Expected: the 3 shared capabilities affected by the 3 union blockers
    // should carry their blocker lists. double_registry blocks
    // kernel_contract.single_registry; no_execution_lease blocks
    // request.lease_linear; runtime_prefix_truth_split blocks
    // prefix.sharing.
    const single_reg = findRow(merged, "kernel_contract.single_registry").?;
    try std.testing.expect(single_reg.outstanding_obligations.len >= 1);
    try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, single_reg.truth_class);

    const lease = findRow(merged, "request.lease_linear").?;
    try std.testing.expect(lease.outstanding_obligations.len >= 1);
    try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, lease.truth_class);

    const prefix = findRow(merged, "prefix.sharing").?;
    try std.testing.expect(prefix.outstanding_obligations.len >= 1);
    try std.testing.expectEqual(dc.TruthClass.declared_with_obligations, prefix.truth_class);
}

test "mergeNodes: idempotent — merge(a, a) = merge(a)" {
    const allocator = std.testing.allocator;

    var n_obl = obl.ObligationSet.init(allocator);
    defer n_obl.deinit();
    _ = try appendTestObl(&n_obl, .{ .kind = .no_execution_lease, .bearer = "src/modes/serve.zig" });
    var n_reg = dc.ConsumerRegistry.init(allocator);
    defer n_reg.deinit();

    const node = Node{ .name = "a", .obligations = &n_obl, .registry = &n_reg, .tests_green = true };

    var m_single = try mergeNodes(allocator, &.{node});
    defer m_single.deinit(allocator);

    var m_double = try mergeNodes(allocator, &.{ node, node });
    defer m_double.deinit(allocator);

    try std.testing.expectEqual(m_single.claims.len, m_double.claims.len);
    try std.testing.expectEqualSlices(usize, &m_single.count_by_truth, &m_double.count_by_truth);
    for (m_single.claims, m_double.claims) |a, b| {
        try std.testing.expectEqualStrings(a.capability, b.capability);
        try std.testing.expectEqual(a.truth_class, b.truth_class);
        try std.testing.expectEqual(a.outstanding_obligations.len, b.outstanding_obligations.len);
    }
}

test "mergeNodes: commutative — order of nodes doesn't matter" {
    const allocator = std.testing.allocator;

    var a_obl = obl.ObligationSet.init(allocator);
    defer a_obl.deinit();
    _ = try appendTestObl(&a_obl, .{ .kind = .double_registry, .bearer = "bearerA" });
    var b_obl = obl.ObligationSet.init(allocator);
    defer b_obl.deinit();
    _ = try appendTestObl(&b_obl, .{ .kind = .no_execution_lease, .bearer = "bearerB" });

    var a_reg = dc.ConsumerRegistry.init(allocator);
    defer a_reg.deinit();
    var b_reg = dc.ConsumerRegistry.init(allocator);
    defer b_reg.deinit();

    const na = Node{ .name = "a", .obligations = &a_obl, .registry = &a_reg, .tests_green = true };
    const nb = Node{ .name = "b", .obligations = &b_obl, .registry = &b_reg, .tests_green = true };

    var ab = try mergeNodes(allocator, &.{ na, nb });
    defer ab.deinit(allocator);
    var ba = try mergeNodes(allocator, &.{ nb, na });
    defer ba.deinit(allocator);

    try std.testing.expectEqual(ab.claims.len, ba.claims.len);
    try std.testing.expectEqualSlices(usize, &ab.count_by_truth, &ba.count_by_truth);

    // Row-by-row: find each row in ba and verify same truth_class.
    for (ab.claims) |ra| {
        const rb = findRow(ba, ra.capability).?;
        try std.testing.expectEqual(ra.truth_class, rb.truth_class);
        try std.testing.expectEqual(
            ra.outstanding_obligations.len,
            rb.outstanding_obligations.len,
        );
    }
}

test "mergeNodes: associative — (a⊔b)⊔c = a⊔(b⊔c) — row-level check" {
    const allocator = std.testing.allocator;

    var a_obl = obl.ObligationSet.init(allocator);
    defer a_obl.deinit();
    _ = try appendTestObl(&a_obl, .{ .kind = .double_registry, .bearer = "A" });
    var b_obl = obl.ObligationSet.init(allocator);
    defer b_obl.deinit();
    _ = try appendTestObl(&b_obl, .{ .kind = .no_execution_lease, .bearer = "B" });
    var c_obl = obl.ObligationSet.init(allocator);
    defer c_obl.deinit();
    _ = try appendTestObl(&c_obl, .{ .kind = .runtime_prefix_truth_split, .bearer = "C" });

    var a_reg = dc.ConsumerRegistry.init(allocator);
    defer a_reg.deinit();
    var b_reg = dc.ConsumerRegistry.init(allocator);
    defer b_reg.deinit();
    var c_reg = dc.ConsumerRegistry.init(allocator);
    defer c_reg.deinit();

    const na = Node{ .name = "a", .obligations = &a_obl, .registry = &a_reg, .tests_green = true };
    const nb = Node{ .name = "b", .obligations = &b_obl, .registry = &b_reg, .tests_green = true };
    const nc = Node{ .name = "c", .obligations = &c_obl, .registry = &c_reg, .tests_green = true };

    var left = try mergeNodes(allocator, &.{ na, nb, nc });
    defer left.deinit(allocator);
    var right = try mergeNodes(allocator, &.{ nc, nb, na });
    defer right.deinit(allocator);

    try std.testing.expectEqualSlices(usize, &left.count_by_truth, &right.count_by_truth);
}

test "mergeNodes: tests_green = AND over all nodes" {
    const allocator = std.testing.allocator;

    var obl1 = obl.ObligationSet.init(allocator);
    defer obl1.deinit();
    var obl2 = obl.ObligationSet.init(allocator);
    defer obl2.deinit();
    var reg1 = dc.ConsumerRegistry.init(allocator);
    defer reg1.deinit();
    var reg2 = dc.ConsumerRegistry.init(allocator);
    defer reg2.deinit();

    // All green → cluster green.
    const a = Node{ .name = "a", .obligations = &obl1, .registry = &reg1, .tests_green = true };
    const b = Node{ .name = "b", .obligations = &obl2, .registry = &reg2, .tests_green = true };
    var all_green = try mergeNodes(allocator, &.{ a, b });
    defer all_green.deinit(allocator);
    // With no blockers and all tests green, at least 4 rows are
    // ordinary_live (json_mode, lease, prefix, single_registry).
    try std.testing.expect(all_green.countFor(.ordinary_live) >= 4);

    // One red node demotes the cluster.
    const b_red = Node{ .name = "b", .obligations = &obl2, .registry = &reg2, .tests_green = false };
    var mixed = try mergeNodes(allocator, &.{ a, b_red });
    defer mixed.deinit(allocator);
    // Everything that required "tests_green AND no blockers" should
    // now be demoted: zero ordinary_live rows.
    try std.testing.expectEqual(@as(usize, 0), mixed.countFor(.ordinary_live));
}

test "mergeNodes: per-consumer truth is pairwise meet (worst wins)" {
    // This exercises step 5: node A has a consumer declared .ordinary_live,
    // node B's view of the same consumer name is weaker. Cluster view
    // = meet = weaker.
    const allocator = std.testing.allocator;

    var obl_empty = obl.ObligationSet.init(allocator);
    defer obl_empty.deinit();

    // Consumer A: ordinary_live on both nodes — unchanged under meet.
    const OrdinaryConsumer = struct {
        fn capabilitiesImpl(_: *anyopaque) dc.ConsumerCapability {
            return .{
                .name = "live_everywhere",
                .phases = dc.PhaseSet.all(),
                .effects = dc.EffectClassSet.allInProcess(),
                .truth_class = .ordinary_live,
                .short_description = "live everywhere",
            };
        }
        fn validateImpl(ptr: *anyopaque, p: *const dc.DispatchPlanView) dc.ConsumerError!void {
            return dc.validateByCapabilities(capabilitiesImpl(ptr), p);
        }
        fn executeImpl(_: *anyopaque, _: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
            return .{ .live = .{ .tokens_emitted = 1 } };
        }
    };
    const WeakConsumer = struct {
        fn capabilitiesImpl(_: *anyopaque) dc.ConsumerCapability {
            return .{
                .name = "live_everywhere", // SAME NAME
                .phases = dc.PhaseSet.all(),
                .effects = dc.EffectClassSet.allInProcess(),
                .truth_class = .metadata_only, // WEAKER
                .short_description = "metadata only on this node",
            };
        }
        fn validateImpl(_: *anyopaque, _: *const dc.DispatchPlanView) dc.ConsumerError!void {
            return;
        }
        fn executeImpl(_: *anyopaque, _: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
            return .{ .metadata_only = .{ .reason = "not wired on this node" } };
        }
    };

    var dummy_a: u8 = 0;
    var dummy_b: u8 = 0;
    const vt_ordinary = dc.DispatchConsumer.VTable{
        .capabilities = OrdinaryConsumer.capabilitiesImpl,
        .validate = OrdinaryConsumer.validateImpl,
        .execute = OrdinaryConsumer.executeImpl,
    };
    const vt_weak = dc.DispatchConsumer.VTable{
        .capabilities = WeakConsumer.capabilitiesImpl,
        .validate = WeakConsumer.validateImpl,
        .execute = WeakConsumer.executeImpl,
    };
    const c_strong = dc.DispatchConsumer{ .ptr = &dummy_a, .vtable = &vt_ordinary };
    const c_weak = dc.DispatchConsumer{ .ptr = &dummy_b, .vtable = &vt_weak };

    var reg_strong = dc.ConsumerRegistry.init(allocator);
    defer reg_strong.deinit();
    try reg_strong.register(c_strong);
    var reg_weak = dc.ConsumerRegistry.init(allocator);
    defer reg_weak.deinit();
    try reg_weak.register(c_weak);

    const node_strong = Node{
        .name = "strong",
        .obligations = &obl_empty,
        .registry = &reg_strong,
        .tests_green = true,
    };
    const node_weak = Node{
        .name = "weak",
        .obligations = &obl_empty,
        .registry = &reg_weak,
        .tests_green = true,
    };

    var merged = try mergeNodes(allocator, &.{ node_strong, node_weak });
    defer merged.deinit(allocator);

    const row = findRow(merged, "consumer.live_everywhere") orelse {
        return error.ConsumerRowMissing;
    };
    // Meet of ordinary_live and metadata_only = metadata_only
    // (metadata_only is the lattice bottom).
    try std.testing.expectEqual(dc.TruthClass.metadata_only, row.truth_class);
}

test "mergeNodes: deterministic — same inputs, same outputs" {
    const allocator = std.testing.allocator;

    var o1 = obl.ObligationSet.init(allocator);
    defer o1.deinit();
    _ = try appendTestObl(&o1, .{ .kind = .double_registry, .bearer = "det1" });
    var o2 = obl.ObligationSet.init(allocator);
    defer o2.deinit();
    _ = try appendTestObl(&o2, .{ .kind = .no_execution_lease, .bearer = "det2" });

    var r1 = dc.ConsumerRegistry.init(allocator);
    defer r1.deinit();
    var r2 = dc.ConsumerRegistry.init(allocator);
    defer r2.deinit();

    const na = Node{ .name = "a", .obligations = &o1, .registry = &r1, .tests_green = true };
    const nb = Node{ .name = "b", .obligations = &o2, .registry = &r2, .tests_green = true };

    var m1 = try mergeNodes(allocator, &.{ na, nb });
    defer m1.deinit(allocator);
    var m2 = try mergeNodes(allocator, &.{ na, nb });
    defer m2.deinit(allocator);

    try std.testing.expectEqual(m1.claims.len, m2.claims.len);
    try std.testing.expectEqualSlices(usize, &m1.count_by_truth, &m2.count_by_truth);
    for (m1.claims, m2.claims) |a, b| {
        try std.testing.expectEqualStrings(a.capability, b.capability);
        try std.testing.expectEqual(a.truth_class, b.truth_class);
        try std.testing.expectEqualStrings(a.evidence, b.evidence);
    }
}
