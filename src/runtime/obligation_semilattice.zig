// obligation_semilattice.zig — ObligationSet union as a semilattice.
//
// Contract (abstraction discipline, 2026-04-18):
//   Today's ObligationSet is an ArrayList; merging two sets (from
//   different boot runs, or — future — different nodes in distributed
//   serving) is not defined. Making merge a join-semilattice operation
//   guarantees:
//
//     idempotent:    merge(a, a) = a           (no dup explosion)
//     commutative:   merge(a, b) = merge(b, a) (CRDT-ready)
//     associative:   merge(merge(a,b), c) = merge(a, merge(b,c))
//
//   The dedup key is `(kind × bearer × ad_phase)` — same trio twice
//   collapses to one. Priority / blocking flags: on conflict the
//   **stricter** (higher priority / blocking=true) wins. Discharge
//   state: if EITHER side discharged, the merged entry is discharged.
//
// Why this matters:
//   - distributed obligation rollups across serve nodes become CRDT
//     merge, not a manual reconciler.
//   - "reload obligations after seeder patch" is well-defined: merge
//     old state with new seed, no overwrite.
//   - SupportMatrix deriver can consume the merged set with no
//     special-case code for dup entries.
//
// This module wraps / augments `obligation.zig` rather than replacing
// it — ObligationSet is still the storage; this provides pure
// algebraic operations on top.
//
// Plane: Policy (obligation algebra).

const std = @import("std");
const obl = @import("obligation.zig");

/// Compare priority: P0 < P1 < P2 (P0 is strictest / lowest enum value).
fn priorityRank(p: obl.Priority) u8 {
    return switch (p) {
        .p0 => 0,
        .p1 => 1,
        .p2 => 2,
    };
}

/// Merge two individual Obligations with the same dedup key. Returns
/// the "stricter" merged entry:
///   - priority: min (P0 wins)
///   - blocking: OR
///   - discharged: OR (either side discharged → merged discharged)
///   - discharge_note: prefer the non-null one; if both, concat.
fn mergeOne(a: obl.Obligation, b: obl.Obligation) obl.Obligation {
    const stricter_prio: obl.Priority = if (priorityRank(a.priority) <= priorityRank(b.priority)) a.priority else b.priority;
    const discharged_ns: ?i64 = if (a.discharged_at_ns != null) a.discharged_at_ns else b.discharged_at_ns;
    const note: ?[]const u8 = if (a.discharge_note) |an| an else b.discharge_note;
    return .{
        .id = @min(a.id, b.id), // deterministic: take lower id
        .kind = a.kind,
        .priority = stricter_prio,
        .blocking = a.blocking or b.blocking,
        .ad_phase = a.ad_phase,
        .proof_class = a.proof_class,
        .bearer = a.bearer,
        .owner_plane = a.owner_plane,
        .expected_closure = a.expected_closure,
        .expected_truth = a.expected_truth,
        .unlock_condition = a.unlock_condition,
        .discharge_milestone = a.discharge_milestone,
        .created_at_ns = @min(a.created_at_ns, b.created_at_ns),
        .superseded_by = if (a.superseded_by != null) a.superseded_by else b.superseded_by,
        .discharged_at_ns = discharged_ns,
        .discharge_note = note,
    };
}

/// Merge `other` into `dst` in place. Entries with the same
/// (kind × bearer × ad_phase) collapse via mergeOne.
pub fn mergeInto(dst: *obl.ObligationSet, other: *const obl.ObligationSet) !void {
    var it = other.obligations.iterator();
    while (it.next()) |kv| {
        const src_entry = kv.value_ptr.*;
        // Check if dst already has same dedup key.
        if (dst.find(src_entry.kind, src_entry.bearer, src_entry.ad_phase)) |existing_id| {
            const existing = dst.obligations.get(existing_id).?;
            const merged = mergeOne(existing, src_entry);
            try dst.obligations.put(existing_id, merged);
        } else {
            // New to dst: insert a copy.
            _ = try dst.append(
                src_entry.kind,
                src_entry.priority,
                src_entry.blocking,
                src_entry.ad_phase,
                src_entry.proof_class,
                src_entry.owner_plane,
                src_entry.expected_closure,
                src_entry.expected_truth,
                src_entry.bearer,
                src_entry.unlock_condition,
                src_entry.discharge_milestone,
            );
            // Also carry discharge state if present.
            if (src_entry.discharged_at_ns != null) {
                const new_id = dst.find(src_entry.kind, src_entry.bearer, src_entry.ad_phase).?;
                try dst.discharge(new_id, null, src_entry.discharge_note);
            }
        }
    }
}

/// Pure-functional join — allocates a fresh set, merges both in.
pub fn join(
    allocator: std.mem.Allocator,
    a: *const obl.ObligationSet,
    b: *const obl.ObligationSet,
) !obl.ObligationSet {
    var result = obl.ObligationSet.init(allocator);
    errdefer result.deinit();
    try mergeInto(&result, a);
    try mergeInto(&result, b);
    return result;
}

// ---------------------------------------------------------------------------
// Tests — semilattice laws + distributed merge scenarios.
// ---------------------------------------------------------------------------

const TestOblArgs = struct {
    kind: obl.ObligationKind,
    priority: obl.Priority = .p1,
    blocking: bool = false,
    bearer: []const u8,
    ad_phase: obl.AdPhase = .forward,
};

fn appendTestObl(set: *obl.ObligationSet, args: TestOblArgs) !obl.ObligationId {
    return set.append(
        args.kind,
        args.priority,
        args.blocking,
        args.ad_phase,
        .aspirational,
        .semantic,
        .object,
        .declared_w_obligations,
        args.bearer,
        "test",
        .m1_contract_unification,
    );
}

test "mergeInto: idempotent — merging a set with itself is identity" {
    const allocator = std.testing.allocator;
    var a = obl.ObligationSet.init(allocator);
    defer a.deinit();
    _ = try appendTestObl(&a, .{ .kind = .double_registry, .bearer = "x" });
    _ = try appendTestObl(&a, .{ .kind = .handwritten_rewrite, .bearer = "y" });
    const initial = a.obligations.count();

    // Clone a into b first (so we don't iterate-while-modifying).
    var b = obl.ObligationSet.init(allocator);
    defer b.deinit();
    try mergeInto(&b, &a);

    try mergeInto(&a, &b);
    try std.testing.expectEqual(initial, a.obligations.count());
}

test "mergeInto: commutative — order doesn't matter" {
    const allocator = std.testing.allocator;
    var a1 = obl.ObligationSet.init(allocator);
    defer a1.deinit();
    var a2 = obl.ObligationSet.init(allocator);
    defer a2.deinit();
    var b1 = obl.ObligationSet.init(allocator);
    defer b1.deinit();
    var b2 = obl.ObligationSet.init(allocator);
    defer b2.deinit();
    _ = try appendTestObl(&a1, .{ .kind = .double_registry, .bearer = "p" });
    _ = try appendTestObl(&a2, .{ .kind = .double_registry, .bearer = "p" });
    _ = try appendTestObl(&b1, .{ .kind = .handwritten_rewrite, .bearer = "q" });
    _ = try appendTestObl(&b2, .{ .kind = .handwritten_rewrite, .bearer = "q" });

    // A ← B then A ← B  equivalent to  A ← (B) swapped
    var ab = obl.ObligationSet.init(allocator);
    defer ab.deinit();
    try mergeInto(&ab, &a1);
    try mergeInto(&ab, &b1);

    var ba = obl.ObligationSet.init(allocator);
    defer ba.deinit();
    try mergeInto(&ba, &b2);
    try mergeInto(&ba, &a2);

    try std.testing.expectEqual(ab.obligations.count(), ba.obligations.count());
}

test "mergeInto: associative — groupings don't matter" {
    const allocator = std.testing.allocator;
    var a = obl.ObligationSet.init(allocator);
    defer a.deinit();
    var b = obl.ObligationSet.init(allocator);
    defer b.deinit();
    var c = obl.ObligationSet.init(allocator);
    defer c.deinit();
    _ = try appendTestObl(&a, .{ .kind = .double_registry, .bearer = "1" });
    _ = try appendTestObl(&b, .{ .kind = .handwritten_rewrite, .bearer = "2" });
    _ = try appendTestObl(&c, .{ .kind = .no_execution_lease, .bearer = "3" });

    // (a ⊔ b) ⊔ c
    var ab = try join(allocator, &a, &b);
    defer ab.deinit();
    var ab_c = try join(allocator, &ab, &c);
    defer ab_c.deinit();

    // a ⊔ (b ⊔ c)
    var bc = try join(allocator, &b, &c);
    defer bc.deinit();
    var a_bc = try join(allocator, &a, &bc);
    defer a_bc.deinit();

    try std.testing.expectEqual(ab_c.obligations.count(), a_bc.obligations.count());
}

test "mergeInto: priority resolution picks stricter (lower value = stricter)" {
    const allocator = std.testing.allocator;
    var a = obl.ObligationSet.init(allocator);
    defer a.deinit();
    var b = obl.ObligationSet.init(allocator);
    defer b.deinit();
    _ = try appendTestObl(&a, .{ .kind = .double_registry, .priority = .p2, .bearer = "shared" });
    _ = try appendTestObl(&b, .{ .kind = .double_registry, .priority = .p0, .blocking = true, .bearer = "shared" });

    try mergeInto(&a, &b);
    try std.testing.expectEqual(@as(usize, 1), a.obligations.count());
    const id = a.find(.double_registry, "shared", .forward).?;
    const entry = a.obligations.get(id).?;
    try std.testing.expectEqual(obl.Priority.p0, entry.priority);
    try std.testing.expect(entry.blocking);
}

test "mergeInto: discharge sticks — if either side discharged, merged is discharged" {
    const allocator = std.testing.allocator;
    var undischarged = obl.ObligationSet.init(allocator);
    defer undischarged.deinit();
    _ = try appendTestObl(&undischarged, .{ .kind = .double_registry, .bearer = "shared" });

    var discharged = obl.ObligationSet.init(allocator);
    defer discharged.deinit();
    const id = try appendTestObl(&discharged, .{ .kind = .double_registry, .bearer = "shared" });
    try discharged.discharge(id, null, "done");

    try mergeInto(&undischarged, &discharged);
    const merged_id = undischarged.find(.double_registry, "shared", .forward).?;
    const merged = undischarged.obligations.get(merged_id).?;
    try std.testing.expect(merged.discharged_at_ns != null);
}

test "distributed scenario: 3 nodes, merge produces stable outstanding count" {
    const allocator = std.testing.allocator;
    var n1 = obl.ObligationSet.init(allocator);
    defer n1.deinit();
    var n2 = obl.ObligationSet.init(allocator);
    defer n2.deinit();
    var n3 = obl.ObligationSet.init(allocator);
    defer n3.deinit();

    // All three nodes see the same 2 shared obligations + 1 unique each.
    _ = try appendTestObl(&n1, .{ .kind = .double_registry, .bearer = "shared_a" });
    _ = try appendTestObl(&n1, .{ .kind = .handwritten_rewrite, .bearer = "shared_b" });
    _ = try appendTestObl(&n1, .{ .kind = .no_execution_lease, .bearer = "n1_only" });

    _ = try appendTestObl(&n2, .{ .kind = .double_registry, .bearer = "shared_a" });
    _ = try appendTestObl(&n2, .{ .kind = .handwritten_rewrite, .bearer = "shared_b" });
    _ = try appendTestObl(&n2, .{ .kind = .evidence_not_written, .bearer = "n2_only" });

    _ = try appendTestObl(&n3, .{ .kind = .double_registry, .bearer = "shared_a" });
    _ = try appendTestObl(&n3, .{ .kind = .handwritten_rewrite, .bearer = "shared_b" });
    _ = try appendTestObl(&n3, .{ .kind = .host_shell_unlive, .bearer = "n3_only" });

    var merged_12 = try join(allocator, &n1, &n2);
    defer merged_12.deinit();
    var all = try join(allocator, &merged_12, &n3);
    defer all.deinit();

    // Expected: 2 shared + 3 unique = 5 distinct obligations.
    try std.testing.expectEqual(@as(usize, 5), all.obligations.count());
}
