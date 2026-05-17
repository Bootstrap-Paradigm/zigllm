// truth_lattice.zig — TruthClass as a bounded lattice.
//
// Contract (abstraction discipline, 2026-04-18):
//   TruthClass was an enum — operations on it (downgrade when
//   obligations outstanding, upgrade when evidence arrives) were
//   implicit / ad-hoc. Making TruthClass a bounded lattice gives us
//   `meet` (conservative merge: "the worse of two") and `join`
//   (optimistic merge: "the better of two"), both governed by law:
//
//     idempotent:     a ⊓ a = a               ;  a ⊔ a = a
//     commutative:    a ⊓ b = b ⊓ a           ;  a ⊔ b = b ⊔ a
//     associative:    (a ⊓ b) ⊓ c = a ⊓ (b ⊓ c) ; same for join
//     absorption:     a ⊓ (a ⊔ b) = a        ;  a ⊔ (a ⊓ b) = a
//     bounds:         ⊥ = metadata_only       ;  ⊤ = ordinary_live
//
// Partial order (bottom to top, tightest → loosest proof):
//
//     metadata_only  ⊑  declared_w_obligations
//                    ⊑  {deduced, measured}   (incomparable peers)
//                    ⊑  ordinary_live
//
//   deduced and measured are incomparable — one is math-proof only,
//   the other is benchmark-proof only. meet = declared_w_obligations
//   (least upper bound when conflicting); join = ordinary_live
//   (both proofs available = live path).
//
// Why this matters:
//   - SupportMatrix derive() used `if blocker then downgrade else
//     upgrade` — manual. Now it's `baseline ⊓ evidence.meet_over_all`.
//   - Distributed SupportMatrix merge across nodes is free: pairwise
//     ⊓ across all claims.
//   - Upgrades are type-level safe: you can never "upgrade" from
//     ordinary_live (already top); trying produces ordinary_live.
//
// Plane: Policy. Pure — no side effects.

const std = @import("std");
const dc = @import("dispatch_consumer.zig");

/// Re-export the authoritative TruthClass from dispatch_consumer so
/// every module operates on exactly one enum. This is the enum used
/// by ConsumerCapability + SupportMatrix.
pub const TruthClass = dc.TruthClass;

/// Partial-order test: does `a` ⊑ `b`? Reflexive, transitive,
/// antisymmetric. Accounts for the deduced/measured incomparable
/// pair.
pub fn lte(a: TruthClass, b: TruthClass) bool {
    if (a == b) return true;
    // ordinary_live is top — everything ⊑ ordinary_live.
    if (b == .ordinary_live) return true;
    // metadata_only is bottom — metadata_only ⊑ everything.
    if (a == .metadata_only) return true;
    // deduced and measured are incomparable peers (neither ⊑ other).
    if ((a == .deduced and b == .measured) or
        (a == .measured and b == .deduced))
    {
        return false;
    }
    // declared_w_obligations ⊑ deduced, measured, ordinary_live.
    if (a == .declared_with_obligations) {
        return b == .deduced or b == .measured or b == .ordinary_live;
    }
    // deduced / measured each ⊑ ordinary_live (covered by b==ordinary_live).
    return false;
}

/// Meet: greatest lower bound — the **conservative** merge.
/// Use when combining "I claim X" + "evidence Y" → the worse wins
/// (claim downgrades if evidence is weak; evidence stays if claim
/// is strong).
pub fn meet(a: TruthClass, b: TruthClass) TruthClass {
    if (a == b) return a;
    if (lte(a, b)) return a;
    if (lte(b, a)) return b;
    // Incomparable: deduced × measured → declared_with_obligations
    // (they disagree on what kind of proof is present, so neither
    // is authoritative; fall back to the "both are claims" class).
    return .declared_with_obligations;
}

/// Join: least upper bound — the **optimistic** merge. Use when
/// "multiple independent proofs" exist — take the best.
pub fn join(a: TruthClass, b: TruthClass) TruthClass {
    if (a == b) return a;
    if (lte(a, b)) return b;
    if (lte(b, a)) return a;
    // Incomparable: deduced × measured → ordinary_live (both proofs
    // available = we have math AND bench; that's the live path).
    return .ordinary_live;
}

/// Bottom element.
pub fn bot() TruthClass {
    return .metadata_only;
}

/// Top element.
pub fn top() TruthClass {
    return .ordinary_live;
}

// ---------------------------------------------------------------------------
// Convenience: downgrade-by-blockers. Implements the rule used by
// SupportMatrix today: if any blocker obligation is outstanding, the
// truth class goes down to declared_w_obligations (unless it was
// already weaker).
// ---------------------------------------------------------------------------

pub fn downgradeIfBlocked(claim: TruthClass, blocked: bool) TruthClass {
    if (!blocked) return claim;
    return meet(claim, .declared_with_obligations);
}

// ---------------------------------------------------------------------------
// Tests — lattice laws + downgrade rule.
// ---------------------------------------------------------------------------

const all_classes = [_]TruthClass{
    .metadata_only,
    .declared_with_obligations,
    .deduced,
    .measured,
    .ordinary_live,
};

test "lte: reflexive" {
    for (all_classes) |a| {
        try std.testing.expect(lte(a, a));
    }
}

test "lte: antisymmetric" {
    for (all_classes) |a| {
        for (all_classes) |b| {
            if (lte(a, b) and lte(b, a)) {
                try std.testing.expectEqual(a, b);
            }
        }
    }
}

test "lte: transitive" {
    for (all_classes) |a| {
        for (all_classes) |b| {
            for (all_classes) |cc| {
                if (lte(a, b) and lte(b, cc)) {
                    try std.testing.expect(lte(a, cc));
                }
            }
        }
    }
}

test "meet: idempotent" {
    for (all_classes) |a| {
        try std.testing.expectEqual(a, meet(a, a));
    }
}

test "meet: commutative" {
    for (all_classes) |a| {
        for (all_classes) |b| {
            try std.testing.expectEqual(meet(a, b), meet(b, a));
        }
    }
}

test "meet: associative" {
    for (all_classes) |a| {
        for (all_classes) |b| {
            for (all_classes) |cc| {
                try std.testing.expectEqual(meet(meet(a, b), cc), meet(a, meet(b, cc)));
            }
        }
    }
}

test "meet: lower bound" {
    for (all_classes) |a| {
        for (all_classes) |b| {
            const m = meet(a, b);
            try std.testing.expect(lte(m, a));
            try std.testing.expect(lte(m, b));
        }
    }
}

test "join: idempotent + commutative + associative + upper bound" {
    for (all_classes) |a| {
        try std.testing.expectEqual(a, join(a, a));
        for (all_classes) |b| {
            try std.testing.expectEqual(join(a, b), join(b, a));
            const j = join(a, b);
            try std.testing.expect(lte(a, j));
            try std.testing.expect(lte(b, j));
            for (all_classes) |cc| {
                try std.testing.expectEqual(join(join(a, b), cc), join(a, join(b, cc)));
            }
        }
    }
}

test "absorption: a ⊓ (a ⊔ b) = a" {
    for (all_classes) |a| {
        for (all_classes) |b| {
            try std.testing.expectEqual(a, meet(a, join(a, b)));
            try std.testing.expectEqual(a, join(a, meet(a, b)));
        }
    }
}

test "bounds: bot ⊑ x ⊑ top" {
    for (all_classes) |a| {
        try std.testing.expect(lte(bot(), a));
        try std.testing.expect(lte(a, top()));
    }
}

test "deduced and measured are incomparable peers" {
    try std.testing.expect(!lte(.deduced, .measured));
    try std.testing.expect(!lte(.measured, .deduced));
    // meet → declared_w_obligations (fallback below both)
    try std.testing.expectEqual(TruthClass.declared_with_obligations, meet(.deduced, .measured));
    try std.testing.expectEqual(TruthClass.declared_with_obligations, meet(.measured, .deduced));
    // join → ordinary_live (both proofs = live)
    try std.testing.expectEqual(TruthClass.ordinary_live, join(.deduced, .measured));
    try std.testing.expectEqual(TruthClass.ordinary_live, join(.measured, .deduced));
}

test "downgradeIfBlocked: blocker demotes to declared_w_obligations" {
    try std.testing.expectEqual(
        TruthClass.declared_with_obligations,
        downgradeIfBlocked(.ordinary_live, true),
    );
    try std.testing.expectEqual(
        TruthClass.declared_with_obligations,
        downgradeIfBlocked(.deduced, true),
    );
    // Already weaker: stay put.
    try std.testing.expectEqual(
        TruthClass.metadata_only,
        downgradeIfBlocked(.metadata_only, true),
    );
    // No blocker: unchanged.
    try std.testing.expectEqual(
        TruthClass.ordinary_live,
        downgradeIfBlocked(.ordinary_live, false),
    );
}

test "distributed merge pattern: multi-node union of claims" {
    // Three "nodes" each with an opinion on a shared capability.
    const node_a: TruthClass = .measured;
    const node_b: TruthClass = .deduced;
    const node_c: TruthClass = .declared_with_obligations;

    // Pairwise meet (consensus = worst).
    const consensus = meet(meet(node_a, node_b), node_c);
    try std.testing.expectEqual(TruthClass.declared_with_obligations, consensus);

    // Pairwise join (best-available).
    const best = join(join(node_a, node_b), node_c);
    try std.testing.expectEqual(TruthClass.ordinary_live, best);
}
