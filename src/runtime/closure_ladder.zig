// closure_ladder.zig — ClosureLevel as a bounded poset with join/meet.
//
// Contract (abstraction discipline, 2026-04-18):
//   obligation.ClosureLevel is an enum whose implicit ordering is the
//   canonical "closure depth" — from `absent` (nothing exists yet) all
//   the way up to `runtime` (live in the serve path). Today the enum
//   is used in match/switch and comparison is implicit; upgrade /
//   downgrade decisions are hand-coded if/else.
//
//   This module gives the enum an explicit partial order + lattice
//   operations (`lte`, `meet`, `join`) so:
//
//     - "A request can progress from path closure to runtime closure"
//       becomes `join(current, runtime)` = runtime.
//     - "A regression knocks an artifact back to object closure"
//       becomes `meet(current, object)`.
//     - Multi-node / multi-phase claims merge by pairwise `meet`
//       (conservative) or `join` (optimistic), CRDT-style.
//
// Partial order (linear chain — ClosureLevel is totally ordered here):
//
//     absent ⊑ stub ⊑ path ⊑ object ⊑ artifact ⊑ runner_ticket ⊑ runtime
//
//   Note: `absent` and `stub` at the bottom mean "not-yet-existing";
//   the real compilation ladder starts at `path`.
//
// Laws verified by property tests:
//     reflexive:       x ⊑ x
//     antisymmetric:   x ⊑ y ∧ y ⊑ x ⇒ x = y
//     transitive:      x ⊑ y ∧ y ⊑ z ⇒ x ⊑ z
//     meet idempotent/commutative/associative/lower-bound
//     join idempotent/commutative/associative/upper-bound
//     absorption:      x ⊓ (x ⊔ y) = x ; x ⊔ (x ⊓ y) = x
//     bounds:          bot = absent ; top = runtime
//
// Plane: Policy (closure-ladder algebra).

const std = @import("std");
const obl = @import("obligation.zig");

/// Re-export the authoritative ClosureLevel from obligation.zig.
pub const ClosureLevel = obl.ClosureLevel;

/// Depth index: 0 = bottom, 6 = top. Used by lte/meet/join.
/// The mapping is intentional, not the enum's `@intFromEnum` value —
/// the declaration order in obligation.zig places `stub`/`absent` at
/// the END, but the poset puts them at the bottom.
fn rank(c: ClosureLevel) u8 {
    return switch (c) {
        .absent => 0,
        .stub => 1,
        .path => 2,
        .object => 3,
        .artifact => 4,
        .runner_ticket => 5,
        .runtime => 6,
    };
}

/// Partial-order test: does `a` ⊑ `b`?
pub fn lte(a: ClosureLevel, b: ClosureLevel) bool {
    return rank(a) <= rank(b);
}

/// Meet: greatest lower bound — the conservative merge (worst wins).
pub fn meet(a: ClosureLevel, b: ClosureLevel) ClosureLevel {
    return if (rank(a) <= rank(b)) a else b;
}

/// Join: least upper bound — the optimistic merge (best wins).
pub fn join(a: ClosureLevel, b: ClosureLevel) ClosureLevel {
    return if (rank(a) >= rank(b)) a else b;
}

/// Bottom element.
pub fn bot() ClosureLevel {
    return .absent;
}

/// Top element.
pub fn top() ClosureLevel {
    return .runtime;
}

/// Canonical progression: given a current level and a "successful
/// step" (e.g., "we compiled an artifact"), return the joined level.
/// Same as `join`, but documents intent at the call site.
pub fn progressWith(current: ClosureLevel, achieved: ClosureLevel) ClosureLevel {
    return join(current, achieved);
}

/// Canonical regression: given a current level and a "failed step"
/// (e.g., "artifact compile broke"), return the meet — never
/// downgrade below the new observation.
pub fn regressTo(current: ClosureLevel, observed: ClosureLevel) ClosureLevel {
    return meet(current, observed);
}

// ---------------------------------------------------------------------------
// Tests — poset laws + semantics.
// ---------------------------------------------------------------------------

const all_levels = [_]ClosureLevel{
    .absent, .stub, .path, .object, .artifact, .runner_ticket, .runtime,
};

test "poset: reflexive" {
    for (all_levels) |a| try std.testing.expect(lte(a, a));
}

test "poset: antisymmetric" {
    for (all_levels) |a| {
        for (all_levels) |b| {
            if (lte(a, b) and lte(b, a)) {
                try std.testing.expectEqual(a, b);
            }
        }
    }
}

test "poset: transitive" {
    for (all_levels) |a| {
        for (all_levels) |b| {
            for (all_levels) |cc| {
                if (lte(a, b) and lte(b, cc)) {
                    try std.testing.expect(lte(a, cc));
                }
            }
        }
    }
}

test "poset: total order — every pair comparable" {
    // This enum is actually a chain, not a real poset with incomparable
    // elements. The test below pins that assumption explicitly.
    for (all_levels) |a| {
        for (all_levels) |b| {
            try std.testing.expect(lte(a, b) or lte(b, a));
        }
    }
}

test "meet: idempotent, commutative, associative, lower bound" {
    for (all_levels) |a| {
        try std.testing.expectEqual(a, meet(a, a));
        for (all_levels) |b| {
            try std.testing.expectEqual(meet(a, b), meet(b, a));
            const m = meet(a, b);
            try std.testing.expect(lte(m, a));
            try std.testing.expect(lte(m, b));
            for (all_levels) |cc| {
                try std.testing.expectEqual(meet(meet(a, b), cc), meet(a, meet(b, cc)));
            }
        }
    }
}

test "join: idempotent, commutative, associative, upper bound" {
    for (all_levels) |a| {
        try std.testing.expectEqual(a, join(a, a));
        for (all_levels) |b| {
            try std.testing.expectEqual(join(a, b), join(b, a));
            const j = join(a, b);
            try std.testing.expect(lte(a, j));
            try std.testing.expect(lte(b, j));
            for (all_levels) |cc| {
                try std.testing.expectEqual(join(join(a, b), cc), join(a, join(b, cc)));
            }
        }
    }
}

test "absorption: a ⊓ (a ⊔ b) = a ; a ⊔ (a ⊓ b) = a" {
    for (all_levels) |a| {
        for (all_levels) |b| {
            try std.testing.expectEqual(a, meet(a, join(a, b)));
            try std.testing.expectEqual(a, join(a, meet(a, b)));
        }
    }
}

test "bounds: bot ⊑ x ⊑ top" {
    for (all_levels) |a| {
        try std.testing.expect(lte(bot(), a));
        try std.testing.expect(lte(a, top()));
    }
}

test "progressWith / regressTo map to join / meet with intent labels" {
    try std.testing.expectEqual(ClosureLevel.artifact, progressWith(.path, .artifact));
    try std.testing.expectEqual(ClosureLevel.object, regressTo(.artifact, .object));
    // progressWith never downgrades.
    try std.testing.expectEqual(ClosureLevel.runtime, progressWith(.runtime, .path));
    // regressTo never upgrades.
    try std.testing.expectEqual(ClosureLevel.path, regressTo(.path, .runtime));
}

test "distributed scenario: 3 nodes' closure claims merge conservatively" {
    const node_a: ClosureLevel = .runtime;
    const node_b: ClosureLevel = .artifact;
    const node_c: ClosureLevel = .object;

    // Consensus = worst (cluster can only claim what every node has).
    const consensus = meet(meet(node_a, node_b), node_c);
    try std.testing.expectEqual(ClosureLevel.object, consensus);

    // Best-available = top of the three.
    const best = join(join(node_a, node_b), node_c);
    try std.testing.expectEqual(ClosureLevel.runtime, best);
}
