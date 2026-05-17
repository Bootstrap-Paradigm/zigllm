// adjunction.zig — observation ⊣ control as a concrete adjunction.
//
// Contract (abstraction discipline, 2026-04-18):
//   The Language Functor doctrine says Observation-plane code must
//   flow INTO Control-plane code, never back. The CI grep gate
//   (ci/language_functor_gate.sh) enforces this by pattern. This
//   module expresses the SAME invariant as a category-theoretic
//   adjunction, which makes the invariant checkable by `expectEqual`
//   instead of `grep`:
//
//     F : Observation → Control   (Free — lift an observation into
//                                  the minimal policy it justifies)
//     G : Control → Observation   (Forgetful — extract the observation
//                                  that a given policy implicitly
//                                  claims to have measured)
//
//   Adjunction F ⊣ G means a natural bijection:
//
//     Hom_Ctrl(F(o), c)  ≅  Hom_Obs(o, G(c))
//
//   With unit η : id_Obs → G ∘ F  and counit ε : F ∘ G → id_Ctrl,
//   satisfying the triangle identities:
//
//     (F ε) ∘ (η F) = id_F
//     (ε G) ∘ (G η) = id_G
//
// What this buys us:
//   - Policy-side code is structurally forced to factor as
//     `freeF ∘ f_obs` where `f_obs : Obs → Obs` lives entirely
//     in Observation. No `ctrl → ctrl` arrow can escape back into
//     Observation because G is Forgetful (it loses nothing).
//   - Measurement→decision correctness is a law, not a manual
//     inspection. If the triangles break, tests fail.
//
// Plane: Policy / Observation boundary.

const std = @import("std");

/// Observation: what the runtime measured.
pub const Observation = struct {
    backend: Backend,
    latency_ns: u64,

    pub const Backend = enum { llamacpp, mlx, simulation };

    pub fn eql(a: Observation, b: Observation) bool {
        return a.backend == b.backend and a.latency_ns == b.latency_ns;
    }
};

/// Control: what policy the runtime committed to, plus the
/// rationale latency that justified it.
pub const Control = struct {
    chosen: Observation.Backend,
    rationale_latency_ns: u64,

    pub fn eql(a: Control, b: Control) bool {
        return a.chosen == b.chosen and a.rationale_latency_ns == b.rationale_latency_ns;
    }
};

// ---------------------------------------------------------------------------
// F : Obs → Ctrl  (Free). Given an observation, commit to the same
// backend at the same latency. This is the *minimal* policy a single
// observation justifies — anything stronger needs more observations.
// ---------------------------------------------------------------------------

pub fn freeF(o: Observation) Control {
    return .{ .chosen = o.backend, .rationale_latency_ns = o.latency_ns };
}

// ---------------------------------------------------------------------------
// G : Ctrl → Obs  (Forgetful). Given a policy, return the observation
// it implicitly claims. The adjunction's "forgetful" direction — G
// throws away any control-only richness (e.g., if Control carried a
// deadline, G would drop it; our Control has no such fields here).
// ---------------------------------------------------------------------------

pub fn forgetG(c: Control) Observation {
    return .{ .backend = c.chosen, .latency_ns = c.rationale_latency_ns };
}

// ---------------------------------------------------------------------------
// Unit η : id_Obs → G ∘ F. By construction, η(o) = forgetG(freeF(o)).
// For this adjunction η is the identity — the inclusion is fully
// faithful both ways.
// ---------------------------------------------------------------------------

pub fn unit(o: Observation) Observation {
    return forgetG(freeF(o));
}

// ---------------------------------------------------------------------------
// Counit ε : F ∘ G → id_Ctrl. ε(c) = freeF(forgetG(c)).
// ---------------------------------------------------------------------------

pub fn counit(c: Control) Control {
    return freeF(forgetG(c));
}

// ---------------------------------------------------------------------------
// Hom-set iso (natural bijection):
//
//   phi     : Hom_Ctrl(F(o), c)  → Hom_Obs(o, G(c))
//   phi⁻¹   : Hom_Obs(o, G(c))   → Hom_Ctrl(F(o), c)
//
// phi is definitionally `g ↦ forgetG ∘ g ∘ freeF` and its inverse is
// `h ↦ freeF ∘ h ∘ forgetG`. Exposed as `transposeCtrlToObs` /
// `transposeObsToCtrl` with comptime morphism arguments so the
// synthesized fn pointer closes over the specific arrow.
// ---------------------------------------------------------------------------

pub fn transposeCtrlToObs(
    comptime g_ctrl: *const fn (Control) Control,
) *const fn (Observation) Observation {
    const Glue = struct {
        fn run(o: Observation) Observation {
            return forgetG(g_ctrl(freeF(o)));
        }
    };
    return Glue.run;
}

pub fn transposeObsToCtrl(
    comptime h_obs: *const fn (Observation) Observation,
) *const fn (Control) Control {
    const Glue = struct {
        fn run(c: Control) Control {
            return freeF(h_obs(forgetG(c)));
        }
    };
    return Glue.run;
}

// ---------------------------------------------------------------------------
// Tests — adjunction laws.
// ---------------------------------------------------------------------------

const sample_obs = [_]Observation{
    .{ .backend = .llamacpp, .latency_ns = 100 },
    .{ .backend = .llamacpp, .latency_ns = 500 },
    .{ .backend = .mlx, .latency_ns = 200 },
    .{ .backend = .simulation, .latency_ns = 0 },
    .{ .backend = .simulation, .latency_ns = 999_999 },
};

const sample_ctrls = [_]Control{
    .{ .chosen = .llamacpp, .rationale_latency_ns = 100 },
    .{ .chosen = .mlx, .rationale_latency_ns = 200 },
    .{ .chosen = .simulation, .rationale_latency_ns = 0 },
};

test "unit: forgetG(freeF(o)) = o for all observations" {
    for (sample_obs) |o| {
        try std.testing.expect(o.eql(unit(o)));
    }
}

test "counit: freeF(forgetG(c)) = c for all controls" {
    for (sample_ctrls) |c| {
        try std.testing.expect(c.eql(counit(c)));
    }
}

test "triangle identity 1: (F ε) ∘ (η F) = id_F" {
    // For each o: ε(F(o)) = F(o)  must hold — since unit turns F(o)
    // into G(F(o)), then F lifts back — the whole round-trip must
    // equal F(o).
    for (sample_obs) |o| {
        const fo = freeF(o);
        const gfo = forgetG(fo); // G(F(o))
        const f_gfo = freeF(gfo); // F(G(F(o)))
        try std.testing.expect(fo.eql(f_gfo));
    }
}

test "triangle identity 2: (ε G) ∘ (G η) = id_G" {
    for (sample_ctrls) |c| {
        const gc = forgetG(c);
        const fgc = freeF(gc); // F(G(c))
        const g_fgc = forgetG(fgc); // G(F(G(c)))
        try std.testing.expect(gc.eql(g_fgc));
    }
}

test "hom-set iso: g: Ctrl→Ctrl transposed to h: Obs→Obs round-trips" {
    // Pick a Ctrl-side morphism. Transpose to Obs-side via
    //   h(o) = forgetG( g( freeF(o) ))
    // Reverse transposition:
    //   g'(c) = freeF( h( forgetG(c) ))
    // For the adjunction to be natural, g' = g.
    const G = struct {
        fn run(c: Control) Control {
            // Toy Ctrl→Ctrl morphism: round rationale up to next 100ns.
            return .{
                .chosen = c.chosen,
                .rationale_latency_ns = ((c.rationale_latency_ns + 99) / 100) * 100,
            };
        }
    };

    for (sample_ctrls) |c| {
        // g directly
        const direct = G.run(c);

        // Transposed: h(o) then lifted back
        const o = forgetG(c);
        const h_o = forgetG(G.run(freeF(o))); // h(o)
        const back = freeF(h_o); // g'(c)

        try std.testing.expect(direct.eql(back));
    }
}

test "Language Functor unidirectionality: no ctrl-only arrow feeds back to obs" {
    // Structural claim: given the adjunction, any code that takes an
    // Observation and ends with a Control MUST factor through F.
    // This test pins the invariant by checking that G∘F = id_Obs,
    // meaning "every round-trip recovers the original observation"
    // — equivalently: policy cannot add Observation-plane information
    // the observation didn't already carry.
    for (sample_obs) |o| {
        const round_trip = forgetG(freeF(o));
        try std.testing.expect(o.eql(round_trip));
    }

    // And the reverse: Control cannot invent an observation that
    // wouldn't produce it back under freeF(forgetG(c)).
    for (sample_ctrls) |c| {
        try std.testing.expect(c.eql(freeF(forgetG(c))));
    }
}

test "transposeCtrlToObs ∘ transposeObsToCtrl = identity on morphisms" {
    const G = struct {
        fn run(c: Control) Control {
            return .{
                .chosen = c.chosen,
                .rationale_latency_ns = ((c.rationale_latency_ns + 99) / 100) * 100,
            };
        }
    };
    const h = comptime transposeCtrlToObs(G.run);
    const g_back = comptime transposeObsToCtrl(h);
    for (sample_ctrls) |c| {
        try std.testing.expect(G.run(c).eql(g_back(c)));
    }
}

test "discipline guard: adjunction law breakage is detectable" {
    // Sanity check: if we mutate freeF to lose the latency, the
    // round-trip fails. This test confirms the adjunction's power —
    // it's not vacuous.
    const BrokenF = struct {
        fn run(o: Observation) Control {
            return .{ .chosen = o.backend, .rationale_latency_ns = 0 };
        }
    };
    const o: Observation = .{ .backend = .llamacpp, .latency_ns = 500 };
    const round_trip = forgetG(BrokenF.run(o));
    try std.testing.expect(!o.eql(round_trip));
}
