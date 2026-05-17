// evidence_obligation_adjunction.zig — evidence ⊣ obligation as a concrete
// adjunction.
//
// Contract (category-theoretic abstraction discipline, memory
// `feedback_abstraction_discipline_category_theoretic.md` §3):
//
//   The runtime maintains two dual ledgers:
//     - EvidenceArchive  : what the runtime PROVED already happened.
//     - ObligationSet    : what the runtime STILL OWES a proof for.
//
//   These are not "two lists" — they are adjoint functors on the same
//   underlying category of discharge claims. This module makes the
//   duality checkable by `expectEqual` rather than by convention:
//
//     F : Evidence → Obligation   (Free — given an evidence packet, lift
//                                  it to the MINIMAL obligation it
//                                  discharges. I.e. "this proof discharges
//                                  precisely THIS obligation, no more.")
//     G : Obligation → Evidence   (Forgetful — given an obligation, return
//                                  the minimal evidence SHAPE that would
//                                  discharge it. The forgetful direction
//                                  throws away observation-specific data
//                                  (timestamp, witness note) and retains
//                                  only the structural identity
//                                  (kind × bearer).)
//
//   Adjunction F ⊣ G means a natural bijection:
//
//     Hom_Obl(F(e), o)  ≅  Hom_Ev(e, G(o))
//
//   With unit η : id_Ev → G∘F and counit ε : F∘G → id_Obl, satisfying
//   the triangle identities:
//
//     (F ε) ∘ (η F) = id_F
//     (ε G) ∘ (G η) = id_G
//
// What this buys us (dual to observation ⊣ control):
//
//   - Discharge-side code is structurally forced to factor as
//     `freeF ∘ f_ev` where `f_ev : Ev → Ev` lives entirely in the
//     Evidence plane. Obligation-plane code cannot smuggle new
//     proof content back into Evidence because G is Forgetful.
//   - The "every discharged obligation MUST append an evidence
//     packet" invariant becomes a law (the round-trip η), not a
//     manual audit of `discharge()` call-sites.
//   - Ouroboros: forward evidence ⊢ forward obligation pairs symmetric
//     with backward (adversarial) evidence ⊢ backward obligation pairs.
//     Both instances share this same adjunction structure.
//
// Design note — inline mirror types:
//   The real `Obligation` (obligation.zig) carries 13 fields including
//   allocator-backed strings, a creation timestamp, supersede DAG
//   pointers, and AD phase — none of which are structural for the
//   adjunction. The real `EvidencePacket` (evidence_archive.zig)
//   carries a timestamp and a free-form detail string. The adjunction
//   is about the STRUCTURE of the discharge correspondence, not the
//   heavyweight runtime payloads.
//
//   Per task guidance, we define minimal mirror types (`Evidence`,
//   `Obligation`) here. The mapping to real runtime types is a
//   separate concern (the real `ObligationSet.discharge()` with a
//   `DischargeEmitter` callback is the operational form of the
//   counit ε; the `obligation_discharged` `PacketKind` addition in
//   `evidence_archive.zig` would be the operational form of F).
//
// Plane: Evidence / Obligation boundary (dual to observation ⊣ control).

const std = @import("std");

// ---------------------------------------------------------------------------
// Mirror types — minimal structural identity.
//
// Both carry a `kind` (u32 tag — matches `ObligationKind`'s tag index in
// obligation.zig, but we don't depend on it here) and a `bearer` hash
// (u64 — content hash of the bearer path/symbol slice; the adjunction
// doesn't care about the full string, only identity).
// ---------------------------------------------------------------------------

/// Evidence: a minimal proof packet. Records WHAT was accomplished and
/// carries a nonzero `proof_ts_ns` timestamp (0 = aspirational template,
/// not a real observation).
pub const Evidence = struct {
    kind: u32, // matches ObligationKind tag index
    bearer_hash: u64, // content hash of bearer slice
    proof_ts_ns: i64, // 0 means "template" (G's output), nonzero means real

    pub fn eql(a: Evidence, b: Evidence) bool {
        return a.kind == b.kind and
            a.bearer_hash == b.bearer_hash and
            a.proof_ts_ns == b.proof_ts_ns;
    }
};

/// Obligation: a minimal "what still needs proof" record. Carries the
/// same `kind × bearer` identity as the evidence that would discharge it,
/// plus a `discharged_ts_ns` that is 0 until proven.
pub const Obligation = struct {
    kind: u32,
    bearer_hash: u64,
    discharged_ts_ns: i64, // 0 means "outstanding", nonzero means discharged

    pub fn eql(a: Obligation, b: Obligation) bool {
        return a.kind == b.kind and
            a.bearer_hash == b.bearer_hash and
            a.discharged_ts_ns == b.discharged_ts_ns;
    }
};

// ---------------------------------------------------------------------------
// F : Evidence → Obligation  (Free). Given an evidence packet, produce
// the minimal obligation it discharges: same identity (kind × bearer),
// and `discharged_ts_ns = evidence.proof_ts_ns` — the obligation is
// "stamped discharged" at exactly the moment the evidence was observed.
//
// This is the *minimal* obligation a single evidence packet discharges.
// Anything stronger (say, discharging a priority-P0 obligation that
// dominates many P2 ones) requires more than this single packet.
// ---------------------------------------------------------------------------

pub fn freeF(e: Evidence) Obligation {
    return .{
        .kind = e.kind,
        .bearer_hash = e.bearer_hash,
        .discharged_ts_ns = e.proof_ts_ns,
    };
}

// ---------------------------------------------------------------------------
// G : Obligation → Evidence  (Forgetful). Given an obligation, produce
// the minimal evidence template that would discharge it: same identity,
// and `proof_ts_ns = obligation.discharged_ts_ns`. When the obligation
// is still outstanding (discharged_ts_ns == 0), G yields an aspirational
// template (proof_ts_ns == 0) — the shape of evidence we'd need, but
// not yet real.
//
// G is forgetful in the sense that a real Evidence may carry observation
// detail (e.g., a log line, a probe result, an LPI) that the Obligation
// ledger never stored. That detail is dropped by G.
// ---------------------------------------------------------------------------

pub fn forgetG(o: Obligation) Evidence {
    return .{
        .kind = o.kind,
        .bearer_hash = o.bearer_hash,
        .proof_ts_ns = o.discharged_ts_ns,
    };
}

// ---------------------------------------------------------------------------
// Unit η : id_Ev → G ∘ F.  η(e) = forgetG(freeF(e)).
// For this adjunction η is the identity on the structural core: a real
// evidence packet's identity fields survive a round-trip through the
// obligation ledger.
// ---------------------------------------------------------------------------

pub fn unit(e: Evidence) Evidence {
    return forgetG(freeF(e));
}

// ---------------------------------------------------------------------------
// Counit ε : F ∘ G → id_Obl.  ε(o) = freeF(forgetG(o)).
// An obligation, when round-tripped through its "would-be-evidence"
// template and back, equals itself. This is the structural statement
// of the discharge invariant: every discharged obligation is witnessed
// by evidence whose shape F-lifts back to exactly that obligation.
// ---------------------------------------------------------------------------

pub fn counit(o: Obligation) Obligation {
    return freeF(forgetG(o));
}

// ---------------------------------------------------------------------------
// Hom-set iso (natural bijection):
//
//   phi     : Hom_Obl(F(e), o)   → Hom_Ev(e, G(o))
//   phi⁻¹   : Hom_Ev(e, G(o))    → Hom_Obl(F(e), o)
//
// phi is definitionally `g ↦ forgetG ∘ g ∘ freeF`; its inverse is
// `h ↦ freeF ∘ h ∘ forgetG`. Exposed as `transposeObligationToEvidence`
// / `transposeEvidenceToObligation` with comptime morphism arguments so
// the synthesized fn pointer closes over the specific arrow.
// ---------------------------------------------------------------------------

/// phi: take an Obligation-side endomorphism and return the Evidence-side
/// endomorphism that corresponds to it via the adjunction.
pub fn transposeObligationToEvidence(
    comptime g_obl: *const fn (Obligation) Obligation,
) *const fn (Evidence) Evidence {
    const Glue = struct {
        fn run(e: Evidence) Evidence {
            return forgetG(g_obl(freeF(e)));
        }
    };
    return Glue.run;
}

/// phi⁻¹: take an Evidence-side endomorphism and return the Obligation-side
/// endomorphism that corresponds to it via the adjunction.
pub fn transposeEvidenceToObligation(
    comptime h_ev: *const fn (Evidence) Evidence,
) *const fn (Obligation) Obligation {
    const Glue = struct {
        fn run(o: Obligation) Obligation {
            return freeF(h_ev(forgetG(o)));
        }
    };
    return Glue.run;
}

// ---------------------------------------------------------------------------
// Tests — adjunction laws.
// ---------------------------------------------------------------------------

const sample_ev = [_]Evidence{
    .{ .kind = 0, .bearer_hash = 0, .proof_ts_ns = 0 }, // aspirational
    .{ .kind = 1, .bearer_hash = 0xdeadbeef, .proof_ts_ns = 1_000 },
    .{ .kind = 7, .bearer_hash = 0xcafef00d, .proof_ts_ns = 999_999 },
    .{ .kind = 42, .bearer_hash = 0xa5a5a5a5, .proof_ts_ns = 1 },
    .{ .kind = 100, .bearer_hash = 0, .proof_ts_ns = 1_111_111_111 },
};

const sample_obl = [_]Obligation{
    .{ .kind = 0, .bearer_hash = 0, .discharged_ts_ns = 0 }, // outstanding
    .{ .kind = 1, .bearer_hash = 0xdeadbeef, .discharged_ts_ns = 1_000 },
    .{ .kind = 7, .bearer_hash = 0xcafef00d, .discharged_ts_ns = 999_999 },
    .{ .kind = 42, .bearer_hash = 0xa5a5a5a5, .discharged_ts_ns = 1 },
};

test "unit: forgetG(freeF(e)) = e for all evidence packets" {
    for (sample_ev) |e| {
        try std.testing.expect(e.eql(unit(e)));
    }
}

test "counit: freeF(forgetG(o)) = o for all obligations" {
    for (sample_obl) |o| {
        try std.testing.expect(o.eql(counit(o)));
    }
}

test "triangle identity 1: (F ε) ∘ (η F) = id_F" {
    // For each e: ε(F(e)) must equal F(e).
    // Unwound: freeF(forgetG(freeF(e))) = freeF(e).
    for (sample_ev) |e| {
        const fe = freeF(e);
        const gfe = forgetG(fe); // G(F(e))
        const f_gfe = freeF(gfe); // F(G(F(e)))
        try std.testing.expect(fe.eql(f_gfe));
    }
}

test "triangle identity 2: (ε G) ∘ (G η) = id_G" {
    // For each o: G(ε(o)) must equal G(o).
    // Unwound: forgetG(freeF(forgetG(o))) = forgetG(o).
    for (sample_obl) |o| {
        const go = forgetG(o);
        const fgo = freeF(go); // F(G(o))
        const g_fgo = forgetG(fgo); // G(F(G(o)))
        try std.testing.expect(go.eql(g_fgo));
    }
}

test "hom-set iso: g: Obl→Obl transposed to h: Ev→Ev round-trips" {
    // Pick an obligation-side morphism: bump the bearer_hash to simulate
    // re-binding an obligation to a new bearer identity.
    const G = struct {
        fn run(o: Obligation) Obligation {
            return .{
                .kind = o.kind,
                .bearer_hash = o.bearer_hash ^ 0x1,
                .discharged_ts_ns = o.discharged_ts_ns,
            };
        }
    };

    for (sample_obl) |o| {
        // g directly
        const direct = G.run(o);

        // Transposed to evidence-side then lifted back
        const e = forgetG(o);
        const h_e = forgetG(G.run(freeF(e))); // h(e)
        const back = freeF(h_e); // g'(o)

        try std.testing.expect(direct.eql(back));
    }
}

test "evidence⊣obligation unidirectionality: round-trips are identities" {
    // Structural dual of the observation⊣control Language Functor guard:
    // no obligation-plane code can smuggle data back into evidence that
    // wasn't in the structural core — because G is Forgetful.
    // Pinned here by: G∘F = id_Ev on the structural fields.
    for (sample_ev) |e| {
        const round_trip = forgetG(freeF(e));
        try std.testing.expect(e.eql(round_trip));
    }

    // Dual: no evidence-plane fabrication can produce an obligation that
    // doesn't F-lift back to itself.
    for (sample_obl) |o| {
        try std.testing.expect(o.eql(freeF(forgetG(o))));
    }
}

test "transposeObligationToEvidence ∘ transposeEvidenceToObligation = id" {
    const G = struct {
        fn run(o: Obligation) Obligation {
            return .{
                .kind = o.kind,
                .bearer_hash = o.bearer_hash ^ 0x1,
                .discharged_ts_ns = o.discharged_ts_ns,
            };
        }
    };
    const h = comptime transposeObligationToEvidence(G.run);
    const g_back = comptime transposeEvidenceToObligation(h);
    for (sample_obl) |o| {
        try std.testing.expect(G.run(o).eql(g_back(o)));
    }
}

test "aspirational evidence ↔ outstanding obligation duality" {
    // A key operational claim: when an obligation is outstanding
    // (discharged_ts_ns == 0), its G-image is an aspirational evidence
    // template (proof_ts_ns == 0). The adjunction makes this a property,
    // not a convention.
    const outstanding: Obligation = .{
        .kind = 17,
        .bearer_hash = 0x12345,
        .discharged_ts_ns = 0,
    };
    const template = forgetG(outstanding);
    try std.testing.expectEqual(@as(i64, 0), template.proof_ts_ns);

    // And F lifts the aspirational template back to the outstanding
    // obligation (identity preservation).
    const lifted = freeF(template);
    try std.testing.expect(outstanding.eql(lifted));
}

test "discipline guard: adjunction law breakage is detectable" {
    // Sanity check: if we mutate freeF to fabricate a timestamp, the
    // round-trip fails. This confirms the adjunction's power — it is
    // not vacuous.
    const BrokenF = struct {
        fn run(e: Evidence) Obligation {
            return .{
                .kind = e.kind,
                .bearer_hash = e.bearer_hash,
                .discharged_ts_ns = 42, // invented!
            };
        }
    };
    const e: Evidence = .{ .kind = 1, .bearer_hash = 0xdeadbeef, .proof_ts_ns = 1_000 };
    const round_trip = forgetG(BrokenF.run(e));
    try std.testing.expect(!e.eql(round_trip));
}

test "duality with observation⊣control: both are adjunctions, different planes" {
    // Sanity note (documented, not executable): the observation⊣control
    // adjunction lives on the Policy/Observation plane boundary and
    // encodes the Language Functor unidirectionality. This adjunction
    // lives on the Evidence/Obligation plane boundary and encodes the
    // discharge-duality invariant. Both share identical structural
    // laws (η identity on core, ε identity on core, triangle identities),
    // which is why a single template (adjunction.zig) could be adapted
    // to a second instance with only the types changed. This is the
    // "one mathematical structure, many instances" discipline the memory
    // file feedback_abstraction_discipline_category_theoretic.md §3
    // calls out — and exactly why adjunctions buy named symmetry for
    // free.
    //
    // The executable part: we verify triangle identities hold here
    // (already done in previous tests) and that they would also hold
    // for a trivial composition F ∘ G ∘ F = F — a direct corollary.
    for (sample_ev) |e| {
        const f1 = freeF(e);
        const gf1 = forgetG(f1);
        const fgf1 = freeF(gf1);
        try std.testing.expect(f1.eql(fgf1));
    }
}
