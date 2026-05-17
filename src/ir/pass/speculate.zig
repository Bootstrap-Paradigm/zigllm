// speculate.zig — Graph duplication for speculative decoding.
//
// σ_s: Gr → Gr × Gr  (comonoid on Gr).
//   σ_plain(M)        = (M, ∅)              — no draft
//   σ_grammar(M)      = (M, FSM_grammar)    — zero-cost, in logits sampler, no compile
//   σ_pld(M)          = (M, NGram)          — zero-cost, prompt lookup, no compile
//   σ_eagle(M)        = (M, LightHead(M))   — shares target hidden state
//   σ_external(M, D)  = (M, D)              — independent draft (may have different mesh)
//   σ_portfolio(M, …) = (M, {D_1, …, D_k})  — bandit over drafts at runtime
//
// This pass models the compile-time side: it returns a DraftPlan describing
// what companion graph (if any) is compiled alongside the target. Runtime
// bandit selection (`src/spec/selector.zig`) picks tier per step.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const mesh_mod = @import("../mesh.zig");

pub const SpecStrategy = enum {
    none,
    grammar_jump, // FSM applied in logits layer, no draft graph
    pld, // prompt lookup n-gram, no draft graph
    eagle, // light head on target's last hidden state
    external_draft, // separate draft model (e.g., Qwen2.5-0.5B as draft for 7B)
    portfolio, // ensemble of several of the above; runtime selector picks
};

pub const DraftPlan = struct {
    strategy: SpecStrategy,
    draft_graph: ?*graph_mod.Graph = null,
    draft_mesh: mesh_mod.Mesh = .{},
    /// Tokens per step the draft proposes (verified in parallel by target).
    proposal_length: u8 = 0,
    /// Whether target can run N proposed tokens in parallel (requires tree-attn
    /// or block-parallel kernel). Always true for grammar_jump/pld since they
    /// don't change target's compute shape.
    target_runs_parallel_verify: bool = true,

    pub fn requiresCompanion(self: DraftPlan) bool {
        return switch (self.strategy) {
            .none, .grammar_jump, .pld => false,
            .eagle, .external_draft, .portfolio => true,
        };
    }
};

pub fn plain() DraftPlan {
    return .{ .strategy = .none };
}

pub fn grammarJump() DraftPlan {
    return .{ .strategy = .grammar_jump, .proposal_length = 16 };
}

pub fn pld(lookup_window: u8) DraftPlan {
    return .{ .strategy = .pld, .proposal_length = lookup_window };
}

pub fn eagle(draft_head_layers: u8) DraftPlan {
    _ = draft_head_layers;
    return .{ .strategy = .eagle, .proposal_length = 4 };
}

/// External draft: user provides a separate draft Graph; we record its mesh
/// (draft_mesh.tp MAY be < target_mesh.tp for draft-on-subset strategy).
pub fn externalDraft(draft: *graph_mod.Graph, draft_mesh: mesh_mod.Mesh) DraftPlan {
    return .{
        .strategy = .external_draft,
        .draft_graph = draft,
        .draft_mesh = draft_mesh,
        .proposal_length = 6,
    };
}

pub fn portfolio() DraftPlan {
    // 5-tier selector (grammar + pld + eagle + external + plain). Compile
    // artifacts = union of their draft_graphs; selector picks at runtime.
    return .{ .strategy = .portfolio, .proposal_length = 8 };
}

/// Validate that a draft plan is legal under a given target mesh. Main rule:
/// draft_mesh.tp must divide target_mesh.tp (draft runs on first draft_tp
/// ranks of the target group) and cannot exceed it.
pub fn validate(plan: DraftPlan, target: mesh_mod.Mesh) !void {
    switch (plan.strategy) {
        .none, .grammar_jump, .pld => {}, // no mesh concern
        .eagle => {
            // EAGLE shares target's hidden state; mesh matches target.
        },
        .external_draft => {
            if (plan.draft_mesh.tp == 0) return error.InvalidDraftMesh;
            if (plan.draft_mesh.tp > target.tp) return error.DraftTPExceedsTarget;
            if (target.tp % plan.draft_mesh.tp != 0) return error.DraftTPNotDivisor;
        },
        .portfolio => {}, // each leg validated individually
    }
}

test "speculate: plain requires no companion" {
    const p = plain();
    try std.testing.expect(!p.requiresCompanion());
    try std.testing.expectEqual(@as(u8, 0), p.proposal_length);
}

test "speculate: grammar_jump and pld are zero-compile" {
    try std.testing.expect(!grammarJump().requiresCompanion());
    try std.testing.expect(!pld(4).requiresCompanion());
}

test "speculate: eagle requires companion graph" {
    try std.testing.expect(eagle(2).requiresCompanion());
}

test "speculate: external draft mesh must divide target" {
    const target = mesh_mod.Mesh{ .tp = 4 };
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var small_draft = try dense_gqa.build(a, dense_gqa.smollm_135M(), 1, 128);
    defer small_draft.deinit();

    // Legal: draft_tp=2 divides target_tp=4.
    const plan_ok = externalDraft(&small_draft, .{ .tp = 2 });
    try validate(plan_ok, target);

    // Illegal: draft_tp=3 doesn't divide 4.
    const plan_bad = externalDraft(&small_draft, .{ .tp = 3 });
    try std.testing.expectError(error.DraftTPNotDivisor, validate(plan_bad, target));

    // Illegal: draft_tp > target_tp.
    const plan_big = externalDraft(&small_draft, .{ .tp = 8 });
    try std.testing.expectError(error.DraftTPExceedsTarget, validate(plan_big, target));
}

test "speculate: portfolio proposal_length > 0" {
    const p = portfolio();
    try std.testing.expect(p.requiresCompanion());
    try std.testing.expect(p.proposal_length > 0);
}
