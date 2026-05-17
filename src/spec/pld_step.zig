// pld_step.zig — PLD speculative step: n-gram draft → batch verify → accept/reject.
//
// This bridges pld.zig (pure n-gram logic, no engine dep) with engine.zig.
// One call to pldStep can generate 1..K+1 tokens in a single llama_decode.
//
// Algorithm:
//   1. pld.findDraft() → draft_tokens[0..K]
//   2. If K == 0: fall back to normal decode (1 token)
//   3. engine.prefillAll(residency_id, draft_tokens, pos) — batch verify
//   4. For i in 0..K: compare sampleGreedy(i) vs draft_tokens[i]
//      - If match: accept (free token!)
//      - If mismatch: reject, use sampleGreedy(i) as correction
//   5. Return all accepted tokens + the first rejected/corrected token
//
// The key insight: prefillAll with logits_all=true lets us verify K tokens
// in one GPU call. Each accepted token saves one full decode step (~30ms for 7B).

const engine_mod = @import("engine");
const pld_mod = @import("pld.zig");

pub const Engine = engine_mod.Engine;
pub const Pld = pld_mod.Pld;
pub const Token = pld_mod.Token;
pub const BackendResidencyId = engine_mod.BackendResidencyId;
pub const LlamaSeqId = BackendResidencyId;

pub const PldStepResult = struct {
    /// Tokens that were accepted (draft matched target model).
    /// Includes the final "correction" token from the first mismatch.
    tokens: []const Token,
    n_accepted: u32, // how many draft tokens matched
    n_total: u32, // total tokens produced (n_accepted + 1 for correction)
    draft_len: u32, // how many were drafted (0 = no draft, normal decode)
};

/// Run one PLD speculative step. Returns accepted tokens.
/// `out_tokens` must have capacity >= pld.config.max_draft + 1.
/// `pos` is the current backend position to decode at.
///
/// After return, caller should:
///   - Append result.tokens[0..result.n_total] to session
///   - Advance pos by result.n_total
///   - Call pld.appendTokens(result.tokens[0..result.n_total])
pub fn pldStep(
    eng: *Engine,
    pld: *Pld,
    residency_id: BackendResidencyId,
    pos: i32,
    out_tokens: []Token,
) !PldStepResult {
    const draft = pld.findDraft();

    if (draft.tokens.len == 0) {
        // No n-gram match — normal single-token decode
        // Caller should have already done decodeOne; we just sample.
        const tok = eng.sampleGreedy(-1);
        out_tokens[0] = tok;
        return .{
            .tokens = out_tokens[0..1],
            .n_accepted = 0,
            .n_total = 1,
            .draft_len = 0,
        };
    }

    const k: u32 = @intCast(draft.tokens.len);

    // Batch verify: decode all K draft tokens at once with logits on all positions
    const draft_i32: []const i32 = @ptrCast(draft.tokens);
    try eng.prefillAll(residency_id, draft_i32, pos);

    // Verify each position
    var n_accepted: u32 = 0;
    for (0..k) |i| {
        const target_tok = eng.sampleGreedy(@intCast(i));
        if (target_tok == draft.tokens[i]) {
            // Match — accept this draft token
            out_tokens[n_accepted] = target_tok;
            n_accepted += 1;
        } else {
            // Mismatch — use the target model's token as correction
            out_tokens[n_accepted] = target_tok;
            return .{
                .tokens = out_tokens[0 .. n_accepted + 1],
                .n_accepted = n_accepted,
                .n_total = n_accepted + 1,
                .draft_len = k,
            };
        }
    }

    // All K tokens accepted! Sample one more from the last position's logits.
    const bonus_tok = eng.sampleGreedy(@intCast(k - 1));
    out_tokens[n_accepted] = bonus_tok;

    return .{
        .tokens = out_tokens[0 .. n_accepted + 1],
        .n_accepted = n_accepted,
        .n_total = n_accepted + 1,
        .draft_len = k,
    };
}
