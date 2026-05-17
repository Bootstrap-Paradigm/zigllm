// spec.zig — Speculative decoding module root (Phase 2)
//
// Strategies:
//   - PLD (Prompt Lookup Decoding): n-gram based, no draft model
//   - Classical: external draft model + batch verify
//   - (Future) EAGLE: target hidden states → draft head
//
// Each strategy implements the same interface: speculativeStep().

pub const pld = @import("pld.zig");
pub const Pld = pld.Pld;
pub const PldConfig = pld.PldConfig;
pub const DraftResult = pld.DraftResult;
pub const SessionContext = pld.SessionContext;

pub const grammar_draft = @import("grammar_draft.zig");
pub const grammar_precompute = @import("grammar_precompute.zig");
pub const GrammarCache = grammar_precompute.GrammarCache;
pub const TokenMask = grammar_precompute.TokenMask;
pub const GrammarDraft = grammar_draft.GrammarDraft;
pub const RuleDraft = grammar_draft.RuleDraft;

pub const selector = @import("selector.zig");
pub const Selector = selector.Selector;
pub const Strategy = selector.Strategy;
pub const StepStats = selector.StepStats;
