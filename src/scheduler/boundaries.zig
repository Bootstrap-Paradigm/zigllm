// boundaries.zig — Refinement types for scheduler boundaries.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis E.
//
// `u32` is too permissive a type for quantities like "matched prefix
// length" or "prompt-end boundary" — any two u32 can be mixed up.
// Each of these types carries an invariant that the constructor
// enforces, and downstream code can rely on the invariant without
// re-checking.
//
// Migration strategy:
//   1. Introduce refinement types alongside the raw-u32 API (this file).
//   2. New API additions take the refinement type from the start.
//   3. Legacy call sites migrate opportunistically; the raw-u32 overload
//      computes the refinement at the boundary (a single point of
//      translation).
// The goal is that ALL scheduler state transitions that concern
// "how many tokens are prompt" go through these types, so caller
// mistakes are caught at construction rather than after a decode fails
// with error.BatchFull or llama_decode rc=-1.

const std = @import("std");

/// Number of tokens of a session that are PROMPT (as opposed to
/// generated response). Constructed once from the tokenizer output,
/// immutable afterwards.
///
/// Invariant: `pos` equals the length of the tokenizer's prompt_tokens
/// slice at session creation. For a session whose KV has N cells
/// filled, positions [0, pos) are prompt; [pos, N) are response.
pub const PromptBoundary = struct {
    pos: u32,

    /// The ONLY way to build one. `prompt_tokens.len` is the authority.
    pub fn fromTokens(prompt_tokens: anytype) PromptBoundary {
        return .{ .pos = @intCast(prompt_tokens.len) };
    }

    /// For tests + callers who have already computed the length
    /// correctly and want to assert it.
    pub fn fromLen(n: u32) PromptBoundary {
        return .{ .pos = n };
    }
};

/// How many leading tokens of a new session's prompt are already in KV
/// (copied from a template) and therefore do NOT need prefill.
///
/// Invariant: `pos < total_tokens`. Guarantees at least one suffix
/// token remains for the first-logit decode step. This invariant was
/// established to fix `matched_prefix == tokens.len` race (2026-04-17,
/// commit 3d79cd3) — there, a full-match template made scheduler claim
/// 100% cached, the prefill batch size collapsed to 0, and the
/// subsequent llama_decode failed with BatchFull.
///
/// Enforced at construction. Zero-tokens prompts are rejected upstream.
pub const EffectivePrefix = struct {
    pos: u32,

    /// Saturating constructor. Given a raw `matched_prefix` and
    /// `total_tokens`, returns a refined EffectivePrefix that is
    /// guaranteed to leave at least one suffix token.
    pub fn fromMatch(matched_prefix: u32, total_tokens: u32) EffectivePrefix {
        std.debug.assert(total_tokens > 0);
        if (matched_prefix >= total_tokens) {
            return .{ .pos = total_tokens - 1 };
        }
        return .{ .pos = matched_prefix };
    }

    /// Zero prefix — nothing cached. All tokens to be prefilled.
    pub fn zero() EffectivePrefix {
        return .{ .pos = 0 };
    }
};

test "PromptBoundary.fromTokens records length" {
    const toks = [_]u32{ 1, 2, 3, 4 };
    const pb = PromptBoundary.fromTokens(&toks);
    try std.testing.expectEqual(@as(u32, 4), pb.pos);
}

test "EffectivePrefix saturates when matched >= total" {
    const ep = EffectivePrefix.fromMatch(10, 10);
    try std.testing.expectEqual(@as(u32, 9), ep.pos);

    const ep2 = EffectivePrefix.fromMatch(15, 10);
    try std.testing.expectEqual(@as(u32, 9), ep2.pos);
}

test "EffectivePrefix passes through when matched < total" {
    const ep = EffectivePrefix.fromMatch(7, 10);
    try std.testing.expectEqual(@as(u32, 7), ep.pos);

    const ep2 = EffectivePrefix.fromMatch(0, 10);
    try std.testing.expectEqual(@as(u32, 0), ep2.pos);
}

test "EffectivePrefix.zero is 0" {
    try std.testing.expectEqual(@as(u32, 0), EffectivePrefix.zero().pos);
}
