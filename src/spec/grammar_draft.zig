// grammar_draft.zig — Grammar-aware speculative token generation
//
// When output is grammar-constrained (JSON, function calls, code syntax),
// many tokens are DETERMINISTIC — the grammar allows only one valid next token.
// These can be emitted WITHOUT any model forward pass (0ms, 100% accept).
//
// Example: JSON {"name": "Alice", "age": 30}
//   Deterministic: { " : " , " : }  = 8/15 tokens (53%) → FREE
//   Model-needed:  name Alice age 30 = 7/15 tokens
//
// This module detects grammar-deterministic sequences and proposes them
// as "free draft" tokens to the spec engine.
//
// Integration with selector:
//   Tier 0: Grammar deterministic → 0ms, 100% accept (this module)
//   Tier 1: PLD n-gram → 0ms draft, 88% match
//   Tier 2: Draft model → 6ms cost, 85% match
//   Tier 3: Plain → baseline

const std = @import("std");
pub const Token = i32;

/// Simple rule-based draft for structured output patterns.
/// Doesn't need a full grammar parser — pattern-matches common structures.
pub const RuleDraft = struct {
    // Recently emitted tokens for pattern detection
    recent: [32]Token,
    recent_len: usize,

    pub fn init() RuleDraft {
        return .{ .recent = undefined, .recent_len = 0 };
    }

    pub fn push(self: *RuleDraft, tok: Token) void {
        if (self.recent_len < 32) {
            self.recent[self.recent_len] = tok;
            self.recent_len += 1;
        } else {
            // Shift left
            std.mem.copyForwards(Token, self.recent[0..31], self.recent[1..32]);
            self.recent[31] = tok;
        }
    }

    /// Given recent context and a set of token IDs for known patterns,
    /// propose deterministic next tokens.
    ///
    /// Returns a slice of proposed tokens (may be empty).
    /// Caller must verify these against the model (but acceptance should be ~100%
    /// when grammar is truly constraining).
    pub fn proposeRule(self: *const RuleDraft, vocab: *const anyopaque, out: []Token) usize {
        _ = vocab; // for future tokenizer lookups
        if (self.recent_len < 2) return 0;

        const last = self.recent[self.recent_len - 1];
        const prev = if (self.recent_len >= 2) self.recent[self.recent_len - 2] else 0;
        _ = prev;

        // Pattern rules (token-level):
        // These are model-specific. For Qwen2.5, common structural tokens:
        // The IDs below are placeholders — real IDs need tokenizer lookup.
        //
        // Rule 1: After opening `{`, next is likely `"` or `\n`
        // Rule 2: After `:`, next is likely ` ` or `"`
        // Rule 3: After `,`, next is likely ` ` or `"` or `\n`
        // Rule 4: After `\n` in Python, predict indentation matching context
        //
        // For now, return empty — the real value comes from integration with
        // llama.cpp's grammar sampler which can tell us the EXACT valid token set.

        _ = last;
        _ = out;
        return 0;
    }
};

/// Grammar-accelerated speculative decoding.
///
/// Key idea: use llama.cpp's grammar sampler to check if the grammar
/// allows only 1 token at the current position. If so, emit it directly.
///
/// Integration approach:
///   1. After each token, check: how many tokens does grammar allow next?
///   2. If exactly 1 → emit it without model decode (free token!)
///   3. If small set → propose most likely from set (high accept)
///   4. If large set → fall back to model
///
/// This can be queried via llama_sampler_apply on a dummy logits vector
/// and checking how many remain after grammar filtering.
pub const GrammarDraft = struct {
    // Count of free tokens emitted (no model forward pass)
    free_tokens: u32,
    // Count of constrained tokens (model chose from small set)
    constrained_tokens: u32,
    // Count of unconstrained tokens (model had free choice)
    unconstrained_tokens: u32,
    // Jump-forward stats
    jump_count: u32, // number of jump-forward events
    jump_tokens_total: u32, // total tokens emitted via jumps
    jump_max_len: u32, // longest single jump

    pub fn init() GrammarDraft {
        return .{
            .free_tokens = 0,
            .constrained_tokens = 0,
            .unconstrained_tokens = 0,
            .jump_count = 0,
            .jump_tokens_total = 0,
            .jump_max_len = 0,
        };
    }

    /// Check how many tokens the grammar allows at the current position.
    /// Uses the grammar sampler's state to determine allowed set.
    ///
    /// Returns:
    ///   0 = grammar not active or error
    ///   1 = deterministic (free token!)
    ///   N = N tokens allowed
    pub fn countAllowed(n_vocab: usize, logits: [*]f32) usize {
        // After grammar sampler runs, disallowed tokens have -inf logits.
        // Count how many are still finite.
        var count: usize = 0;
        const neg_inf = -std.math.inf(f32);
        for (0..n_vocab) |i| {
            if (logits[i] > neg_inf) count += 1;
        }
        return count;
    }

    /// Given grammar-filtered logits where only N tokens are valid,
    /// return the best token. If N=1, this is a "free" deterministic token.
    pub fn bestFromFiltered(n_vocab: usize, logits: [*]f32) struct { token: Token, n_allowed: usize } {
        var best_idx: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        var count: usize = 0;
        const neg_inf = -std.math.inf(f32);

        for (0..n_vocab) |i| {
            if (logits[i] > neg_inf) {
                count += 1;
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_idx = i;
                }
            }
        }
        return .{ .token = @intCast(best_idx), .n_allowed = count };
    }

    /// Jump-forward (token-level): from current grammar state, greedily emit
    /// tokens while grammar allows exactly 1 choice. Returns number of tokens.
    ///
    /// This is a simple baseline — rarely fires because BPE allows multiple
    /// tokenizations of the same string.
    pub fn jumpForwardTokenLevel(
        grammar_sampler: *anyopaque, // *c.llama_sampler
        n_vocab: usize,
        token_data_buf: []TokenData,
        out_tokens: []Token,
        max_jump: u32,
    ) u32 {
        const c = @import("c").c;
        const gs: *c.llama_sampler = @ptrCast(@alignCast(grammar_sampler));
        var count: u32 = 0;
        const limit = @min(max_jump, @as(u32, @intCast(out_tokens.len)));

        while (count < limit) {
            for (0..n_vocab) |i| {
                token_data_buf[i] = .{ .id = @intCast(i), .logit = 0.0, .p = 0 };
            }
            var tda = TokenDataArray{
                .data = token_data_buf.ptr,
                .size = n_vocab,
                .selected = -1,
                .sorted = false,
            };
            c.llama_sampler_apply(gs, @ptrCast(&tda));

            var n_allowed: usize = 0;
            var sole_token: Token = 0;
            const neg_inf = -std.math.inf(f32);
            for (0..n_vocab) |i| {
                if (token_data_buf[i].logit > neg_inf) {
                    n_allowed += 1;
                    sole_token = token_data_buf[i].id;
                    if (n_allowed > 1) break;
                }
            }
            if (n_allowed != 1) break;

            c.llama_sampler_accept(gs, sole_token);
            out_tokens[count] = sole_token;
            count += 1;
        }
        return count;
    }

    /// Jump-forward (STRING-level): the key insight from SGLang/XGrammar.
    ///
    /// At the TOKEN level, grammar rarely gives exactly 1 valid token because
    /// BPE allows multiple tokenizations of the same string. But at the STRING
    /// level, grammar often forces a specific string (like `"name":` after `{`).
    ///
    /// Algorithm:
    ///   1. Apply grammar to uniform logits — get the set of valid tokens
    ///   2. Decode each valid token to its string representation
    ///   3. Find the longest common prefix of ALL valid tokens' strings
    ///   4. If common prefix length > 0: find the longest valid token whose
    ///      string is a prefix of (or equal to) the common prefix
    ///   5. Emit that token, accept into grammar, repeat
    ///
    /// This works because if ALL valid tokens start with "n", then the grammar
    /// forces "n" as the next character. The longest matching token gives us
    /// maximum tokens per jump.
    ///
    /// Uses the LIVE grammar sampler — state is advanced for each emitted token.
    /// Tokens are correct by construction: grammar guarantees the string.
    ///
    /// Parameters:
    ///   grammar_sampler: the live llama_sampler (grammar type)
    ///   vocab: the llama_vocab for token-to-piece decoding
    ///   n_vocab: vocabulary size
    ///   token_data_buf: pre-allocated buffer of size n_vocab
    ///   out_tokens: buffer to write jumped tokens into
    ///   max_jump: maximum tokens to jump (safety limit)
    ///
    /// Returns: number of tokens written to out_tokens
    pub fn jumpForward(
        grammar_sampler: *anyopaque, // *c.llama_sampler
        vocab: *const anyopaque, // *const c.llama_vocab
        n_vocab: usize,
        token_data_buf: []TokenData,
        out_tokens: []Token,
        max_jump: u32,
    ) u32 {
        const c = @import("c").c;
        const gs: *c.llama_sampler = @ptrCast(@alignCast(grammar_sampler));
        const voc: *const c.llama_vocab = @ptrCast(@alignCast(vocab));
        var count: u32 = 0;
        const limit = @min(max_jump, @as(u32, @intCast(out_tokens.len)));

        // Buffers for token string decoding
        // We collect up to MAX_CANDIDATES valid tokens and their strings
        const MAX_CANDIDATES = 512; // if more than this, grammar is too loose
        var cand_ids: [MAX_CANDIDATES]Token = undefined;
        var cand_strs: [MAX_CANDIDATES][32]u8 = undefined;
        var cand_lens: [MAX_CANDIDATES]usize = undefined;

        while (count < limit) {
            // Step 1: Apply grammar to uniform logits
            for (0..n_vocab) |i| {
                token_data_buf[i] = .{ .id = @intCast(i), .logit = 0.0, .p = 0 };
            }
            var tda = TokenDataArray{
                .data = token_data_buf.ptr,
                .size = n_vocab,
                .selected = -1,
                .sorted = false,
            };
            c.llama_sampler_apply(gs, @ptrCast(&tda));

            // Step 2: Collect all valid tokens and decode to strings
            var n_cand: usize = 0;
            const neg_inf = -std.math.inf(f32);
            for (0..n_vocab) |i| {
                if (token_data_buf[i].logit > neg_inf) {
                    if (n_cand >= MAX_CANDIDATES) {
                        // Too many candidates — grammar is too loose for jump-forward
                        return count;
                    }
                    const tid = token_data_buf[i].id;
                    cand_ids[n_cand] = tid;
                    // Decode token to string
                    const n_bytes = c.llama_token_to_piece(voc, tid, &cand_strs[n_cand], 32, 0, true);
                    if (n_bytes <= 0) {
                        // Special token or decode error — can't analyze string
                        cand_lens[n_cand] = 0;
                    } else {
                        cand_lens[n_cand] = @intCast(n_bytes);
                    }
                    n_cand += 1;
                }
            }

            if (n_cand == 0) break; // no valid tokens — grammar error or EOS
            if (n_cand == 1) {
                // Exactly 1 token — trivially deterministic
                c.llama_sampler_accept(gs, cand_ids[0]);
                out_tokens[count] = cand_ids[0];
                count += 1;
                continue;
            }

            // Step 3: Find longest common prefix of ALL candidate strings
            // Skip candidates with length 0 (special tokens)
            var first_valid: ?usize = null;
            for (0..n_cand) |ci| {
                if (cand_lens[ci] > 0) {
                    first_valid = ci;
                    break;
                }
            }
            if (first_valid == null) break; // all special tokens

            const ref_str = cand_strs[first_valid.?][0..cand_lens[first_valid.?]];
            var common_len: usize = ref_str.len;

            for (0..n_cand) |ci| {
                if (cand_lens[ci] == 0) {
                    // Special token with empty decode — it could match anything,
                    // so it breaks our common prefix assumption
                    common_len = 0;
                    break;
                }
                const s = cand_strs[ci][0..cand_lens[ci]];
                var prefix_len: usize = 0;
                while (prefix_len < @min(common_len, s.len)) : (prefix_len += 1) {
                    if (ref_str[prefix_len] != s[prefix_len]) break;
                }
                common_len = prefix_len;
                if (common_len == 0) break;
            }

            if (common_len == 0) break; // no common prefix — grammar allows diverse continuations

            // Step 4: Find the longest valid token whose string is a prefix of
            // (or equal to) the common prefix string. This is the "greediest"
            // token we can safely emit.
            //
            // Important: we want the token whose string is FULLY contained within
            // the common prefix. A token that extends BEYOND the common prefix
            // is NOT safe (it includes characters that aren't forced).
            var best_id: Token = cand_ids[first_valid.?];
            var best_len: usize = 0;

            for (0..n_cand) |ci| {
                const slen = cand_lens[ci];
                if (slen == 0) continue;
                // Token's string must be <= common prefix length (fully within forced region)
                if (slen <= common_len and slen > best_len) {
                    best_len = slen;
                    best_id = cand_ids[ci];
                }
            }

            if (best_len == 0) break; // shouldn't happen, but safety check

            // Emit the best token
            c.llama_sampler_accept(gs, best_id);
            out_tokens[count] = best_id;
            count += 1;
        }

        return count;
    }

    /// Record a jump-forward event
    pub fn recordJump(self: *GrammarDraft, n_jumped: u32) void {
        self.jump_count += 1;
        self.jump_tokens_total += n_jumped;
        self.jump_max_len = @max(self.jump_max_len, n_jumped);
        self.free_tokens += n_jumped;
    }

    pub fn recordFree(self: *GrammarDraft) void {
        self.free_tokens += 1;
    }
    pub fn recordConstrained(self: *GrammarDraft) void {
        self.constrained_tokens += 1;
    }
    pub fn recordUnconstrained(self: *GrammarDraft) void {
        self.unconstrained_tokens += 1;
    }

    pub fn stats(self: *const GrammarDraft) struct {
        free: u32,
        constrained: u32,
        unconstrained: u32,
        free_pct: f64,
        jump_count: u32,
        jump_tokens_total: u32,
        jump_max_len: u32,
        avg_jump_len: f64,
    } {
        const total = self.free_tokens + self.constrained_tokens + self.unconstrained_tokens;
        return .{
            .free = self.free_tokens,
            .constrained = self.constrained_tokens,
            .unconstrained = self.unconstrained_tokens,
            .free_pct = if (total > 0) @as(f64, @floatFromInt(self.free_tokens)) / @as(f64, @floatFromInt(total)) * 100 else 0,
            .jump_count = self.jump_count,
            .jump_tokens_total = self.jump_tokens_total,
            .jump_max_len = self.jump_max_len,
            .avg_jump_len = if (self.jump_count > 0) @as(f64, @floatFromInt(self.jump_tokens_total)) / @as(f64, @floatFromInt(self.jump_count)) else 0,
        };
    }

    // C interop types — must match llama.cpp's llama_token_data / llama_token_data_array layout
    pub const TokenData = extern struct {
        id: Token,
        logit: f32,
        p: f32,
    };

    pub const TokenDataArray = extern struct {
        data: [*]TokenData,
        size: usize,
        selected: i64,
        sorted: bool,
    };
};

// ── Tests ──

test "grammar_draft: countAllowed with filtered logits" {
    var logits: [10]f32 = undefined;
    const neg_inf = -std.math.inf(f32);
    // 3 allowed tokens, rest -inf
    logits = .{ neg_inf, 0.5, neg_inf, 1.0, neg_inf, neg_inf, 0.1, neg_inf, neg_inf, neg_inf };
    try std.testing.expectEqual(@as(usize, 3), GrammarDraft.countAllowed(10, &logits));
}

test "grammar_draft: deterministic when 1 allowed" {
    var logits: [10]f32 = undefined;
    const neg_inf = -std.math.inf(f32);
    logits = .{ neg_inf, neg_inf, neg_inf, 2.0, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf };
    const result = GrammarDraft.bestFromFiltered(10, &logits);
    try std.testing.expectEqual(@as(Token, 3), result.token);
    try std.testing.expectEqual(@as(usize, 1), result.n_allowed);
}

test "grammar_draft: stats tracking" {
    var gd = GrammarDraft.init();
    gd.recordFree();
    gd.recordFree();
    gd.recordConstrained();
    gd.recordUnconstrained();
    const s = gd.stats();
    try std.testing.expectEqual(@as(u32, 2), s.free);
    try std.testing.expectEqual(@as(f64, 50.0), s.free_pct);
}

test "grammar_draft: jump stats tracking" {
    var gd = GrammarDraft.init();
    gd.recordJump(5); // jump of 5 tokens
    gd.recordConstrained();
    gd.recordJump(3); // jump of 3 tokens
    gd.recordUnconstrained();
    const s = gd.stats();
    try std.testing.expectEqual(@as(u32, 8), s.free); // 5+3 free tokens from jumps
    try std.testing.expectEqual(@as(u32, 2), s.jump_count);
    try std.testing.expectEqual(@as(u32, 8), s.jump_tokens_total);
    try std.testing.expectEqual(@as(u32, 5), s.jump_max_len);
    try std.testing.expectEqual(@as(f64, 4.0), s.avg_jump_len);
}
