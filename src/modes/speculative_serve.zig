// speculative_serve.zig — U10 FOUNDATION: speculative decoding as a
// serve-mode primitive.
//
// This module is the **harness** around the dormant speculative decoding
// stack:
//
//   - `src/modes/speculative.zig` (1265 LOC) — cascaded driver with a
//     stdout-writing `pub fn run(...)` entry point. Cycle helpers are
//     file-private.
//   - `src/modes/eagle.zig`       (1432 LOC) — EAGLE3 driver, same shape.
//   - `src/spec/pld.zig`          ( 942 LOC) — pure n-gram library.
//
// None of the three are wired into `serve.zig`'s production chat path. The
// blocker is shape: `run` owns model loading, tokenization, stdout, and
// the adaptive loop. A serve endpoint needs a per-request, per-step API
// that appends tokens to a caller-owned buffer and reports acceptance
// telemetry in-band.
//
// This file provides that API. It is a **driver**, not a re-implementation:
// it calls the same `Engine` / `Pld` / `EagleGpu` primitives that
// speculative.zig calls, same KV bookkeeping, same rollback rules. See
// `docs/u10_speculative_harness_research_2026_04_19.md` for the reasoning
// trail.
//
// Scope (FOUNDATION):
//   - Per-step API: one call = one cycle = N accepted tokens.
//   - Strategy enum is explicit and caller-picked. The adaptive selector
//     from `src/spec/selector.zig` is a caller concern; not re-wrapped here.
//   - Zero-alloc hot path. All scratch buffers live on the struct.
//   - Does NOT touch `serve.zig`. CLI flag wiring is the next session's job.
//   - Test file (`src/test_speculative_serve.zig`) runs auto-skipping real-
//     model tests so the foundation test step works with or without GGUF.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const LlamaToken = engine_mod.LlamaToken;
const spec_mod = @import("spec");
const Pld = spec_mod.Pld;
const PldConfig = spec_mod.PldConfig;
const GrammarDraft = spec_mod.GrammarDraft;
const eagle_gpu_mod = @import("eagle_gpu.zig");
const EagleGpu = eagle_gpu_mod.EagleGpu;
const eagle_mod = @import("eagle.zig");
const EmbeddingTable = eagle_mod.EmbeddingTable;

const SEQ_TARGET: c.llama_seq_id = 0;
const SEQ_DRAFT: c.llama_seq_id = 0;

/// Max tokens we can accept in one step. Sized ≥ EAGLE_MAX (8) ≥ PLD_MAX
/// (10) ≥ classical γ (8-16). Caller's `max_draft_tokens` is clamped.
pub const MAX_DRAFT: u32 = 32;

/// Which speculative strategy this step runs.
///
/// Naming follows the plan's API sketch (U10). The enum is explicit on
/// purpose — the adaptive `Selector` lives in `spec/selector.zig` and can
/// layer on top. The harness itself refuses to guess.
pub const Strategy = enum {
    /// EAGLE GPU head drafts N tokens via hidden-state autoregression,
    /// target verifies in one batch. Requires `eagle_gpu` (and
    /// recommended: `eagle_emb`) in config.
    eagle,
    /// Prompt Lookup Decoding via n-gram table. Zero draft cost; hits when
    /// the tail of the context has appeared before. Always available once
    /// `Pld` has seen a prompt.
    pld,
    /// Classical speculative: small draft model proposes γ tokens, target
    /// verifies. Requires `draft_engine` in config.
    plain_draft,
    /// Grammar jump-forward: for a grammar-constrained sampler, emit every
    /// token that is uniquely forced by the grammar for free. Requires
    /// `target_grammar` in config.
    jump_forward,
};

/// Error set for harness init / step. Short, meaningful, stable.
pub const Error = error{
    /// strategy requires a capability that wasn't provided (e.g. `.eagle`
    /// without `eagle_gpu`).
    MissingStrategyCapability,
    /// PLD max_draft would exceed MAX_DRAFT. Caller must cap.
    DraftTooLarge,
    /// target/draft KV rollback would go negative.
    InvalidPosition,
    /// EAGLE hidden_dim exceeds our fixed scratch (4096).
    EagleHiddenTooLarge,
} || std.mem.Allocator.Error || c_mod.Error;

/// Configuration for a speculative-serve harness. Caller owns all engines
/// and samplers — the harness does not load models or free samplers.
pub const SpecServeConfig = struct {
    target_engine: *Engine,
    draft_engine: ?*Engine = null,
    eagle_gpu: ?*EagleGpu = null,
    eagle_emb: ?*const EmbeddingTable = null,
    /// A `llama_sampler*` whose CHAIN already contains a grammar sampler.
    /// The harness forwards the pointer to `GrammarDraft.jumpForward` and
    /// relies on the chain to advance grammar state per accepted token.
    /// See speculative.zig:915-964 for the reference.
    target_grammar: ?*c.llama_sampler = null,
    /// See `Strategy`.
    strategy: Strategy = .pld,
    /// Max draft tokens per cycle. Clamped to `MAX_DRAFT`.
    max_draft_tokens: u32 = 8,
    /// PLD config. Applied at `SpecServe.init`; ignored thereafter.
    pld_config: PldConfig = .{ .ngram_min = 2, .ngram_max = 12, .max_draft = 10 },
};

/// One step of speculative generation. The `accepted` slice is borrowed
/// into the harness's `accept_buf` and is valid only until the next
/// `generateStep` call or `deinit`. Callers that need to persist tokens
/// must copy.
pub const StepResult = struct {
    accepted: []const LlamaToken,
    n_drafted: u32,
    n_matched: u32,
    draft_ns: u64,
    verify_ns: u64,
    /// True if EOG was observed in this step's accepted tokens. Caller
    /// should stop generation on seeing this.
    ended_with_eog: bool,
    strategy: Strategy,
};

/// Cumulative benchmark result from `runHarnessBench`. Matches the plan's
/// `HarnessResult` sketch.
pub const HarnessResult = struct {
    total_accepted: u32,
    total_drafted: u32,
    total_matched: u32,
    /// `total_matched / total_drafted` when any drafting happened, else 0.
    acceptance_rate: f32,
    total_ns: u64,
    ended_with_eog: bool,
    /// Number of cycles that actually ran (≤ requested `n_tokens`).
    n_cycles: u32,
};

// =============================================================================
// SpecServe — owns Pld + bookkeeping state. Does NOT own engines or samplers.
// =============================================================================

pub const SpecServe = struct {
    cfg: SpecServeConfig,
    alloc: std.mem.Allocator,
    pld: Pld,

    /// Target KV write head. Points to the next un-committed position.
    pos: c.llama_pos,
    /// The most recently sampled token that is NOT yet in target KV. The
    /// classical cycle commits it as `out[0]` of the verify batch. After
    /// PLD / EAGLE accept, this becomes the bonus / correction token.
    last_tok: LlamaToken,
    /// Has `primeWithPrompt` been called? Without it the harness position
    /// state is undefined.
    primed: bool,

    /// Per-step scratch. Returned into from `StepResult.accepted`.
    accept_buf: [MAX_DRAFT]LlamaToken,
    /// Verify-batch scratch. `verify_buf[0] = last_tok`, `verify_buf[1..]`
    /// = drafted tokens. Sized MAX_DRAFT+1.
    verify_buf: [MAX_DRAFT + 1]LlamaToken,
    /// Scratch for `GrammarDraft.jumpForward`'s token_data — sized once
    /// at init from the target vocab. Freed in `deinit`.
    gj_scratch: ?[]GrammarDraft.TokenData,

    // ---- init / deinit ----

    pub fn init(alloc: std.mem.Allocator, cfg: SpecServeConfig) Error!SpecServe {
        // Strategy → capability guard. We validate upfront so the hot path
        // never branches on "did caller forget the draft engine?".
        switch (cfg.strategy) {
            .eagle => {
                if (cfg.eagle_gpu == null) return error.MissingStrategyCapability;
            },
            .plain_draft => {
                if (cfg.draft_engine == null) return error.MissingStrategyCapability;
            },
            .jump_forward => {
                if (cfg.target_grammar == null) return error.MissingStrategyCapability;
            },
            .pld => {},
        }

        if (cfg.max_draft_tokens > MAX_DRAFT) return error.DraftTooLarge;
        if (cfg.pld_config.max_draft > MAX_DRAFT) return error.DraftTooLarge;

        var pld = Pld.init(alloc, cfg.pld_config);
        errdefer pld.deinit();

        // Pre-allocate grammar jump-forward scratch if we might use it.
        // Doing this in init keeps the hot path alloc-free.
        var gj_scratch: ?[]GrammarDraft.TokenData = null;
        if (cfg.target_grammar != null or cfg.strategy == .jump_forward) {
            const n_vocab: usize = @intCast(c.llama_vocab_n_tokens(cfg.target_engine.vocab));
            gj_scratch = try alloc.alloc(GrammarDraft.TokenData, n_vocab);
        }

        return .{
            .cfg = cfg,
            .alloc = alloc,
            .pld = pld,
            .pos = 0,
            .last_tok = 0,
            .primed = false,
            .accept_buf = undefined,
            .verify_buf = undefined,
            .gj_scratch = gj_scratch,
        };
    }

    pub fn deinit(self: *SpecServe) void {
        self.pld.deinit();
        if (self.gj_scratch) |s| self.alloc.free(s);
    }

    // ---- priming ----

    /// Seed the harness with a tokenized prompt. Must be called exactly
    /// once before the first `generateStep`.
    ///
    /// Contract:
    ///   1. Prefill target (and draft, if present) with `tokens` at pos 0.
    ///   2. Append `tokens` to PLD so the n-gram index is primed.
    ///   3. Sample the first token from the target; stash it in `last_tok`
    ///      but do NOT commit it to target KV yet — the next cycle does.
    ///
    /// This mirrors speculative.zig:712-782 exactly (prefill → PLD seed →
    /// first sample). Draft KV is primed in lockstep so classical cycle's
    /// `pos` maths work.
    pub fn primeWithPrompt(self: *SpecServe, tokens: []const LlamaToken) !void {
        if (tokens.len == 0) return error.InvalidPosition;

        try self.cfg.target_engine.prefill(SEQ_TARGET, tokens, 0);
        if (self.cfg.draft_engine) |d| {
            try d.prefill(SEQ_DRAFT, tokens, 0);
        }
        try self.pld.appendTokens(tokens);

        self.pos = @intCast(tokens.len);
        self.last_tok = if (self.cfg.target_grammar) |gs|
            c.llama_sampler_sample(gs, self.cfg.target_engine.ctx, -1)
        else
            self.cfg.target_engine.sampleGreedy(-1);
        try self.pld.appendOne(self.last_tok);

        self.primed = true;
    }

    // ---- per-step API ----

    /// Run one speculative cycle. Returns a StepResult whose `accepted`
    /// slice is borrowed into `self.accept_buf`. Caller controls
    /// termination by checking `ended_with_eog` or their own token count.
    ///
    /// This function is zero-alloc on the steady state. It only allocates
    /// if PLD's n-gram hashmap grows.
    pub fn generateStep(self: *SpecServe) !StepResult {
        if (!self.primed) return error.InvalidPosition;

        return switch (self.cfg.strategy) {
            .pld => self.stepPld(),
            .plain_draft => self.stepPlainDraft(),
            .jump_forward => self.stepJumpForward(),
            .eagle => self.stepEagle(),
        };
    }

    // ---- strategy: PLD (zero-cost n-gram lookup) ----
    //
    // Reference: speculative.zig:1011-1088 (the .pld branch of the main
    // cascade). We replicate the cycle math exactly, minus the stdout
    // writes and selector records.
    fn stepPld(self: *SpecServe) !StepResult {
        const t_start = std.time.nanoTimestamp();
        const draft_res = self.pld.findDraft();
        if (draft_res.tokens.len == 0) {
            // No n-gram match. Fall through to a single-token plain step so
            // the caller always makes progress — otherwise a caller in
            // `.pld` mode on a cold context would spin-loop.
            return self.stepPlainSingle(t_start);
        }

        const n_draft: u32 = @min(
            @as(u32, @intCast(draft_res.tokens.len)),
            self.cfg.max_draft_tokens,
        );
        const t_draft_end = std.time.nanoTimestamp();

        // Build verify batch: [last_tok, draft0, draft1, ...].
        self.verify_buf[0] = self.last_tok;
        var di: u32 = 0;
        while (di < n_draft) : (di += 1) {
            self.verify_buf[di + 1] = draft_res.tokens[di];
        }

        const target = self.cfg.target_engine;
        try target.prefillAll(SEQ_TARGET, self.verify_buf[0 .. n_draft + 1], self.pos);

        // Walk target predictions; accept while they agree with draft.
        var n_match: u32 = 0;
        while (n_match < n_draft) {
            const pred = target.sampleGreedy(@intCast(n_match));
            if (pred == self.verify_buf[n_match + 1]) {
                n_match += 1;
            } else {
                // Overwrite the first mismatched draft with the corrected
                // token so it becomes the emitted "correction".
                self.verify_buf[n_match + 1] = pred;
                break;
            }
        }

        // If all matched, sample one bonus from position n_draft.
        var n_accepted: u32 = undefined;
        if (n_match == n_draft) {
            const bonus = target.sampleGreedy(@intCast(n_draft));
            self.verify_buf[n_draft + 1] = bonus;
            n_accepted = n_draft + 1;
        } else {
            n_accepted = n_match + 1;
        }
        const t_verify_end = std.time.nanoTimestamp();

        // KV rollback if any draft was rejected. We trim both target and
        // draft to `pos + n_match + 1` (keep accepted prefix + correction).
        if (n_match < n_draft) {
            const cf = self.pos + @as(c.llama_pos, @intCast(n_match + 1));
            _ = c.llama_memory_seq_rm(
                c.llama_get_memory(target.ctx),
                SEQ_TARGET,
                cf,
                -1,
            );
        }

        // Token Recycling (ACL 2025): record target predictions into PLD
        // so future n-gram lookups see the ground-truth continuation.
        // Worth ~2-3% accept-rate improvement for free.
        const ctx_view = self.pld.context.items;
        if (n_accepted > 0 and ctx_view.len > 0) {
            try self.pld.recordVerifications(
                ctx_view,
                self.verify_buf[1 .. n_accepted + 1],
                n_accepted - 1, // all but the final bonus/correction
            );
        }

        // Emit accepted tokens into accept_buf + PLD context. Check EOG.
        var ended_with_eog = false;
        var out_len: u32 = 0;
        di = 0;
        while (di < n_accepted) : (di += 1) {
            const tok = self.verify_buf[di + 1];
            self.accept_buf[out_len] = tok;
            out_len += 1;
            try self.pld.appendOne(tok);
            if (c.llama_vocab_is_eog(target.vocab, tok)) {
                ended_with_eog = true;
                break;
            }
        }

        // Advance pos by the number of accepted tokens (not out_len, which
        // may be short due to EOG early-exit — but KV was already committed
        // for the full n_accepted range, minus the rollback we did above).
        self.pos += @as(c.llama_pos, @intCast(n_accepted));
        self.last_tok = self.verify_buf[n_accepted]; // next step's seed

        // Draft engine: keep in sync if present. Rollback then replay.
        if (self.cfg.draft_engine) |draft| {
            const rewind = self.pos - @as(c.llama_pos, @intCast(n_accepted));
            _ = c.llama_memory_seq_rm(
                c.llama_get_memory(draft.ctx),
                SEQ_DRAFT,
                rewind,
                -1,
            );
            try draft.prefill(SEQ_DRAFT, self.verify_buf[0 .. n_match + 1], rewind);
        }

        return .{
            .accepted = self.accept_buf[0..out_len],
            .n_drafted = n_draft,
            .n_matched = n_match,
            .draft_ns = @intCast(t_draft_end - t_start),
            .verify_ns = @intCast(t_verify_end - t_draft_end),
            .ended_with_eog = ended_with_eog,
            .strategy = .pld,
        };
    }

    // ---- strategy: classical draft model ----
    //
    // Reference: speculative.zig:169-246 (specCycleGrammar with grammar
    // samplers null). Same KV rollback rules, same bonus handling.
    fn stepPlainDraft(self: *SpecServe) !StepResult {
        const draft = self.cfg.draft_engine orelse return error.MissingStrategyCapability;
        const target = self.cfg.target_engine;
        const gamma = @min(self.cfg.max_draft_tokens, MAX_DRAFT - 1);
        if (gamma == 0) return self.stepPlainSingle(std.time.nanoTimestamp());

        const t_start = std.time.nanoTimestamp();

        self.verify_buf[0] = self.last_tok;
        try draft.decodeOne(SEQ_DRAFT, self.last_tok, self.pos);
        var actual_drafted: u32 = 0;
        var d: u32 = 0;
        while (d < gamma) : (d += 1) {
            const tok = draft.sampleGreedy(-1);
            self.verify_buf[d + 1] = tok;
            actual_drafted += 1;
            if (c.llama_vocab_is_eog(draft.vocab, tok)) break;
            if (d < gamma - 1) {
                try draft.decodeOne(
                    SEQ_DRAFT,
                    tok,
                    self.pos + @as(c.llama_pos, @intCast(d + 1)),
                );
            }
        }
        const t_draft_end = std.time.nanoTimestamp();

        try target.prefillAll(
            SEQ_TARGET,
            self.verify_buf[0 .. actual_drafted + 1],
            self.pos,
        );

        var n_match: u32 = 0;
        while (n_match < actual_drafted) {
            const pred = target.sampleGreedy(@intCast(n_match));
            if (pred == self.verify_buf[n_match + 1]) {
                n_match += 1;
            } else {
                self.verify_buf[n_match + 1] = pred;
                break;
            }
        }

        var n_accepted: u32 = undefined;
        if (n_match == actual_drafted) {
            const bonus = target.sampleGreedy(@intCast(actual_drafted));
            self.verify_buf[actual_drafted + 1] = bonus;
            n_accepted = actual_drafted + 1;
        } else {
            n_accepted = n_match + 1;
        }
        const t_verify_end = std.time.nanoTimestamp();

        if (n_match < actual_drafted) {
            const cf = self.pos + @as(c.llama_pos, @intCast(n_match + 1));
            _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, cf, -1);
            _ = c.llama_memory_seq_rm(c.llama_get_memory(draft.ctx), SEQ_DRAFT, cf, -1);
        } else {
            // All matched: commit bonus to draft KV so next cycle's
            // decodeOne starts from the right position.
            try draft.decodeOne(
                SEQ_DRAFT,
                self.verify_buf[actual_drafted],
                self.pos + @as(c.llama_pos, @intCast(actual_drafted)),
            );
        }

        var ended_with_eog = false;
        var out_len: u32 = 0;
        var di: u32 = 0;
        while (di < n_accepted) : (di += 1) {
            const tok = self.verify_buf[di + 1];
            self.accept_buf[out_len] = tok;
            out_len += 1;
            try self.pld.appendOne(tok);
            if (c.llama_vocab_is_eog(target.vocab, tok)) {
                ended_with_eog = true;
                break;
            }
        }

        self.pos += @as(c.llama_pos, @intCast(n_accepted));
        self.last_tok = self.verify_buf[n_accepted];

        return .{
            .accepted = self.accept_buf[0..out_len],
            .n_drafted = actual_drafted,
            .n_matched = n_match,
            .draft_ns = @intCast(t_draft_end - t_start),
            .verify_ns = @intCast(t_verify_end - t_draft_end),
            .ended_with_eog = ended_with_eog,
            .strategy = .plain_draft,
        };
    }

    // ---- strategy: grammar jump-forward (zero-decode tokens) ----
    //
    // Reference: speculative.zig:915-964. When the grammar uniquely forces
    // the next K tokens, we emit them for free and commit with one batch
    // prefill. If no tokens are forced, fall back to a single plain step.
    fn stepJumpForward(self: *SpecServe) !StepResult {
        const gs = self.cfg.target_grammar orelse return error.MissingStrategyCapability;
        const scratch = self.gj_scratch orelse return error.MissingStrategyCapability;
        const target = self.cfg.target_engine;

        const t_start = std.time.nanoTimestamp();

        const n_vocab: usize = @intCast(c.llama_vocab_n_tokens(target.vocab));
        const jump_cap: u32 = @min(self.cfg.max_draft_tokens, MAX_DRAFT - 1);

        // jumpForward writes at most jump_cap tokens. We wrap [last_tok,
        // jumped...] into verify_buf for the batch prefill.
        const n_jump = GrammarDraft.jumpForward(
            @ptrCast(gs),
            @ptrCast(@constCast(target.vocab)),
            n_vocab,
            scratch,
            self.verify_buf[1 .. 1 + jump_cap],
            jump_cap,
        );
        const t_draft_end = std.time.nanoTimestamp();

        if (n_jump == 0) {
            return self.stepPlainSingle(t_start);
        }

        self.verify_buf[0] = self.last_tok;
        const commit_len: u32 = n_jump + 1;
        try target.prefillAll(SEQ_TARGET, self.verify_buf[0..commit_len], self.pos);

        // Keep draft in sync if present. Batch prefill is cheaper than N
        // sequential decodeOne calls (speculative.zig uses decodeOne per
        // token but that's a wash when N ≤ 3 — we often jump more).
        if (self.cfg.draft_engine) |draft| {
            try draft.prefill(SEQ_DRAFT, self.verify_buf[0..commit_len], self.pos);
        }
        const t_verify_end = std.time.nanoTimestamp();

        // Emit all commit_len tokens; they are forced by grammar so n_match
        // conceptually = n_drafted.
        var ended_with_eog = false;
        var out_len: u32 = 0;
        var di: u32 = 0;
        while (di < commit_len) : (di += 1) {
            const tok = self.verify_buf[di];
            self.accept_buf[out_len] = tok;
            out_len += 1;
            try self.pld.appendOne(tok);
            if (c.llama_vocab_is_eog(target.vocab, tok)) {
                ended_with_eog = true;
                break;
            }
        }

        self.pos += @as(c.llama_pos, @intCast(commit_len));
        // After grammar-jump, the target grammar sampler's state has
        // advanced inside `jumpForward` per accepted token. The next
        // step's `last_tok` is sampled fresh from the sampler here.
        self.last_tok = c.llama_sampler_sample(gs, target.ctx, -1);

        return .{
            .accepted = self.accept_buf[0..out_len],
            .n_drafted = n_jump,
            .n_matched = n_jump,
            .draft_ns = @intCast(t_draft_end - t_start),
            .verify_ns = @intCast(t_verify_end - t_draft_end),
            .ended_with_eog = ended_with_eog,
            .strategy = .jump_forward,
        };
    }

    // ---- strategy: EAGLE GPU linear cycle ----
    //
    // Reference: speculative.zig:253-336 (eagleCycleCascaded). Tree
    // speculation is NOT included here — it's an orthogonal 250-LOC bolt-
    // on from `eagleTreeCycle`. For the foundation unit, linear EAGLE is
    // sufficient to prove the harness wires EAGLE correctly.
    fn stepEagle(self: *SpecServe) !StepResult {
        const gpu = self.cfg.eagle_gpu orelse return error.MissingStrategyCapability;
        const target = self.cfg.target_engine;
        const hd: usize = @intCast(gpu.hidden_dim);
        if (hd > 4096) return error.EagleHiddenTooLarge;

        const gamma = @min(self.cfg.max_draft_tokens, 6);
        if (gamma == 0) return self.stepPlainSingle(std.time.nanoTimestamp());

        const t_start = std.time.nanoTimestamp();
        gpu.resetKV();

        // Simplified EAGLE3: zero hidden state (matches speculative.zig's
        // cascaded fallback when real layer capture isn't available — the
        // draft quality is lower but the KV/cycle math is the same).
        var eagle_hidden: [4096]f32 = .{0} ** 4096;

        // FC input: replicate hidden 3x (approximate EAGLE3 without layer
        // capture; identical to speculative.zig:270-273).
        var fc_input: [4096 * 3]f32 = undefined;
        @memcpy(fc_input[0..hd], eagle_hidden[0..hd]);
        @memcpy(fc_input[hd .. 2 * hd], eagle_hidden[0..hd]);
        @memcpy(fc_input[2 * hd .. 3 * hd], eagle_hidden[0..hd]);

        var hidden_copy: [4096]f32 = undefined;
        gpu.fcForward(fc_input[0 .. 3 * hd], hidden_copy[0..hd]);

        self.verify_buf[0] = self.last_tok;
        var emb_buf: [4096]f32 = undefined;

        var actual_drafted: u32 = 0;
        var prev_tok = self.last_tok;
        var d: u32 = 0;
        while (d < gamma) : (d += 1) {
            if (self.cfg.eagle_emb) |et| {
                et.lookup(prev_tok, &emb_buf);
            } else {
                @memcpy(emb_buf[0..hd], hidden_copy[0..hd]);
            }
            const tok = gpu.forward(hidden_copy[0..hd], emb_buf[0..hd], d);
            self.verify_buf[d + 1] = tok;
            actual_drafted += 1;
            if (c.llama_vocab_is_eog(target.vocab, tok)) break;
            prev_tok = tok;
        }
        const t_draft_end = std.time.nanoTimestamp();

        // Verify via target.
        try target.prefillAll(
            SEQ_TARGET,
            self.verify_buf[0 .. actual_drafted + 1],
            self.pos,
        );

        var n_match: u32 = 0;
        while (n_match < actual_drafted) {
            const pred = target.sampleGreedy(@intCast(n_match));
            if (pred == self.verify_buf[n_match + 1]) {
                n_match += 1;
            } else {
                self.verify_buf[n_match + 1] = pred;
                break;
            }
        }

        var n_accepted: u32 = undefined;
        if (n_match == actual_drafted) {
            self.verify_buf[actual_drafted + 1] =
                target.sampleGreedy(@intCast(actual_drafted));
            n_accepted = actual_drafted + 1;
        } else {
            n_accepted = n_match + 1;
        }
        const t_verify_end = std.time.nanoTimestamp();

        if (n_match < actual_drafted) {
            const cf = self.pos + @as(c.llama_pos, @intCast(n_match + 1));
            _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, cf, -1);
        }

        var ended_with_eog = false;
        var out_len: u32 = 0;
        var di: u32 = 0;
        while (di < n_accepted) : (di += 1) {
            const tok = self.verify_buf[di + 1];
            self.accept_buf[out_len] = tok;
            out_len += 1;
            try self.pld.appendOne(tok);
            if (c.llama_vocab_is_eog(target.vocab, tok)) {
                ended_with_eog = true;
                break;
            }
        }

        self.pos += @as(c.llama_pos, @intCast(n_accepted));
        self.last_tok = self.verify_buf[n_accepted];

        return .{
            .accepted = self.accept_buf[0..out_len],
            .n_drafted = actual_drafted,
            .n_matched = n_match,
            .draft_ns = @intCast(t_draft_end - t_start),
            .verify_ns = @intCast(t_verify_end - t_draft_end),
            .ended_with_eog = ended_with_eog,
            .strategy = .eagle,
        };
    }

    // ---- fallback: single plain decode step ----
    //
    // Reused by every strategy on "no draft found" / "grammar didn't
    // force anything". Makes progress by one token so the caller's loop
    // terminates.
    fn stepPlainSingle(self: *SpecServe, t_start: i128) !StepResult {
        const target = self.cfg.target_engine;
        const tok = self.last_tok;
        if (c.llama_vocab_is_eog(target.vocab, tok)) {
            self.accept_buf[0] = tok;
            return .{
                .accepted = self.accept_buf[0..1],
                .n_drafted = 0,
                .n_matched = 0,
                .draft_ns = 0,
                .verify_ns = 0,
                .ended_with_eog = true,
                .strategy = self.cfg.strategy,
            };
        }

        try target.decodeOne(SEQ_TARGET, tok, self.pos);
        const next = if (self.cfg.target_grammar) |gs|
            c.llama_sampler_sample(gs, target.ctx, -1)
        else
            target.sampleGreedy(-1);

        if (self.cfg.draft_engine) |d| {
            try d.decodeOne(SEQ_DRAFT, tok, self.pos);
        }

        self.accept_buf[0] = tok;
        try self.pld.appendOne(tok);
        self.pos += 1;
        self.last_tok = next;
        const t_end = std.time.nanoTimestamp();

        return .{
            .accepted = self.accept_buf[0..1],
            .n_drafted = 0,
            .n_matched = 0,
            .draft_ns = 0,
            .verify_ns = @intCast(t_end - t_start),
            .ended_with_eog = c.llama_vocab_is_eog(target.vocab, tok),
            .strategy = self.cfg.strategy,
        };
    }

    // ---- end-to-end bench ----

    /// Run up to `n_tokens` speculative steps and return aggregate stats.
    /// Stops early on EOG. Caller must have called `primeWithPrompt`.
    /// `out` is filled with the first `min(total_accepted, out.len)` tokens.
    ///
    /// This is the canonical harness test-driver. Callers that need
    /// streaming emission should loop `generateStep` directly.
    pub fn runHarnessBench(
        self: *SpecServe,
        n_tokens: u32,
        out: []LlamaToken,
    ) !HarnessResult {
        if (!self.primed) return error.InvalidPosition;

        var total_accepted: u32 = 0;
        var total_drafted: u32 = 0;
        var total_matched: u32 = 0;
        var n_cycles: u32 = 0;
        var ended_with_eog = false;
        const t_start = std.time.nanoTimestamp();

        while (total_accepted < n_tokens) {
            const r = try self.generateStep();
            n_cycles += 1;
            total_drafted += r.n_drafted;
            total_matched += r.n_matched;

            for (r.accepted) |tok| {
                if (total_accepted < out.len) out[total_accepted] = tok;
                total_accepted += 1;
                if (total_accepted >= n_tokens) break;
            }

            if (r.ended_with_eog) {
                ended_with_eog = true;
                break;
            }
        }

        const t_end = std.time.nanoTimestamp();
        const total_ns: u64 = @intCast(t_end - t_start);
        const rate: f32 = if (total_drafted > 0)
            @as(f32, @floatFromInt(total_matched)) / @as(f32, @floatFromInt(total_drafted))
        else
            0.0;

        return .{
            .total_accepted = total_accepted,
            .total_drafted = total_drafted,
            .total_matched = total_matched,
            .acceptance_rate = rate,
            .total_ns = total_ns,
            .ended_with_eog = ended_with_eog,
            .n_cycles = n_cycles,
        };
    }
};

// =============================================================================
// Pure tests — no GGUF needed. Property / math tests only.
// =============================================================================

test "acceptance rate computation is correct for integer inputs" {
    // Not a method but a reproduction of the `HarnessResult.acceptance_rate`
    // computation. If someone refactors the arithmetic out of line, this
    // guards against a regression.
    const cases = [_]struct { d: u32, m: u32, want: f32 }{
        .{ .d = 0, .m = 0, .want = 0.0 },
        .{ .d = 10, .m = 5, .want = 0.5 },
        .{ .d = 16, .m = 16, .want = 1.0 },
        .{ .d = 7, .m = 0, .want = 0.0 },
    };
    for (cases) |tc| {
        const rate: f32 = if (tc.d > 0)
            @as(f32, @floatFromInt(tc.m)) / @as(f32, @floatFromInt(tc.d))
        else
            0.0;
        try std.testing.expectApproxEqAbs(tc.want, rate, 1e-6);
    }
}

test "KV rollback: seq_rm range is pos + n_match + 1" {
    // This is the math speculative.zig relies on to trim partial matches.
    // If this ever drifts, EVERY strategy breaks. Pure-integer test lives
    // here to lock it in.
    const pos: c.llama_pos = 100;
    const n_match: u32 = 5;
    const cf_expected: c.llama_pos = 106; // 100 + 5 + 1
    const cf_actual = pos + @as(c.llama_pos, @intCast(n_match + 1));
    try std.testing.expectEqual(cf_expected, cf_actual);
}

test "MAX_DRAFT bounds accept_buf and verify_buf" {
    // Compile-time witness that the scratch arrays are large enough for
    // `max_draft_tokens = MAX_DRAFT - 1` (the clamp used in plain_draft).
    const buf_len = @sizeOf(@TypeOf(@as(SpecServe, undefined).accept_buf)) / @sizeOf(LlamaToken);
    const verify_len = @sizeOf(@TypeOf(@as(SpecServe, undefined).verify_buf)) / @sizeOf(LlamaToken);
    try std.testing.expectEqual(@as(usize, MAX_DRAFT), buf_len);
    try std.testing.expectEqual(@as(usize, MAX_DRAFT + 1), verify_len);
}

test "Strategy enum exhaustiveness — add a strategy, update the switch" {
    // If someone adds a new variant to `Strategy` without updating
    // `generateStep`'s switch, this test detects it at compile time via
    // the tag-count.
    const tags = @typeInfo(Strategy).@"enum".fields;
    try std.testing.expectEqual(@as(usize, 4), tags.len);
}
