// engine.zig — Zig wrapper around llama.cpp C API
//
// 职责:
//   - Model load/unload (owns llama_model*)
//   - Context creation with sensible defaults for Apple Silicon
//   - Basic prefill / decode helpers, Zig-ergonomic error unions
//   - Per-seq state save/load (for spill)
//   - seq_cp hook for prefix sharing (used by rollout + scheduler)
//
// NOT in this file:
//   - Threading (that's exp 29 scheduler)
//   - HTTP (future)
//   - Sampling policies (we use greedy in the POC)

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const Error = c_mod.Error;

pub const all_gpu_layers: i32 = -1;
pub const FlashAttentionMode = enum {
    auto,
    enabled,
    disabled,

    pub fn llamaType(self: FlashAttentionMode) c_int {
        return switch (self) {
            .auto => c.LLAMA_FLASH_ATTN_TYPE_AUTO,
            .enabled => c.LLAMA_FLASH_ATTN_TYPE_ENABLED,
            .disabled => c.LLAMA_FLASH_ATTN_TYPE_DISABLED,
        };
    }

    pub fn label(self: FlashAttentionMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .enabled => "on",
            .disabled => "off",
        };
    }

    pub fn parse(text: []const u8) ?FlashAttentionMode {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        if (std.mem.eql(u8, text, "on")) return .enabled;
        if (std.mem.eql(u8, text, "off")) return .disabled;
        if (std.mem.eql(u8, text, "enabled")) return .enabled;
        if (std.mem.eql(u8, text, "disabled")) return .disabled;
        if (std.mem.eql(u8, text, "true")) return .enabled;
        if (std.mem.eql(u8, text, "false")) return .disabled;
        return null;
    }
};

pub const alloc_guard = @import("alloc_guard.zig");
pub const AllocGuard = alloc_guard.AllocGuard;
pub const chat_template = @import("chat_template.zig");
pub const ChatTemplate = chat_template.ChatTemplate;

pub const LlamaToken = c.llama_token;
/// Backend residency handle for one live sequence/trajectory inside the
/// engine's state memory. In the current ggml backend this is implemented by
/// llama.cpp's `llama_seq_id`, but the engine-facing concept is the resident
/// track identifier, not the upstream C name.
pub const BackendResidencyId = c.llama_seq_id;
/// Compatibility alias for existing ggml/llama-specific call sites.
pub const LlamaSeqId = BackendResidencyId;

test "flash attention mode parser accepts modern and legacy spellings" {
    try std.testing.expectEqual(FlashAttentionMode.auto, FlashAttentionMode.parse("auto").?);
    try std.testing.expectEqual(FlashAttentionMode.enabled, FlashAttentionMode.parse("on").?);
    try std.testing.expectEqual(FlashAttentionMode.enabled, FlashAttentionMode.parse("enabled").?);
    try std.testing.expectEqual(FlashAttentionMode.enabled, FlashAttentionMode.parse("true").?);
    try std.testing.expectEqual(FlashAttentionMode.disabled, FlashAttentionMode.parse("off").?);
    try std.testing.expectEqual(FlashAttentionMode.disabled, FlashAttentionMode.parse("disabled").?);
    try std.testing.expectEqual(FlashAttentionMode.disabled, FlashAttentionMode.parse("false").?);
    try std.testing.expect(FlashAttentionMode.parse("maybe") == null);
}

pub const EngineConfig = struct {
    model_path: [:0]const u8,
    n_gpu_layers: i32 = all_gpu_layers, // llama.cpp semantic: all layers on GPU
    n_ctx: u32 = 4096,
    n_seq_max: u32 = 16,
    flash_attn: FlashAttentionMode = .auto,
    type_k: c.ggml_type = c.GGML_TYPE_F16, // see exp 28/26: f16 is正解
    type_v: c.ggml_type = c.GGML_TYPE_F16,
    warmup: bool = false, // we drive decode ourselves
    embeddings: bool = false, // if true, extract hidden states (for EAGLE)
    /// Pooling type applied to the sequence embedding when `embeddings=true`.
    /// UNSPECIFIED lets the model's own default apply (from GGUF metadata);
    /// MEAN pools by mean over the sequence (typical for bge/nomic/Octen);
    /// CLS reads the first token's hidden state (BERT-style).
    pooling_type: c_int = c.LLAMA_POOLING_TYPE_UNSPECIFIED,
    /// Attention type. For multi-seq batched embedding, MUST be NON_CAUSAL
    /// — otherwise later seqs in the batch attend to earlier seqs' tokens
    /// (causal across the full batch, not per-seq), leading to pool
    /// corruption that manifests as monotonically improving cos from
    /// seq 0 → seq N-1.
    attention_type: c_int = c.LLAMA_ATTENTION_TYPE_UNSPECIFIED,
    /// Use full-size SWA (sliding-window attention) cache. Default false
    /// causes "bad performance" when n_seq_max > 1 per llama.h; for
    /// multi-seq embedding correctness we want the full cache so each
    /// seq has its own slots, not a circular buffer shared across seqs.
    swa_full: bool = false,
    /// Use a unified KV buffer across sequences. Default true. For
    /// multi-seq embedding it should be FALSE so each seq gets its own
    /// KV slice and cross-seq attention can't even address across.
    kv_unified: bool = true,
    cb_eval: c.ggml_backend_sched_eval_callback = null, // eval callback for intercepting tensors
    cb_eval_user_data: ?*anyopaque = null,
    /// KV cache defrag threshold. When holes/size > thold, defrag is triggered
    /// automatically during decode. 0 or negative = disabled. Recommended: 0.1
    defrag_thold: f32 = -1.0,
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    model: *c.llama_model,
    ctx: *c.llama_context,
    vocab: *const c.llama_vocab,
    cfg: EngineConfig,

    /// Pre-allocated scratch batch, sized for the largest single call we
    /// expect (prefill chunk or multi-seq decode). We reuse this for ALL
    /// decode/prefill calls by resetting n_tokens before filling.
    ///
    /// This avoids 6 malloc + 6 free per call that llama_batch_init does.
    /// Measured cost: 84 ns for size-1, 8 us for size-512. Negligible per
    /// call but ~100 us in a prefill+decode loop and cleaner semantics.
    scratch_batch: c.llama_batch,
    scratch_cap: c_int,

    pub fn init(alloc: std.mem.Allocator, cfg: EngineConfig) !Engine {
        c.llama_backend_init();

        var mparams = c.llama_model_default_params();
        mparams.n_gpu_layers = cfg.n_gpu_layers;

        const model = c.llama_model_load_from_file(cfg.model_path.ptr, mparams) orelse
            return Error.LoadModel;
        errdefer c.llama_model_free(model);

        var cparams = c.llama_context_default_params();
        cparams.n_ctx = cfg.n_ctx;
        cparams.n_batch = cfg.n_ctx; // allow prefill of full context in one call
        // For pooled embedding models, llama.cpp requires n_ubatch >= the
        // largest single-decode token count. Otherwise the batch is split
        // internally across ubatches and MEAN pooling happens per-ubatch,
        // not per-seq — silently corrupting every seq except the one
        // that happens to land alone in its ubatch. Observed directly:
        // 12/16 cosines drifted to ~0.8 when n_ubatch was the default
        // 512 and a single decode carried 16 seqs.
        cparams.n_ubatch = cfg.n_ctx;
        cparams.n_seq_max = cfg.n_seq_max;
        cparams.flash_attn_type = cfg.flash_attn.llamaType();
        cparams.type_k = cfg.type_k;
        cparams.type_v = cfg.type_v;
        cparams.embeddings = cfg.embeddings;
        cparams.pooling_type = cfg.pooling_type;
        cparams.attention_type = cfg.attention_type;
        cparams.swa_full = cfg.swa_full;
        cparams.kv_unified = cfg.kv_unified;
        cparams.cb_eval = cfg.cb_eval;
        cparams.cb_eval_user_data = cfg.cb_eval_user_data;
        cparams.defrag_thold = cfg.defrag_thold;

        const ctx = c.llama_init_from_model(model, cparams) orelse return Error.CreateContext;
        errdefer c.llama_free(ctx);

        const vocab = c.llama_model_get_vocab(model) orelse return Error.LoadModel;

        // Pre-allocate a large scratch batch. n_ctx is a safe upper bound
        // (no single call will have more tokens than the whole context).
        const scratch_cap: c_int = @intCast(cfg.n_ctx);
        const scratch = c.llama_batch_init(scratch_cap, 0, 1);

        return .{
            .alloc = alloc,
            .model = model,
            .ctx = ctx,
            .vocab = vocab,
            .cfg = cfg,
            .scratch_batch = scratch,
            .scratch_cap = scratch_cap,
        };
    }

    pub fn deinit(self: *Engine) void {
        c.llama_batch_free(self.scratch_batch);
        c.llama_free(self.ctx);
        c.llama_model_free(self.model);
        c.llama_backend_free();
    }

    /// Fresh llama_context with same params (used by spill bench to isolate state)
    /// Note: scratch_batch is NOT recreated (it's model-independent).
    pub fn recreateContext(self: *Engine) !void {
        c.llama_free(self.ctx);
        var cparams = c.llama_context_default_params();
        cparams.n_ctx = self.cfg.n_ctx;
        cparams.n_batch = self.cfg.n_ctx; // match init
        cparams.n_ubatch = self.cfg.n_ctx; // match init (pooled embedding correctness)
        cparams.n_seq_max = self.cfg.n_seq_max;
        cparams.flash_attn_type = self.cfg.flash_attn.llamaType();
        cparams.type_k = self.cfg.type_k;
        cparams.type_v = self.cfg.type_v;
        cparams.embeddings = self.cfg.embeddings;
        cparams.pooling_type = self.cfg.pooling_type;
        cparams.attention_type = self.cfg.attention_type;
        cparams.swa_full = self.cfg.swa_full;
        cparams.kv_unified = self.cfg.kv_unified;
        cparams.defrag_thold = self.cfg.defrag_thold;
        self.ctx = c.llama_init_from_model(self.model, cparams) orelse return Error.CreateContext;
    }

    /// Reset the scratch batch to empty so it can be reused for next call.
    fn resetBatch(self: *Engine) void {
        self.scratch_batch.n_tokens = 0;
    }

    // ============ Tokenization ============

    /// Tokenize text into a CALLER-PROVIDED buffer. No heap allocation.
    /// Returns the slice of `out` that was filled.
    ///
    /// This is the hot-path-friendly version. For one-shot scripts where
    /// allocation is fine, use `tokenizeAlloc`.
    pub fn tokenizeInto(
        self: *Engine,
        text: []const u8,
        out: []LlamaToken,
        add_bos: bool,
    ) ![]LlamaToken {
        const n = c.llama_tokenize(
            self.vocab,
            text.ptr,
            @intCast(text.len),
            out.ptr,
            @intCast(out.len),
            add_bos,
            true,
        );
        if (n < 0) return Error.Tokenize;
        return out[0..@intCast(n)];
    }

    /// Tokenize and allocate the output. Convenience wrapper for non-hot paths.
    /// Worst-case capacity: 1 token per byte + BOS.
    pub fn tokenizeAlloc(
        self: *Engine,
        text: []const u8,
        add_bos: bool,
    ) ![]LlamaToken {
        const cap = text.len + 16;
        const buf = try self.alloc.alloc(LlamaToken, cap);
        errdefer self.alloc.free(buf);

        const n = c.llama_tokenize(
            self.vocab,
            text.ptr,
            @intCast(text.len),
            buf.ptr,
            @intCast(cap),
            add_bos,
            true,
        );
        if (n < 0) return Error.Tokenize;
        return try self.alloc.realloc(buf, @intCast(n));
    }

    /// DEPRECATED alias — new code should use tokenizeAlloc or tokenizeInto.
    /// Kept temporarily so existing benches compile.
    pub fn tokenize(self: *Engine, text: []const u8, add_bos: bool) ![]LlamaToken {
        return self.tokenizeAlloc(text, add_bos);
    }

    // ============ Batched decode ============

    /// Prefill a whole token list into a given seq_id, at positions
    /// [start_pos, start_pos + tokens.len). Uses the pre-allocated scratch
    /// batch — no per-call malloc.
    pub fn prefill(self: *Engine, seq_id: LlamaSeqId, tokens: []const LlamaToken, start_pos: c.llama_pos) !void {
        const n: c_int = @intCast(tokens.len);
        if (n > self.scratch_cap) return Error.BatchFull;

        self.resetBatch();
        var i: c_int = 0;
        while (i < n) : (i += 1) {
            const is_last = (i == n - 1);
            addToBatch(&self.scratch_batch, tokens[@intCast(i)], start_pos + i, seq_id, is_last);
        }
        if (c.llama_decode(self.ctx, self.scratch_batch) != 0) return Error.Decode;
    }

    /// Like prefill, but enables logits on ALL positions (not just last).
    /// Used for speculative decoding verification: batch-decode γ+1 tokens,
    /// then sampleGreedy(i) to check each position.
    pub fn prefillAll(self: *Engine, seq_id: LlamaSeqId, tokens: []const LlamaToken, start_pos: c.llama_pos) !void {
        const n: c_int = @intCast(tokens.len);
        if (n > self.scratch_cap) return Error.BatchFull;

        self.resetBatch();
        var i: c_int = 0;
        while (i < n) : (i += 1) {
            addToBatch(&self.scratch_batch, tokens[@intCast(i)], start_pos + i, seq_id, true);
        }
        if (c.llama_decode(self.ctx, self.scratch_batch) != 0) return Error.Decode;
    }

    /// Single token decode for one seq. Uses scratch batch.
    pub fn decodeOne(self: *Engine, seq_id: LlamaSeqId, token: LlamaToken, pos: c.llama_pos) !void {
        self.resetBatch();
        addToBatch(&self.scratch_batch, token, pos, seq_id, true);
        if (c.llama_decode(self.ctx, self.scratch_batch) != 0) return Error.Decode;
    }

    /// Batched single-step decode for N seqs.
    /// `entries[i]` = (seq_id, token, pos). Uses scratch batch.
    pub fn decodeBatchStep(self: *Engine, entries: []const DecodeEntry) !void {
        const n: c_int = @intCast(entries.len);
        if (n > self.scratch_cap) return Error.BatchFull;
        self.resetBatch();
        for (entries) |e| addToBatch(&self.scratch_batch, e.token, e.pos, e.seq_id, true);
        if (c.llama_decode(self.ctx, self.scratch_batch) != 0) return Error.Decode;
    }

    pub const DecodeEntry = struct {
        seq_id: LlamaSeqId,
        token: LlamaToken,
        pos: c.llama_pos,
    };

    /// Greedy argmax over the logits at the given logical index in the last
    /// decode call. For a batch decode, index matches the order in entries[].
    pub fn sampleGreedy(self: *Engine, logit_index: c_int) LlamaToken {
        const logits = c.llama_get_logits_ith(self.ctx, logit_index);
        const n_vocab: usize = @intCast(c.llama_vocab_n_tokens(self.vocab));
        var best: usize = 0;
        var bv: f32 = logits[0];
        var i: usize = 1;
        while (i < n_vocab) : (i += 1) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        return @intCast(best);
    }

    // ============ Embeddings (hidden states) ============

    /// Get the hidden state (last layer output) for the ith token in the last
    /// decode call. Requires embeddings=true in EngineConfig.
    /// Returns a slice of n_embd floats, or null if unavailable.
    pub fn getEmbeddings(self: *Engine, logit_index: c_int) ?[]const f32 {
        const ptr = c.llama_get_embeddings_ith(self.ctx, logit_index);
        if (ptr == null) return null;
        const n_embd: usize = @intCast(c.llama_model_n_embd(self.model));
        return ptr[0..n_embd];
    }

    /// Number of embedding dimensions
    pub fn nEmbd(self: *Engine) u32 {
        return @intCast(c.llama_model_n_embd(self.model));
    }

    /// Read the pooled sequence embedding for `seq_id`. Requires
    /// `embeddings=true` and a pooling_type != UNSPECIFIED (or a GGUF
    /// whose metadata already sets one — Octen / bge do).
    /// Returns a slice of n_embd fp32, or null if unavailable.
    pub fn getEmbeddingsSeq(self: *Engine, seq_id: LlamaSeqId) ?[]const f32 {
        const ptr = c.llama_get_embeddings_seq(self.ctx, seq_id);
        if (ptr == null) return null;
        const n: usize = @intCast(c.llama_model_n_embd(self.model));
        return ptr[0..n];
    }

    /// Single-text embed: tokenize → prefill → pooled read. Caller-provided
    /// `out_vec` must be `nEmbd()` long. Does NOT normalize.
    ///
    /// Caveat: this clears all KV memory at entry. Don't interleave with
    /// chat-session generation on the same Engine.
    ///
    /// Equivalent to `embedBatch(&.{text}, ...)` but keeps the one-shot
    /// call site readable. Prefer `embedBatch` for any loop over >1 texts.
    pub fn embedInto(
        self: *Engine,
        text: []const u8,
        seq_id: LlamaSeqId,
        tok_scratch: []LlamaToken,
        out_vec: []f32,
    ) !usize {
        if (out_vec.len != self.nEmbd()) return error.NDimMismatch;

        // Wipe all prior KV state so pooling over this seq is clean.
        _ = c.llama_memory_clear(c.llama_get_memory(self.ctx), true);

        const toks = try self.tokenizeInto(text, tok_scratch, true);
        if (toks.len == 0) return error.EmptyInput;
        if (toks.len > @as(usize, @intCast(self.scratch_cap))) return error.InputTooLong;

        try self.prefill(seq_id, toks, 0);

        const emb = self.getEmbeddingsSeq(seq_id) orelse return error.NoEmbeddings;
        @memcpy(out_vec, emb);
        return toks.len;
    }

    /// Batched embed: tokenize N texts, pack them into a single
    /// `llama_decode` with N independent sequences, then read N pooled
    /// embeddings. This is the performance path for RAG ingest — batching
    /// amortizes the fixed per-decode overhead (kernel launch, backend
    /// sync, weight-read warmup) across the batch.
    ///
    /// Correctness preconditions the engine MUST be initialised with:
    ///   - `embeddings = true`
    ///   - `pooling_type = MEAN` (or CLS / LAST, matching the model)
    ///   - `attention_type = NON_CAUSAL` — critical. Without this,
    ///     causal-attention-across-the-full-batch leaks earlier seqs into
    ///     later ones' hidden states, silently corrupting pooled outputs
    ///     for every seq past the first.
    ///   - `n_seq_max >= batch_size`
    ///   - `n_ctx` and `n_ubatch` large enough to fit the summed token
    ///     count of one batch in a single ubatch (pool is split by
    ///     ubatch boundary).
    ///
    /// Caller contract:
    ///   - texts.len == out_vecs.len == total_tokens.len (if non-null)
    ///   - every out_vecs[i].len == nEmbd()
    ///   - texts.len <= cfg.n_seq_max
    ///   - sum of tokenized lengths <= scratch_cap
    ///
    /// Equivalence (with correct preconditions):
    ///   cos(embedBatch[i], embedInto[i]) > 0.9999 for every i.
    pub fn embedBatch(
        self: *Engine,
        texts: []const []const u8,
        tok_scratch: []LlamaToken,
        out_vecs: []const []f32,
        total_tokens: ?[]usize,
    ) !void {
        if (texts.len != out_vecs.len) return error.LengthMismatch;
        if (total_tokens) |t| if (t.len != texts.len) return error.LengthMismatch;
        if (texts.len == 0) return;
        if (texts.len > self.cfg.n_seq_max) return error.BatchTooLarge;

        const n_embd = self.nEmbd();
        for (out_vecs) |v| if (v.len != n_embd) return error.NDimMismatch;

        // Wipe all KV so every seq pools over exactly what we add this call.
        _ = c.llama_memory_clear(c.llama_get_memory(self.ctx), true);
        self.resetBatch();

        // Tokenize into tok_scratch in a shifting window; copy each seq's
        // tokens into the shared batch immediately, with logits=1 on the
        // last token of each seq (one output slot per seq).
        var scratch_pos: usize = 0;
        for (texts, 0..) |text, seq_idx| {
            const seq_id: LlamaSeqId = @intCast(seq_idx);
            if (scratch_pos >= tok_scratch.len) return error.BatchFull;
            const head = tok_scratch[scratch_pos..];
            const toks = try self.tokenizeInto(text, head, true);
            if (toks.len == 0) return error.EmptyInput;
            scratch_pos += toks.len;

            const projected_total = self.scratch_batch.n_tokens + @as(c_int, @intCast(toks.len));
            if (projected_total > self.scratch_cap) return error.BatchFull;

            for (toks, 0..) |tok, pos_idx| {
                const is_last = (pos_idx == toks.len - 1);
                addToBatch(&self.scratch_batch, tok, @intCast(pos_idx), seq_id, is_last);
            }

            if (total_tokens) |t| t[seq_idx] = toks.len;
        }

        if (c.llama_decode(self.ctx, self.scratch_batch) != 0) return Error.Decode;

        // Copy out pooled embeddings while pointers are still valid (next
        // decode reuses the internal buffer).
        for (out_vecs, 0..) |out, seq_idx| {
            const emb = self.getEmbeddingsSeq(@intCast(seq_idx)) orelse return error.NoEmbeddings;
            @memcpy(out, emb);
        }
    }

    // ============ KV cache manipulation ============

    pub fn seqRemove(self: *Engine, seq_id: LlamaSeqId) void {
        _ = c.llama_memory_seq_rm(c.llama_get_memory(self.ctx), seq_id, -1, -1);
    }

    /// Copy KV cells from src seq to dst seq. This is the O(bitmap)
    /// zero-copy operation verified in exp 30a (25 us for 500 tokens).
    pub fn seqCopy(self: *Engine, src: LlamaSeqId, dst: LlamaSeqId) void {
        c.llama_memory_seq_cp(c.llama_get_memory(self.ctx), src, dst, 0, -1);
    }

    pub fn seqCopyRange(self: *Engine, src: LlamaSeqId, dst: LlamaSeqId, p0: c.llama_pos, p1: c.llama_pos) void {
        c.llama_memory_seq_cp(c.llama_get_memory(self.ctx), src, dst, p0, p1);
    }

    pub fn seqPosMax(self: *Engine, seq_id: LlamaSeqId) c.llama_pos {
        return c.llama_memory_seq_pos_max(c.llama_get_memory(self.ctx), seq_id);
    }

    // ============ State save / load (spill) ============

    /// Save one sequence's state to a file. Returns file size.
    /// Note: llama.cpp requires passing the token sequence as metadata,
    /// otherwise load reports n_token_count_out = 0 (exp 26 lesson).
    pub fn saveSeqState(
        self: *Engine,
        seq_id: LlamaSeqId,
        path: [:0]const u8,
        tokens: []const LlamaToken,
    ) !usize {
        const n = c.llama_state_seq_save_file(self.ctx, path.ptr, seq_id, tokens.ptr, tokens.len);
        if (n == 0) return Error.StateSave;
        return n;
    }

    /// Load one sequence's state from a file. tokens_out buffer must be
    /// large enough. Returns number of tokens restored.
    pub fn loadSeqState(
        self: *Engine,
        dest_seq_id: LlamaSeqId,
        path: [:0]const u8,
        tokens_out: []LlamaToken,
    ) !usize {
        var count: usize = 0;
        const n = c.llama_state_seq_load_file(
            self.ctx,
            path.ptr,
            dest_seq_id,
            tokens_out.ptr,
            tokens_out.len,
            &count,
        );
        if (n == 0) return Error.StateLoad;
        return count;
    }

    // ============ Per-sequence state get/set (in-memory, no file) ============
    //
    // These are the async-friendly API (exp 29 plan): scheduler thread does
    // get_data (fast memcpy out of llama KV), then hands the buffer to a
    // spill worker for disk I/O. For Phase 2b MVP we do sync: get_data →
    // write file → free seq.

    /// Returns the byte size needed to serialize seq_id's state.
    pub fn getSeqStateSize(self: *Engine, seq_id: LlamaSeqId) usize {
        return c.llama_state_seq_get_size(self.ctx, seq_id);
    }

    /// Copy seq_id's state into `out_buf`. `out_buf.len` must be >=
    /// getSeqStateSize(seq_id). Returns number of bytes written.
    pub fn getSeqStateData(self: *Engine, seq_id: LlamaSeqId, out_buf: []u8) usize {
        return c.llama_state_seq_get_data(self.ctx, out_buf.ptr, out_buf.len, seq_id);
    }

    /// Restore seq_id's state from `in_buf`. Returns bytes consumed,
    /// or 0 on failure.
    pub fn setSeqStateData(self: *Engine, seq_id: LlamaSeqId, in_buf: []const u8) usize {
        return c.llama_state_seq_set_data(self.ctx, in_buf.ptr, in_buf.len, seq_id);
    }
};

// Private helper: add one entry to a llama_batch. llama.cpp doesn't ship
// a nice C wrapper for this; common.h has common_batch_add but pulls in
// a ton of common deps. We inline the 5-line version here.
fn addToBatch(batch: *c.llama_batch, token: LlamaToken, pos: c.llama_pos, seq_id: LlamaSeqId, logits: bool) void {
    const i: usize = @intCast(batch.n_tokens);
    batch.token[i] = token;
    batch.pos[i] = pos;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = seq_id;
    batch.logits[i] = if (logits) 1 else 0;
    batch.n_tokens += 1;
}
