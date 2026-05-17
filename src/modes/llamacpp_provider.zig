// llamacpp_provider.zig — adapter: llama.cpp Engine → retrieval.Provider.
//
// Lives in src/modes/ because it's the glue between two layers that the
// architectural layering rule (check-imports) keeps independent:
//     engine/     — llama.cpp wrapper, must not import retrieval/
//     retrieval/  — pure data + Provider vtable, must not import engine/
//     modes/      — composition layer, imports both
//
// Responsibilities:
//   - Wrap one Engine instance as one Provider.
//   - Own per-call scratches (token buffer, batch output matrix).
//   - Enforce the Provider contract's size limits (max_batch, n_ctx).
//   - Delegate the actual forward pass to Engine.embedBatch — which
//     already has the pool-correctness fixes (NON_CAUSAL, correct
//     n_ubatch, logits-on-last).
//
// The adapter is stateless between calls (apart from the scratches).
// Thread safety: one Provider per engine; if you want concurrency,
// instantiate multiple providers on multiple engines.

const std = @import("std");
const engine_mod = @import("engine");
const retrieval = @import("retrieval");

const Engine = engine_mod.Engine;
const c_mod = @import("c");
const c = c_mod.c;
const Provider = retrieval.Provider;
const Job = retrieval.EmbedJob;

pub const LlamaCppProvider = struct {
    allocator: std.mem.Allocator,
    name_buf: []u8, // owned, e.g. "llama.cpp/bge-small-en-v1.5-f16.gguf"
    engine: *Engine,
    tok_scratch: []c.llama_token,
    batch_texts: [][]const u8,
    batch_out_vecs: [][]f32,
    batch_tok_counts: []usize,
    max_batch_cfg: u32,

    pub fn init(
        allocator: std.mem.Allocator,
        name: []const u8,
        engine: *Engine,
        max_batch: u32,
    ) !*LlamaCppProvider {
        const self = try allocator.create(LlamaCppProvider);
        errdefer allocator.destroy(self);

        const n_ctx = engine.cfg.n_ctx;

        const name_dup = try allocator.dupe(u8, name);
        errdefer allocator.free(name_dup);

        const tok_scratch = try allocator.alloc(c.llama_token, n_ctx);
        errdefer allocator.free(tok_scratch);

        const batch_texts = try allocator.alloc([]const u8, max_batch);
        errdefer allocator.free(batch_texts);

        const batch_out_vecs = try allocator.alloc([]f32, max_batch);
        errdefer allocator.free(batch_out_vecs);
        const batch_tok_counts = try allocator.alloc(usize, max_batch);
        errdefer allocator.free(batch_tok_counts);

        self.* = .{
            .allocator = allocator,
            .name_buf = name_dup,
            .engine = engine,
            .tok_scratch = tok_scratch,
            .batch_texts = batch_texts,
            .batch_out_vecs = batch_out_vecs,
            .batch_tok_counts = batch_tok_counts,
            .max_batch_cfg = max_batch,
        };
        return self;
    }

    pub fn deinit(self: *LlamaCppProvider) void {
        const a = self.allocator;
        a.free(self.name_buf);
        a.free(self.tok_scratch);
        a.free(self.batch_texts);
        a.free(self.batch_out_vecs);
        a.free(self.batch_tok_counts);
        a.destroy(self);
    }

    const vtable = Provider.VTable{
        .embed = &embedImpl,
    };

    pub fn provider(self: *LlamaCppProvider) Provider {
        return .{
            .name = self.name_buf,
            .n_dim = self.engine.nEmbd(),
            .max_batch = self.max_batch_cfg,
            .max_tokens_per_call = self.engine.cfg.n_ctx,
            .vtable = &vtable,
            .impl = self,
        };
    }

    fn embedImpl(impl: *anyopaque, jobs: []const Job) retrieval.embed_provider.EmbedError!void {
        const self: *LlamaCppProvider = @ptrCast(@alignCast(impl));
        const N = jobs.len;
        if (N > self.batch_texts.len) return error.BatchTooLarge;

        // Gather caller-owned views into the provider's retained scratch so
        // large batches do not hit a hidden stack cap or request-path alloc.
        for (jobs, 0..) |j, i| {
            self.batch_texts[i] = j.request.text;
            self.batch_out_vecs[i] = j.result.vec;
        }

        self.engine.embedBatch(
            self.batch_texts[0..N],
            self.tok_scratch,
            self.batch_out_vecs[0..N],
            self.batch_tok_counts[0..N],
        ) catch |e| {
            const mapped = mapEmbedError(e, N);
            for (jobs) |j| j.result.err = e;
            return mapped;
        };

        for (jobs, 0..) |j, i| j.result.tokens = @intCast(self.batch_tok_counts[i]);
    }

};

fn mapEmbedError(err: anyerror, batch_len: usize) retrieval.embed_provider.EmbedError {
    return switch (err) {
        error.NDimMismatch => error.NDimMismatch,
        error.EmptyInput => error.EmptyInput,
        error.LengthMismatch => error.LengthMismatch,
        error.Tokenize => error.InputTooLong,
        error.BatchFull => if (batch_len == 1) error.InputTooLong else error.BatchTooLarge,
        else => error.ProviderFailed,
    };
}

// No tests here — this file requires a real llama.cpp Engine. Tests
// live at the HTTP integration level (serve_embed smoke) and the
// scheduler-with-real-provider smoke (future).
