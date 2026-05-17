// embedders.zig — canonical registry of embedding models + placement policy.
//
// Retrieval is a COST/QUALITY/LATENCY Pareto, not a single model. This
// module lets callers specify an INTENT (a Profile) and the compiler
// routes to the concrete (model, batch-size, attention-mask, placement)
// tuple that best serves that intent on the current hardware.
//
// Core idea: model choice is not a CLI trivia item — it is a placement
// decision the same way op → kernel binding is. The caller asks for
// "fast ingest over a million chunks" or "highest-recall query-time
// reranker"; the compiler picks:
//
//   Profile.fast      → bge-small-en-v1.5   (22M, 384-dim,  ~12k tok/s)
//   Profile.balanced  → bge-base-en-v1.5    (109M, 768-dim, ~5k tok/s)
//   Profile.quality   → Octen-Embedding-0.6B (0.6B, 1024-dim, ~3.5k tok/s)
//   Profile.nomic_8k  → nomic-embed-text-v1.5 (137M, 768-dim, 8k ctx)
//
// Each Spec carries the knobs the engine actually needs: model path,
// recommended batch size (on M1 Max), n_dim for sanity check, pooling,
// attention direction (non-causal for bge/nomic; non-causal for Qwen3
// used-as-encoder), and a compile-time placement hint.
//
// Callers that want to pin a specific model without profile sugar can
// pass `model_path` explicitly — the registry is a default policy, not
// a gate.

const std = @import("std");

/// User-facing intent. New profiles can be added without a wire-format
/// break because we only ever resolve them to a Spec before calling the
/// engine.
pub const Profile = enum {
    fast, // bge-small: 22M, 384-dim, tiny, blazing
    balanced, // bge-base: 109M, 768-dim, MTEB-strong
    quality, // Octen 0.6B: 1024-dim, top-quality at cost
    nomic_8k, // nomic-embed: 137M, 768-dim, 8k context support
};

/// Placement hint. Not a hard binding — the engine may fall back if the
/// requested provider isn't available at runtime (e.g. MFA missing).
/// Kept open-set so ANE / CoreML paths slot in later without breaking
/// profile definitions.
pub const Placement = enum {
    metal_ggml, // llama.cpp ggml-metal backend (default)
    metal_mfa, // native MFA fp16 GEMM kernels (future)
    ane_coreml, // CoreML MLProgram on ANE (future)
    cpu_only, // no GPU; useful for CI / fallback
};

/// Concrete resolved model specification. Everything the engine needs.
pub const Spec = struct {
    profile: Profile,
    /// Model GGUF filename (relative to models/gguf/). The registry owns
    /// the filename; callers override via `--model`.
    filename: []const u8,
    n_params_m: u32, // in millions, informational
    n_dim: u32, // expected output dim (asserted at load)
    n_ctx_max: u32, // model's trained max context
    /// Recommended batch size for M1 Max. Measured empirically at
    /// ~500-token chunks. Callers should honour this unless they've
    /// re-measured.
    recommended_batch: u32,
    /// Recommended n_ctx for engine init. Sized to cover
    /// recommended_batch × recommended_chunk_tokens with headroom.
    recommended_n_ctx: u32,
    /// Architecture family hint — informational. Governs default prompt
    /// template (if any), but batched pooled embed uses a uniform call.
    family: []const u8,
    /// Placement hint for this (profile, model, hardware) combo.
    placement: Placement,
    /// One-line description for --help / /metrics.
    summary: []const u8,
};

/// Canonical registry. Ordered so `registry[@intFromEnum(p)]` lookup is
/// O(1) and cache-friendly.
pub const registry = [_]Spec{
    .{
        .profile = .fast,
        .filename = "bge-small-en-v1.5-f16.gguf",
        .n_params_m = 33,
        .n_dim = 384,
        .n_ctx_max = 512,
        .recommended_batch = 32,
        .recommended_n_ctx = 16384,
        .family = "bert",
        .placement = .metal_ggml,
        .summary = "BGE-small (22M) — fastest, 384-dim, English-only, ~12k tok/s",
    },
    .{
        .profile = .balanced,
        .filename = "bge-base-en-v1.5-f16.gguf",
        .n_params_m = 109,
        .n_dim = 768,
        .n_ctx_max = 512,
        .recommended_batch = 16,
        .recommended_n_ctx = 16384,
        .family = "bert",
        .placement = .metal_ggml,
        .summary = "BGE-base (109M) — balanced, 768-dim, strong MTEB, ~5k tok/s",
    },
    .{
        .profile = .quality,
        .filename = "Octen-Embedding-0.6B-f16.gguf",
        .n_params_m = 600,
        .n_dim = 1024,
        .n_ctx_max = 32768,
        .recommended_batch = 16,
        .recommended_n_ctx = 32768,
        .family = "qwen3",
        .placement = .metal_ggml,
        .summary = "Octen-Embedding 0.6B — top quality, 1024-dim, long-ctx, ~3.5k tok/s",
    },
    .{
        .profile = .nomic_8k,
        .filename = "nomic-embed-text-v1.5-f16.gguf",
        .n_params_m = 137,
        .n_dim = 768,
        .n_ctx_max = 8192,
        .recommended_batch = 16,
        .recommended_n_ctx = 16384,
        .family = "bert",
        .placement = .metal_ggml,
        .summary = "nomic-embed-text v1.5 (137M) — 8k ctx, 768-dim, Matryoshka-friendly",
    },
};

/// Resolve a profile to a Spec. Const return — registry is read-only.
pub fn lookup(profile: Profile) *const Spec {
    return &registry[@intFromEnum(profile)];
}

/// Parse a profile string as from CLI / HTTP. Returns null on unknown.
pub fn parseProfile(s: []const u8) ?Profile {
    return std.meta.stringToEnum(Profile, s);
}

/// Build the absolute model path: models_root / "gguf" / filename.
/// Caller owns the returned slice.
pub fn modelPath(alloc: std.mem.Allocator, models_root: []const u8, spec: *const Spec) ![]u8 {
    return std.fs.path.join(alloc, &.{ models_root, "gguf", spec.filename });
}

/// Emit a short one-line witness describing the resolved spec — for
/// /metrics output and session journals. Format:
///   "embedder: fast  bge-small-en-v1.5-f16.gguf  n_params=22M  n_dim=384  batch=32  placement=metal_ggml"
pub fn witnessLine(w: anytype, spec: *const Spec) !void {
    try w.print(
        "embedder: {s}  {s}  n_params={d}M  n_dim={d}  batch={d}  placement={s}  — {s}\n",
        .{
            @tagName(spec.profile),
            spec.filename,
            spec.n_params_m,
            spec.n_dim,
            spec.recommended_batch,
            @tagName(spec.placement),
            spec.summary,
        },
    );
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

test "registry is enum-indexed" {
    try testing.expectEqual(Profile.fast, lookup(.fast).profile);
    try testing.expectEqual(Profile.balanced, lookup(.balanced).profile);
    try testing.expectEqual(Profile.quality, lookup(.quality).profile);
    try testing.expectEqual(Profile.nomic_8k, lookup(.nomic_8k).profile);
}

test "dimensions as documented" {
    try testing.expectEqual(@as(u32, 384), lookup(.fast).n_dim);
    try testing.expectEqual(@as(u32, 768), lookup(.balanced).n_dim);
    try testing.expectEqual(@as(u32, 1024), lookup(.quality).n_dim);
    try testing.expectEqual(@as(u32, 768), lookup(.nomic_8k).n_dim);
}

test "parseProfile round-trips" {
    try testing.expectEqual(@as(?Profile, .fast), parseProfile("fast"));
    try testing.expectEqual(@as(?Profile, .quality), parseProfile("quality"));
    try testing.expectEqual(@as(?Profile, null), parseProfile("not-a-profile"));
}

test "modelPath joins as expected" {
    const a = testing.allocator;
    const p = try modelPath(a, "/r", lookup(.fast));
    defer a.free(p);
    try testing.expectEqualStrings("/r/gguf/bge-small-en-v1.5-f16.gguf", p);
}

test "witnessLine produces a single human-readable line" {
    var buf: [512]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try witnessLine(fbs.writer(), lookup(.fast));
    const out = fbs.getWritten();
    try testing.expect(std.mem.indexOf(u8, out, "fast") != null);
    try testing.expect(std.mem.indexOf(u8, out, "bge-small") != null);
    try testing.expect(std.mem.indexOf(u8, out, "384") != null);
    try testing.expect(std.mem.endsWith(u8, out, "\n"));
}
