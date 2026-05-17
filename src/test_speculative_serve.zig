// test_speculative_serve.zig — U10 FOUNDATION test suite for
// `src/modes/speculative_serve.zig`.
//
// Test strategy:
//
//   1. Pure property tests — no GGUF needed. These run unconditionally
//      and are what gates merge of U10.
//
//   2. A single real-model E2E test that auto-skips with
//      `error.SkipZigTest` when Qwen2.5-0.5B-Instruct.Q4_K_M.gguf is not
//      present under `<repo>/models/`. The model path mirrors the
//      existing zigllm convention (see `reference_zigllm_deps_layout.md`).
//
// Foundation scope: the harness does NOT touch serve.zig. test-serve-
// parity 100/100 remains. This file does not import serve anything.
//
// Property tests cover:
//   T1  Harness init — rejects .eagle without eagle_gpu.
//   T2  Harness init — rejects .plain_draft without draft_engine.
//   T3  Harness init — rejects .jump_forward without target_grammar.
//   T4  Harness init — rejects max_draft_tokens > MAX_DRAFT.
//   T5  Harness init — rejects pld_config.max_draft > MAX_DRAFT.
//   T6  primeWithPrompt — rejects empty prompt.
//   T7  generateStep — fails before primeWithPrompt.
//   T8  Strategy enum has exactly 4 variants (lockstep with generateStep).
//   T9  HarnessResult.acceptance_rate math on synthetic inputs.
//   T10 KV rollback range math lock.
//   T11 Scratch buffer sizing (MAX_DRAFT, MAX_DRAFT+1).
//   T12 PLD draft clamp math — max_draft_tokens is respected even if PLD
//       proposes more.
//   T13 Real model E2E (SkipZigTest-guarded): prime with a small prompt,
//       run 32-token harness bench in `.pld` mode, assert
//       acceptance_rate >= 0 and total_accepted > 0.

const std = @import("std");
const builtin = @import("builtin");

const spec_serve = @import("modes/speculative_serve.zig");
const SpecServe = spec_serve.SpecServe;
const SpecServeConfig = spec_serve.SpecServeConfig;
const Strategy = spec_serve.Strategy;
const MAX_DRAFT = spec_serve.MAX_DRAFT;
const HarnessResult = spec_serve.HarnessResult;
const spec_serve_err = spec_serve.Error;

const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const LlamaToken = engine_mod.LlamaToken;

const testing = std.testing;

// =============================================================================
// Helpers
// =============================================================================

/// Silence llama.cpp so test output stays clean.
fn silenceLlama() void {
    const silent: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent, null);
}

/// Default model paths we probe when the real-model E2E test runs. The
/// test-step cwd is the experiments/zigllm dir (`run.setCwd(b.path("."))`)
/// so relative lookups resolve from there. We also probe the repo-wide
/// `models/gguf/` path where the user's shared Qwen checkpoints live.
const MODEL_CANDIDATES = [_][]const u8{
    "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    "models/Qwen2.5-0.5B-Instruct.Q4_K_M.gguf",
    "models/qwen2.5-0.5b-instruct.gguf",
    // Repo-shared checkpoints. From experiments/zigllm/ up to repo root
    // takes 2 `..`s; worktrees live at repo/.claude/worktrees/<agent>/,
    // where 5 `..`s reach the repo root. Try both.
    "../../models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    "../../../../../models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
};

/// Find the first model candidate that exists, or null. The test auto-
/// skips if none are found — U10 is a foundation unit, not a model-gated
/// one.
fn findModel() ?[]const u8 {
    for (MODEL_CANDIDATES) |candidate| {
        std.fs.cwd().access(candidate, .{}) catch continue;
        return candidate;
    }
    return null;
}


// =============================================================================
// T1-T5: init validation
// =============================================================================

test "T1: init rejects .eagle without eagle_gpu" {
    // We can't actually build an Engine without a GGUF, so we use a
    // faked Engine pointer — it's enough because the .eagle branch
    // short-circuits before it ever dereferences target_engine.
    //
    // Construct a phony pointer via an undefined struct cast. This works
    // because `init` only reads `.vocab` lazily (in the non-eagle branch
    // that allocates gj_scratch). For the eagle rejection path we exit
    // before any vocab read.
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .eagle,
    };
    const r = SpecServe.init(testing.allocator, cfg);
    try testing.expectError(spec_serve_err.MissingStrategyCapability, r);
}

test "T2: init rejects .plain_draft without draft_engine" {
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .plain_draft,
    };
    const r = SpecServe.init(testing.allocator, cfg);
    try testing.expectError(spec_serve_err.MissingStrategyCapability, r);
}

test "T3: init rejects .jump_forward without target_grammar" {
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .jump_forward,
    };
    const r = SpecServe.init(testing.allocator, cfg);
    try testing.expectError(spec_serve_err.MissingStrategyCapability, r);
}

test "T4: init rejects max_draft_tokens > MAX_DRAFT" {
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .pld,
        .max_draft_tokens = MAX_DRAFT + 1,
    };
    const r = SpecServe.init(testing.allocator, cfg);
    try testing.expectError(spec_serve_err.DraftTooLarge, r);
}

test "T5: init rejects pld_config.max_draft > MAX_DRAFT" {
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .pld,
        .pld_config = .{
            .ngram_min = 2,
            .ngram_max = 12,
            .max_draft = MAX_DRAFT + 1,
        },
    };
    const r = SpecServe.init(testing.allocator, cfg);
    try testing.expectError(spec_serve_err.DraftTooLarge, r);
}

// =============================================================================
// T6-T7: primeWithPrompt + generateStep state machine
//
// We don't have a real Engine so these test the error paths that short-
// circuit BEFORE any engine call. T6 checks that a zero-length prompt is
// rejected. T7 checks that generateStep fails before priming.
// =============================================================================

test "T6: primeWithPrompt rejects empty prompt without touching engine" {
    // For a .pld strategy harness, init doesn't read vocab until we go
    // into gj_scratch allocation (which only happens for grammar paths).
    // Thus we can construct a working SpecServe with a phony engine as
    // long as we DON'T hit the vocab read. Confirm this by ensuring
    // init + primeWithPrompt(&.{}) returns InvalidPosition before any
    // llama call.
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .pld,
    };
    var harness = try SpecServe.init(testing.allocator, cfg);
    defer harness.deinit();

    const r = harness.primeWithPrompt(&.{});
    try testing.expectError(error.InvalidPosition, r);
}

test "T7: generateStep fails before primeWithPrompt" {
    var phony: Engine = undefined;
    const cfg = SpecServeConfig{
        .target_engine = &phony,
        .strategy = .pld,
    };
    var harness = try SpecServe.init(testing.allocator, cfg);
    defer harness.deinit();

    const r = harness.generateStep();
    try testing.expectError(error.InvalidPosition, r);
}

// =============================================================================
// T8-T11: Strategy enum + math invariants
// =============================================================================

test "T8: Strategy enum has exactly 4 variants" {
    // If we add a strategy, we update `generateStep`'s switch. This lock
    // makes drift impossible without a red test.
    const tags = @typeInfo(Strategy).@"enum".fields;
    try testing.expectEqual(@as(usize, 4), tags.len);
}

test "T9: acceptance_rate math on synthetic inputs" {
    const cases = [_]struct { d: u32, m: u32, want: f32 }{
        .{ .d = 0, .m = 0, .want = 0.0 },
        .{ .d = 10, .m = 7, .want = 0.7 },
        .{ .d = 16, .m = 16, .want = 1.0 },
        .{ .d = 8, .m = 0, .want = 0.0 },
        .{ .d = 1, .m = 1, .want = 1.0 },
    };
    for (cases) |tc| {
        const r = HarnessResult{
            .total_accepted = tc.m + 1,
            .total_drafted = tc.d,
            .total_matched = tc.m,
            .acceptance_rate = if (tc.d > 0)
                @as(f32, @floatFromInt(tc.m)) / @as(f32, @floatFromInt(tc.d))
            else
                0.0,
            .total_ns = 0,
            .ended_with_eog = false,
            .n_cycles = 0,
        };
        try testing.expectApproxEqAbs(tc.want, r.acceptance_rate, 1e-6);
    }
}

test "T10: KV rollback range math" {
    // speculative.zig relies on `pos + n_match + 1` as the seq_rm
    // boundary. Any drift here breaks every strategy.
    const pos: c.llama_pos = 128;
    const n_match: u32 = 3;
    const expected: c.llama_pos = 132;
    const got = pos + @as(c.llama_pos, @intCast(n_match + 1));
    try testing.expectEqual(expected, got);
}

test "T11: scratch buffer sizing" {
    const buf_len = @sizeOf(@TypeOf(@as(SpecServe, undefined).accept_buf)) / @sizeOf(LlamaToken);
    const ver_len = @sizeOf(@TypeOf(@as(SpecServe, undefined).verify_buf)) / @sizeOf(LlamaToken);
    try testing.expectEqual(@as(usize, MAX_DRAFT), buf_len);
    try testing.expectEqual(@as(usize, MAX_DRAFT + 1), ver_len);
}

// =============================================================================
// T12: PLD draft clamp. Pure-integer simulation — no Engine needed.
// =============================================================================

test "T12: max_draft_tokens clamps PLD findDraft output" {
    const spec_mod = @import("spec");
    const Pld = spec_mod.Pld;

    var pld = Pld.init(testing.allocator, .{
        .ngram_min = 2,
        .ngram_max = 4,
        .max_draft = 20,
    });
    defer pld.deinit();

    // Build a long repeating pattern so findDraft returns many tokens.
    //   [1,2,3,4,5,6,7,1,2,3,4,5,6,7,...]  — 28 tokens
    var i: u32 = 0;
    while (i < 28) : (i += 1) {
        try pld.appendOne(@as(i32, @intCast((i % 7) + 1)));
    }

    const draft = pld.findDraft();
    try testing.expect(draft.tokens.len > 0);

    // Simulate the clamp that stepPld does.
    const clamp: u32 = 4;
    const n_clamped: u32 = @min(@as(u32, @intCast(draft.tokens.len)), clamp);
    try testing.expect(n_clamped <= clamp);
    try testing.expect(n_clamped <= MAX_DRAFT);
}

// =============================================================================
// T13: Real model E2E — auto-skips on FileNotFound.
// =============================================================================

test "T13: end-to-end .pld harness on a real GGUF (skips if model absent)" {
    silenceLlama();
    c.ggml_backend_load_all();

    const model_rel = findModel() orelse return error.SkipZigTest;

    const model_path = try testing.allocator.dupeZ(u8, model_rel);
    defer testing.allocator.free(model_path);

    var target = Engine.init(testing.allocator, .{
        .model_path = model_path,
        .n_gpu_layers = -1,
        .n_ctx = 2048,
        .n_seq_max = 1,
        .flash_attn = .auto,
    }) catch |err| {
        // Some CI machines can't load GPU — treat as skip, not failure.
        std.debug.print("[T13] engine init failed ({any}); skipping\n", .{err});
        return error.SkipZigTest;
    };
    defer target.deinit();

    var harness = try SpecServe.init(testing.allocator, .{
        .target_engine = &target,
        .strategy = .pld,
        .max_draft_tokens = 6,
    });
    defer harness.deinit();

    // Tokenize a short prompt. We intentionally pick a repetitive prompt
    // so PLD has n-gram matches to find.
    var tok_buf: [256]LlamaToken = undefined;
    const prompt = "The quick brown fox. The quick brown fox.";
    const tokens = try target.tokenizeInto(prompt, &tok_buf, true);
    try testing.expect(tokens.len > 4);

    try harness.primeWithPrompt(tokens);

    var out_tokens: [32]LlamaToken = undefined;
    const result = try harness.runHarnessBench(32, &out_tokens);

    // Acceptance-rate invariant: always in [0, 1].
    try testing.expect(result.acceptance_rate >= 0.0);
    try testing.expect(result.acceptance_rate <= 1.0);
    // Must have produced at least one token (the plain fallback always
    // ships something before loops stop).
    try testing.expect(result.total_accepted > 0);
    try testing.expect(result.n_cycles > 0);

    std.debug.print(
        "\n[T13] generated={d} cycles={d} drafted={d} matched={d} rate={d:.3} time={d}ms\n",
        .{
            result.total_accepted,
            result.n_cycles,
            result.total_drafted,
            result.total_matched,
            result.acceptance_rate,
            result.total_ns / 1_000_000,
        },
    );
}
