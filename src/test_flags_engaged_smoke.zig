// test_flags_engaged_smoke.zig — Wave Flag-Engage Phase 2 smoke gate.
//
// =====================================================================
// What this is
// =====================================================================
//
// Three feature flags landed across Waves 6.C5, 7.1.B, 8.1.B. Per
// `docs/flag_engage_research_2026_04_19.md`, Phase 2 flips ONLY
// `use_arrow_pipeline` (the one flag whose new default has a real
// production engagement path wired today). The other two flags
// (`use_chat_lifecycle`, `use_grammar_cache`) were already shipped
// with `true` defaults; their production engagement is gated on
// downstream wiring (Wave 9/10) that intentionally does not land here.
//
// This smoke test is the post-flip safety belt:
//
//   1. Asserts the two externally-importable flag defaults
//      (`PipelineConfig.use_chat_lifecycle`, `GrammarCache.use_grammar_cache`)
//      remain true. The third (`ServeConfig.use_arrow_pipeline`) is
//      pinned by an in-file test in `src/modes/serve.zig` (which
//      cannot be safely imported here without dragging in the entire
//      C dep chain).
//
//   2. Drives `bootstrap.runViaLease` with a synthetic inner that
//      returns `.streaming`, verifies the LeaseWrap jacket actually
//      counts the request through entered+completed counters AND
//      writes evidence. This is the engagement path that flipping
//      `use_arrow_pipeline = true` activates in production.
//
//   3. Drives `bootstrap.runArrowPipeline` with a malformed body to
//      exercise the runtime path that BOTH `use_chat_lifecycle` AND
//      `use_grammar_cache` flags gate. Confirms the test-side wiring
//      stays green so a future Wave 10 production routing inherits
//      a proven gate.
//
// =====================================================================
// How to run
// =====================================================================
//
//   zig build test-flags-engaged-smoke    (wired in build.zig)
//
// =====================================================================
// What this test is NOT
// =====================================================================
//
//   - NOT a replacement for `test-serve-parity` (which gates the
//     LeaseWrap jacket's bit-identity invariant on a 100-request
//     corpus).
//   - NOT an HTTP-level smoke (that's `zig build serve-test`).
//   - NOT a benchmark (that's `zig build bench-*`).
//
// =====================================================================
// Module-boundary note
// =====================================================================
//
// This file lives at `src/` so `serve/bootstrap.zig`'s relative `..`
// imports resolve. Same pattern as `src/test_chat_lifecycle_wire.zig`.
// `bootstrap`, `pipeline`, `grammar` are imported relatively; `trace`
// is named (matching how `serve/bootstrap.zig` imports it, so the two
// paths resolve to the same module instance — Zig 0.15 "file in two
// modules" rule).

const std = @import("std");
const testing = std.testing;

const bootstrap = @import("serve/bootstrap.zig");
const trace = @import("trace");
const http_pipeline = @import("http/pipeline.zig");
const grammar_arrow = @import("http/arrows/grammar.zig");

// =====================================================================
// Test 1 — flag defaults (externally importable subset).
// =====================================================================
//
// `ServeConfig.use_arrow_pipeline` default is pinned by an in-file
// test inside `src/modes/serve.zig` (it cannot be safely imported here
// without dragging in the C dep chain). The two flags below ARE
// externally importable.

test "FE.D2 PipelineConfig.use_chat_lifecycle defaults to TRUE (Wave 8.1.B landed)" {
    const cfg: bootstrap.PipelineConfig = .{};
    try testing.expect(cfg.use_chat_lifecycle);
}

test "FE.D3 GrammarCache shim default-construct: use_grammar_cache TRUE, v2 fields null" {
    // Default-construct a shim with the minimum required fields. The three
    // Wave 7.1.B-added fields default to (null, null, true) per
    // src/http/arrows/grammar.zig:233-270.
    var stats: u64 = 0;
    const dummy_compile = struct {
        fn f(
            _: *anyopaque,
            _: *const grammar_arrow.Vocab,
            _: []const u8,
            _: []const u8,
        ) ?*grammar_arrow.Sampler {
            return null;
        }
    }.f;

    var dummy_ctx: u8 = 0;
    const cache: grammar_arrow.GrammarCache = .{
        .ctx_ptr = @ptrCast(&dummy_ctx),
        .compile_fn = dummy_compile,
        .stats_calls = &stats,
        // The three Wave 7.1.B fields default — we DO NOT set them
        // explicitly, the test asserts the defaults.
    };

    try testing.expect(cache.use_grammar_cache);
    try testing.expect(cache.v2_cache == null);
    try testing.expect(cache.v2_lookup_insert_fn == null);
}

// =====================================================================
// Test 2 — runViaLease engagement: the production path that
// `use_arrow_pipeline = true` activates.
// =====================================================================

const FakeInnerCtx = struct {
    invocations: u32 = 0,
};

const FakeInnerOutcome = union(enum) {
    streaming: void,
    failure: void,
};

fn fakeInnerOk(_: FakeInnerCtx, _: void) FakeInnerOutcome {
    // Ctx is by-value (runViaLease takes Ctx not *Ctx) so we cannot
    // observe an invocation counter through the wrap. We pin the
    // wrap behavior via state.snapshot() metrics instead.
    return .{ .streaming = {} };
}

fn fakeInnerErr(_: FakeInnerCtx, _: void) FakeInnerOutcome {
    return .{ .failure = {} };
}

fn classifyFakeOutcome(o: FakeInnerOutcome) bootstrap.OutcomeClass {
    return .{
        .is_ok = o == .streaming,
        .accounting = .{ .tokens_used = 7, .wall_ms_used = 3, .pages_used = 1 },
    };
}

fn engageEvidencePath(buf: []u8, label: []const u8) []u8 {
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFF_FFFF_FFFF_FFFF));
    const r = prng.random().int(u64);
    return std.fmt.bufPrint(
        buf,
        "/tmp/flags_engaged_{s}_{x:0>16}.ndjson",
        .{ label, r },
    ) catch unreachable;
}

test "FE.E1 runViaLease engaged: ok inner increments entered+completed, writes evidence" {
    var path_buf: [256]u8 = undefined;
    const path = engageEvidencePath(&path_buf, "e1");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();

    const out = bootstrap.runViaLease(
        &state,
        FakeInnerCtx,
        void,
        FakeInnerOutcome,
        fakeInnerOk,
        classifyFakeOutcome,
        FakeInnerCtx{},
        {},
    );

    try testing.expect(out == .streaming);

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 1), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 1), snap.wrap.completed);
    try testing.expectEqual(@as(u64, 0), snap.wrap.aborted);

    // Evidence sink was opened on first request and at minimum wrote
    // request_entered + lease_completed (≥2 events).
    try testing.expect(snap.sink != null);
    try testing.expect(snap.sink.?.events_written >= 2);
}

test "FE.E2 runViaLease engaged: err inner increments entered+aborted, writes evidence" {
    var path_buf: [256]u8 = undefined;
    const path = engageEvidencePath(&path_buf, "e2");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();

    const out = bootstrap.runViaLease(
        &state,
        FakeInnerCtx,
        void,
        FakeInnerOutcome,
        fakeInnerErr,
        classifyFakeOutcome,
        FakeInnerCtx{},
        {},
    );

    try testing.expect(out == .failure);

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 1), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 0), snap.wrap.completed);
    try testing.expectEqual(@as(u64, 1), snap.wrap.aborted);

    try testing.expect(snap.sink != null);
    try testing.expect(snap.sink.?.events_written >= 2);
}

test "FE.E3 runViaLease disabled: pure pass-through, no evidence, no metrics" {
    // Disabled-flag invariant: if an operator overrides
    // ServeConfig.use_arrow_pipeline back to false (CLI override or
    // future build option), runViaLease degrades to a pure pass-through.
    // This guards the rollback path.
    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = false,
        .evidence_path = "/tmp/flags_engaged_unused.ndjson",
    });
    defer state.deinit();

    const out = bootstrap.runViaLease(
        &state,
        FakeInnerCtx,
        void,
        FakeInnerOutcome,
        fakeInnerOk,
        classifyFakeOutcome,
        FakeInnerCtx{},
        {},
    );

    try testing.expect(out == .streaming);

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 0), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 0), snap.wrap.completed);
    try testing.expectEqual(@as(u64, 0), snap.wrap.aborted);
    try testing.expect(snap.sink == null);
}

// =====================================================================
// Test 3 — runArrowPipeline engagement: where use_chat_lifecycle and
// use_grammar_cache flags become effective.
// =====================================================================
//
// Today serve.zig does NOT route production traffic through
// runArrowPipeline — that's Wave 10. But this test-call-site proves
// the engagement path stays green so when production routing lands, the
// flags engage cleanly.

test "FE.A1 runArrowPipeline engaged: T1 err produces chat_lifecycle_* evidence" {
    var path_buf: [256]u8 = undefined;
    const path = engageEvidencePath(&path_buf, "a1");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
        // use_chat_lifecycle defaults to true; we don't override.
    });
    defer state.deinit();

    // PipelineCtx with empty vtables — T1 trips on malformed body
    // BEFORE any vtable is consulted. Same pattern W11 uses in
    // src/test_chat_lifecycle_wire.zig.
    var trace_buf = try trace.TraceBuffer.init(testing.allocator, 64);
    defer trace_buf.deinit(testing.allocator);

    var token_buf: [8]i32 = undefined;
    var ctx: http_pipeline.PipelineCtx = .{
        .trace = &trace_buf,
        .span_id = 99,
        .token_buf = &token_buf,
    };

    const body = "not-an-http-request";
    const out = bootstrap.runArrowPipeline(&state, &ctx, body, .{});
    try testing.expect(out == .err);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var read_buf: [4096]u8 = undefined;
    const n = try f.readAll(&read_buf);
    const body_text = read_buf[0..n];

    // Wave 6 baseline events present:
    try testing.expect(std.mem.indexOf(u8, body_text, "\"kind\":\"request_entered\"") != null);
    try testing.expect(std.mem.indexOf(u8, body_text, "\"kind\":\"lease_aborted\"") != null);
    // Wave 8.1.B chat_lifecycle events present (proves use_chat_lifecycle
    // default IS engaged in this code path):
    try testing.expect(std.mem.indexOf(u8, body_text, "\"kind\":\"chat_lifecycle_transition\"") != null);
    try testing.expect(std.mem.indexOf(u8, body_text, "\"kind\":\"chat_lifecycle_completed\"") != null);
}

// =====================================================================
// Test 4 — meta-assertion: bootstrap + grammar defaults remain aligned.
// =====================================================================
//
// Catch a future commit that flips one default but not another in a way
// that creates an unintended dependency surprise. (ServeConfig's flag
// is asserted by an in-file test in src/modes/serve.zig; see
// `test "FE.D1 ServeConfig.use_arrow_pipeline ..."` there.)

test "FE.M1 post-flip meta: bootstrap + grammar flags both default TRUE" {
    const pc: bootstrap.PipelineConfig = .{};

    var stats: u64 = 0;
    const dummy_compile = struct {
        fn f(
            _: *anyopaque,
            _: *const grammar_arrow.Vocab,
            _: []const u8,
            _: []const u8,
        ) ?*grammar_arrow.Sampler {
            return null;
        }
    }.f;
    var dummy_ctx: u8 = 0;
    const gc: grammar_arrow.GrammarCache = .{
        .ctx_ptr = @ptrCast(&dummy_ctx),
        .compile_fn = dummy_compile,
        .stats_calls = &stats,
    };

    try testing.expect(pc.use_chat_lifecycle);
    try testing.expect(gc.use_grammar_cache);
}
