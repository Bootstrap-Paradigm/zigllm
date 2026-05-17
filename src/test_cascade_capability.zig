// test_cascade_capability.zig — Wave 7.3 wiring property tests for
// `src/http/arrows/cascade_admission.zig`.
//
// Why a separate barrel file:
//   Same pattern as `src/test_capability.zig` — the arrow lives under
//   `src/http/arrows/` and imports `kernel_capability`; this file
//   drives the arrow end-to-end using the real MfaProvider /
//   LlamaCppProvider / CpuProvider specs + a synthetic
//   `TestSupportsCascade` provider for the ok path.
//
// Coverage map (per research doc §6):
//   T_cap_1 · non-cascade request bypasses (identity; parity-safe).
//   T_cap_2 · cascade + MFA-only providers → 400 + structured body.
//   T_cap_3 · cascade + synthetic provider covers → ok pass-through.
//   T_cap_4 · header scanner returns true for every truthy shape.
//   T_cap_5 · error body schema pins exact bytes + anchor.
//   T_cap_6 · concurrent cascade + non-cascade no cross-contamination.
//   T_cap_7 · composes with andThen: ok and err branches both work.
//   T_cap_8 · CascadeErr.httpStatus == 400 (not 500, not 503).
//   (Extras: T_cap_9 f32 variant, T_cap_10 M1-Max full chain still null.)
//
// All tests are pure Zig + std; no HTTP, no llama.cpp, no model file.
// Match the dep-free discipline of other test-properties entries.

const std = @import("std");
const arrow = @import("arrow");
const cap = @import("kernel_capability");
const ca = @import("cascade_admission");

// =====================================================================
// Test Ctx and Request shapes.
// =====================================================================

/// Minimal Ctx satisfying the arrow's structural requirements. Nothing
/// else — extends cleanly via @hasField when a production Ctx adds
/// more fields.
const TestCtx = struct {
    cascade_requested: bool,
    cascade_numeric: cap.NumericClass,
};

/// Stand-in Request. Tests only need SOMETHING to pass through on the
/// ok path; the arrow doesn't read any Request fields today.
const TestReq = struct {
    n_prompt_tokens: u32,
    n_expected_gen: u32 = 0,
};

// =====================================================================
// Synthetic provider specs — prove the ok path is reachable.
// =====================================================================

/// A synthetic provider that DOES support cascade_attention_merge_states
/// for every numeric. Used to prove the arrow passes through when
/// capability is advertised. Must NOT be added to the real M1-Max
/// chain — the real chain's coverage is documented in capability.zig.
const test_supports_cascade_caps = [_]cap.CapabilityRow{
    .{
        .op = .cascade_attention_merge_states,
        .supported_numerics = &.{ .f16, .bf16, .f32 },
        .note = "test-only synthetic provider; exists to exercise the ok path",
    },
};

const TestSupportsCascadeSpec: cap.ProviderSpec = .{
    .name = "test_supports_cascade",
    .capabilities = &test_supports_cascade_caps,
    .upstream_ticket_url = null,
};

const TestSupportsCascade = cap.Provider(TestSupportsCascadeSpec);

// Real provider chain — M1 Max production order. Reference only; the
// task explicitly forbids editing capability.zig so we consume it
// as-is.
const RealChain = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };

// A chain that is guaranteed to have NO cascade support at f16.
// Included to make the T_cap_2 assertion explicit about which
// providers were queried.
const MfaOnlyChain = .{cap.MfaProvider};

// A chain that covers cascade at every numeric (test-only).
const SupportingChain = .{TestSupportsCascade};

// =====================================================================
// T_cap_1 — non-cascade request bypasses (identity).
// =====================================================================

test "T_cap_1: non-cascade request passes through as identity (parity-safe)" {
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, RealChain);
    var ctx = TestCtx{ .cascade_requested = false, .cascade_numeric = .f16 };
    const req = TestReq{ .n_prompt_tokens = 128, .n_expected_gen = 32 };

    const r = Gate(&ctx, req);

    try std.testing.expect(r.isOk());
    const out = r.unwrap();
    // The Request flows through byte-identical — same fields, same
    // values. Parity-preservation: test-serve-parity fixtures that
    // don't opt in see zero behavioral change.
    try std.testing.expectEqual(req.n_prompt_tokens, out.n_prompt_tokens);
    try std.testing.expectEqual(req.n_expected_gen, out.n_expected_gen);
}

// =====================================================================
// T_cap_2 — cascade + MFA-only providers → 400 with structured body.
// =====================================================================

test "T_cap_2: cascade + MFA-only providers → capability_not_available" {
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, MfaOnlyChain);
    var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f16 };
    const req = TestReq{ .n_prompt_tokens = 64 };

    const r = Gate(&ctx, req);

    try std.testing.expect(!r.isOk());
    try std.testing.expectEqual(ca.CascadeErr.capability_not_available, r.err);
    try std.testing.expectEqual(@as(u16, 400), r.err.httpStatus());

    // The error carries the documented gap URL.
    try std.testing.expectEqualStrings(
        "docs/capability_gaps.md#cascade-attention-merge-states",
        r.err.gapsDocUrl(),
    );
    try std.testing.expectEqualStrings(
        "cascade_attention_merge_states",
        r.err.capabilityTag(),
    );
}

// =====================================================================
// T_cap_3 — cascade + synthetic provider that supports → ok pass-through.
// =====================================================================

test "T_cap_3: cascade + supporting provider → ok with unchanged request" {
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, SupportingChain);
    var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f16 };
    const req = TestReq{ .n_prompt_tokens = 256, .n_expected_gen = 64 };

    const r = Gate(&ctx, req);

    try std.testing.expect(r.isOk());
    const out = r.unwrap();
    try std.testing.expectEqual(req.n_prompt_tokens, out.n_prompt_tokens);
    try std.testing.expectEqual(req.n_expected_gen, out.n_expected_gen);
}

// =====================================================================
// T_cap_4 — header scanner maps shapes correctly.
// =====================================================================

test "T_cap_4: header scanner accepts the four truthy spellings" {
    const Hdr = struct { name: []const u8, value: []const u8 };
    const shapes = [_]struct { name: []const u8, value: []const u8, want: bool }{
        // Canonical shape.
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "1", .want = true },
        // Case-insensitive name match.
        .{ .name = "x-zigllm-cascade-attention", .value = "1", .want = true },
        // Case-insensitive value.
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "TRUE", .want = true },
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "Yes", .want = true },
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "on", .want = true },
        // Trimmed whitespace.
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "  1  ", .want = true },
        // Explicit falsy values: header present but opted-out.
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "0", .want = false },
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "false", .want = false },
        .{ .name = "X-Zigllm-Cascade-Attention", .value = "no", .want = false },
        // Unrelated headers — must not accidentally match.
        .{ .name = "X-Zigllm-Other", .value = "1", .want = false },
        .{ .name = "Authorization", .value = "Bearer 1", .want = false },
    };

    for (shapes, 0..) |s, i| {
        const one = [_]Hdr{.{ .name = s.name, .value = s.value }};
        const got = ca.isCascadeRequested(&one);
        if (got != s.want) {
            std.debug.print("T_cap_4 shape {d}: name={s} value={s} want={} got={}\n", .{ i, s.name, s.value, s.want, got });
            return error.HeaderMismatch;
        }
    }
}

// =====================================================================
// T_cap_5 — error body is exact bytes.
// =====================================================================

test "T_cap_5: renderErrorBody pins the schema byte-exact" {
    var buf: [256]u8 = undefined;
    const body = try ca.renderErrorBody(.capability_not_available, &buf);

    const expected =
        "{\"error\":\"capability_not_available\"," ++
        "\"capability\":\"cascade_attention_merge_states\"," ++
        "\"gaps_doc\":\"docs/capability_gaps.md#cascade-attention-merge-states\"}";
    try std.testing.expectEqualStrings(expected, body);

    // Downstream assertions: every field is present, and the gap doc
    // URL is the exact anchor documented in docs/capability_gaps.md.
    try std.testing.expect(std.mem.indexOf(u8, body, "\"error\":\"capability_not_available\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"capability\":\"cascade_attention_merge_states\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "docs/capability_gaps.md#cascade-attention-merge-states") != null);
}

// =====================================================================
// T_cap_6 — concurrent cascade + non-cascade alternating calls.
// =====================================================================

test "T_cap_6: alternating cascade + non-cascade calls do not cross-contaminate" {
    // The arrow is stateless. Alternate opt-in/opt-out 10 times on the
    // SAME Ctx (mutated between calls). Each call's verdict must match
    // its current `cascade_requested` value, not any prior call's.
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, MfaOnlyChain);
    var ctx = TestCtx{ .cascade_requested = false, .cascade_numeric = .f16 };
    const req = TestReq{ .n_prompt_tokens = 16 };

    var i: usize = 0;
    while (i < 10) : (i += 1) {
        ctx.cascade_requested = (i % 2 == 0);
        const r = Gate(&ctx, req);
        if (ctx.cascade_requested) {
            // Even iterations opt in; MFA-only has no cascade support.
            try std.testing.expect(!r.isOk());
            try std.testing.expectEqual(ca.CascadeErr.capability_not_available, r.err);
        } else {
            try std.testing.expect(r.isOk());
        }
    }
}

// =====================================================================
// T_cap_7 — compose under andThen; the arrow respects algebraic laws.
// =====================================================================

test "T_cap_7: composes under andThen (ok path + short-circuit)" {
    // Simulate a tiny pipeline: T_pre (synthesizes Request) → cascade
    // gate → T_post (observes the Request reached it).
    const Sentinel = struct {
        var post_calls: u32 = 0;
    };

    const T_pre = struct {
        fn pre(ctx: *TestCtx, input: u32) arrow.Result(TestReq, ca.CascadeErr) {
            _ = ctx;
            return .{ .ok = .{ .n_prompt_tokens = input } };
        }
    }.pre;

    const T_post = struct {
        fn post(ctx: *TestCtx, req: TestReq) arrow.Result(u32, ca.CascadeErr) {
            _ = ctx;
            Sentinel.post_calls += 1;
            return .{ .ok = req.n_prompt_tokens * 2 };
        }
    }.post;

    // Case (a) — ok path flows all the way through T_post.
    {
        Sentinel.post_calls = 0;
        const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, SupportingChain);
        const step1 = comptime arrow.andThen(TestCtx, u32, TestReq, TestReq, ca.CascadeErr, T_pre, Gate);
        const step2 = comptime arrow.andThen(TestCtx, u32, TestReq, u32, ca.CascadeErr, step1, T_post);

        var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f16 };
        const r = step2(&ctx, 16);
        try std.testing.expect(r.isOk());
        try std.testing.expectEqual(@as(u32, 32), r.unwrap());
        try std.testing.expectEqual(@as(u32, 1), Sentinel.post_calls);
    }

    // Case (b) — err short-circuits; T_post must NOT run.
    {
        Sentinel.post_calls = 0;
        const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, MfaOnlyChain);
        const step1 = comptime arrow.andThen(TestCtx, u32, TestReq, TestReq, ca.CascadeErr, T_pre, Gate);
        const step2 = comptime arrow.andThen(TestCtx, u32, TestReq, u32, ca.CascadeErr, step1, T_post);

        var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f16 };
        const r = step2(&ctx, 16);
        try std.testing.expect(!r.isOk());
        try std.testing.expectEqual(ca.CascadeErr.capability_not_available, r.err);
        try std.testing.expectEqual(@as(u32, 0), Sentinel.post_calls);
    }
}

// =====================================================================
// T_cap_8 — structural status-code discipline.
// =====================================================================

test "T_cap_8: CascadeErr.httpStatus == 400 (not 500, not 503)" {
    try std.testing.expectEqual(@as(u16, 400), ca.CascadeErr.capability_not_available.httpStatus());
    // And the distinct axes: 503 would mean over-capacity (T2's job);
    // 500 would mean a bug. Neither applies here.
    try std.testing.expect(ca.CascadeErr.capability_not_available.httpStatus() != 500);
    try std.testing.expect(ca.CascadeErr.capability_not_available.httpStatus() != 503);
}

// =====================================================================
// Extras (within the "≥6 property tests" spec — total now 10).
// =====================================================================

test "T_cap_9: cascade + f32 on the real M1-Max chain routes to CPU (queryFirst non-null)" {
    // The CpuProvider advertises cascade_attention_merge_states for f32
    // via the pure-Zig reference. On the full M1-Max chain at f32 the
    // arrow should ok-pass-through (CPU provider claims support).
    //
    // This test intentionally does NOT assert that the CPU path is
    // actually taken at serve time — that's a future commit's problem
    // (no kernel dispatch is wired today). It only asserts the
    // capability query returns non-null, which is what the arrow
    // reads.
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, RealChain);
    var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f32 };
    const req = TestReq{ .n_prompt_tokens = 64 };
    const r = Gate(&ctx, req);
    try std.testing.expect(r.isOk());
}

test "T_cap_10: cascade + f16 on the real M1-Max chain rejects (no provider covers)" {
    // f16 cascade: MFA no, llama.cpp no, CPU no (CPU is f32 only).
    // queryFirst returns null; arrow returns .err.
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, RealChain);
    var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f16 };
    const req = TestReq{ .n_prompt_tokens = 64 };
    const r = Gate(&ctx, req);
    try std.testing.expect(!r.isOk());
    try std.testing.expectEqual(ca.CascadeErr.capability_not_available, r.err);
}

test "T_cap_11: bf16 cascade on M1-Max is also a structural 400" {
    // bf16 is the other GPU numeric class. Same gap, same 400.
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, RealChain);
    var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .bf16 };
    const req = TestReq{ .n_prompt_tokens = 64 };
    const r = Gate(&ctx, req);
    try std.testing.expect(!r.isOk());
    try std.testing.expectEqual(@as(u16, 400), r.err.httpStatus());
}

test "T_cap_12: determinism: repeated calls yield identical verdicts" {
    // The arrow is deterministic: same ctx + same Request → same
    // outcome across 32 calls. Guards against accidental
    // state-per-call mutation.
    const Gate = comptime ca.cascadeAdmissionArrow(TestCtx, TestReq, MfaOnlyChain);
    var ctx = TestCtx{ .cascade_requested = true, .cascade_numeric = .f16 };
    const req = TestReq{ .n_prompt_tokens = 32 };
    var i: usize = 0;
    while (i < 32) : (i += 1) {
        const r = Gate(&ctx, req);
        try std.testing.expect(!r.isOk());
        try std.testing.expectEqual(ca.CascadeErr.capability_not_available, r.err);
    }
}
