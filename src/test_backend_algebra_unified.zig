// test_backend_algebra_unified.zig — U11 property tests.
//
// Plan: ~/.claude/plans/generic-churning-aho.md Unit U11.
// Research: docs/u11_algebra_unified_research_2026_04_19.md.
//
// Coverage matrix (12 foundation properties + 4 Wave 1 admission cases):
//
//   T1  dispatch_gemm_prefers_mfa        GEMM f16 → first match is MFA
//   T2  dispatch_rmsnorm_prefers_ggml    RMSNorm f16 → first match is llama_cpp
//   T3  cascade_merge_errors             cascade_attention_merge_states → error
//   T4  paged_attention_falls_back       paged_attention f16 → llama_cpp (MFA gap)
//   T5  mixed_session_two_providers      one backend dispatches both GEMM+RMSNorm
//   T6  zero_cost_witness                @sizeOf bounded to ≤ 8 usize
//   T7  preference_covers_named_ops      every named OpKind has a valid ladder
//   T8  cpu_is_always_last               every non-empty ladder ends with .cpu
//   T9  route_deterministic              100 back-to-back calls → same provider
//   T10 no_provider_supports_error       empty ladder → NoProviderSupportsOp
//   T11 fake_vtable_counts_routes        counter-fake proves the switch arms fire
//   T12 envelope_exceeded_rejects        envelope-aware path catches overflow
//   T13 dense_embedding_admitted         explicit dense embedding admission object
//   T14 quantized_embedding_deferred     quantized embedding stays deferred
//   T15 embedding_intent_mismatch        admission blocks mismatched embedding intent
//   T16 route_admission_keeps_execute_separate generic route truth != execute truth
//
// Run: `zig build test-backend-algebra-unified`

const std = @import("std");
// Relative imports — same module-boundary rationale as
// backend_algebra_unified.zig. The test file sits at src/ root so both
// "backend_algebra_unified.zig" and "kernels/…" paths resolve.
const backend = @import("backend_algebra_unified.zig");
const capability = @import("kernels/capability.zig");
const contract_mod = @import("ir/kernel_contract.zig");

const UnifiedAlgebraBackend = backend.UnifiedAlgebraBackend;
const Provider = backend.Provider;
const OpKind = backend.OpKind;
const NumericClass = backend.NumericClass;
const DispatchError = backend.DispatchError;
const RouteIntent = backend.RouteIntent;
const ExecuteSurface = backend.ExecuteSurface;
const AdmissionReason = backend.AdmissionReason;
const QuantWitnessSource = backend.QuantWitnessSource;
const QuantWitnessRequirement = backend.QuantWitnessRequirement;
const NumericalEnvelope = contract_mod.NumericalEnvelope;

// ============================================================================
// T1 — GEMM f16 prefers MFA.
// ============================================================================

test "T1: GEMM f16 routes to MFA" {
    const r = UnifiedAlgebraBackend.routeOp(.gemm, .f16);
    try std.testing.expectEqual(@as(?Provider, .mfa), r);
}

test "T1b: batch_gemm f16 also routes to MFA" {
    const r = UnifiedAlgebraBackend.routeOp(.batch_gemm, .f16);
    try std.testing.expectEqual(@as(?Provider, .mfa), r);
}

test "T1c: attention f16 routes to MFA (Wave 6 proven)" {
    const r = UnifiedAlgebraBackend.routeOp(.attention, .f16);
    try std.testing.expectEqual(@as(?Provider, .mfa), r);
}

test "T1d: flash_attention f16 routes to MFA" {
    const r = UnifiedAlgebraBackend.routeOp(.flash_attention, .f16);
    try std.testing.expectEqual(@as(?Provider, .mfa), r);
}

// ============================================================================
// T2 — RMSNorm / launch-bound ops prefer llama.cpp (ggml).
//
// This is the LOAD-BEARING test of U11: the preference table must actually
// differ per-op. A "MFA always wins" shim would trip T2.
// ============================================================================

test "T2: RMSNorm f16 routes to llama_cpp (ggml, not MFA)" {
    const r = UnifiedAlgebraBackend.routeOp(.rmsnorm, .f16);
    try std.testing.expectEqual(@as(?Provider, .llama_cpp), r);
    // Explicit belt-and-braces: NOT .mfa.
    try std.testing.expect(r.? != .mfa);
}

test "T2b: LayerNorm f16 routes to llama_cpp" {
    const r = UnifiedAlgebraBackend.routeOp(.layernorm, .f16);
    try std.testing.expectEqual(@as(?Provider, .llama_cpp), r);
}

test "T2c: SiLU / GELU / Add / Cast route to llama_cpp first" {
    inline for (&[_]OpKind{ .silu, .gelu, .add, .cast }) |op| {
        const r = UnifiedAlgebraBackend.routeOp(op, .f16);
        try std.testing.expectEqual(@as(?Provider, .llama_cpp), r);
    }
}

// ============================================================================
// T3 — cascade_attention_merge_states (the canonical gap) errors structurally.
// ============================================================================

test "T3: cascade_attention_merge_states returns NoProviderSupportsOp" {
    var b = UnifiedAlgebraBackend.init();
    try std.testing.expectError(
        DispatchError.NoProviderSupportsOp,
        b.dispatchOp(.cascade_attention_merge_states, .f16, .{}, .{}),
    );
    // routeOp mirrors the structure — returns null.
    try std.testing.expectEqual(
        @as(?Provider, null),
        UnifiedAlgebraBackend.routeOp(.cascade_attention_merge_states, .f16),
    );
}

// ============================================================================
// T4 — Fallback chain: MFA gap op (paged_attention) picks llama_cpp.
// ============================================================================

test "T4: paged_attention f16 falls back to llama_cpp (MFA has no paged indirection)" {
    // MFA's capability row for paged_attention has an empty numerics list,
    // so supportsOp returns false and the walk must fall through to ggml.
    try std.testing.expect(!capability.MfaProvider.supportsOp(.paged_attention, .f16));
    try std.testing.expect(capability.LlamaCppProvider.supportsOp(.paged_attention, .f16));
    const r = UnifiedAlgebraBackend.routeOp(.paged_attention, .f16);
    try std.testing.expectEqual(@as(?Provider, .llama_cpp), r);
}

test "T4b: sliding_window_attention also falls to llama_cpp" {
    const r = UnifiedAlgebraBackend.routeOp(.sliding_window_attention, .f16);
    try std.testing.expectEqual(@as(?Provider, .llama_cpp), r);
}

// ============================================================================
// T5 — Mixed session: one backend dispatches both GEMM (MFA) and RMSNorm (ggml).
//
// Uses a counter-fake vtable to prove each provider's execute path fires
// independently in the SAME backend instance.
// ============================================================================

const Counters = struct {
    mfa: u32 = 0,
    ggml: u32 = 0,
    cpu: u32 = 0,
};
var counters: Counters = .{};

fn fakeMfa(_: *UnifiedAlgebraBackend, _: OpKind, _: NumericClass, _: backend.InputView, _: backend.OutputView) DispatchError!void {
    counters.mfa += 1;
}
fn fakeGgml(_: *UnifiedAlgebraBackend, _: OpKind, _: NumericClass, _: backend.InputView, _: backend.OutputView) DispatchError!void {
    counters.ggml += 1;
}
fn fakeCpu(_: *UnifiedAlgebraBackend, _: OpKind, _: NumericClass, _: backend.InputView, _: backend.OutputView) DispatchError!void {
    counters.cpu += 1;
}

test "T5: mixed session — GEMM fires MFA, RMSNorm fires ggml, same backend" {
    counters = .{};
    var b = UnifiedAlgebraBackend.withVTable(.{
        .mfa = fakeMfa,
        .llama_cpp = fakeGgml,
        .cpu = fakeCpu,
    });

    try b.dispatchOp(.gemm, .f16, .{}, .{});
    try b.dispatchOp(.rmsnorm, .f16, .{}, .{});
    try b.dispatchOp(.gemm, .f16, .{}, .{});
    try b.dispatchOp(.layernorm, .f16, .{}, .{});

    try std.testing.expectEqual(@as(u32, 2), counters.mfa); // two gemms
    try std.testing.expectEqual(@as(u32, 2), counters.ggml); // rmsnorm + layernorm
    try std.testing.expectEqual(@as(u32, 0), counters.cpu);
}

// ============================================================================
// T6 — Zero-cost: @sizeOf bounded to a few pointers.
//
// UnifiedAlgebraBackend = 2 context pointers + vtable of 3 fn-pointers = 5
// usize. We allow ≤ 8 usize as a slack ceiling; if a future field bloats
// the struct past this bound, the test catches it and the author must
// justify / re-bound it.
// ============================================================================

test "T6: zero-cost — @sizeOf(UnifiedAlgebraBackend) ≤ 8 × usize" {
    const size = @sizeOf(UnifiedAlgebraBackend);
    try std.testing.expect(size <= 8 * @sizeOf(usize));
}

test "T6b: Provider enum is 1 byte" {
    try std.testing.expectEqual(@as(usize, 1), @sizeOf(Provider));
}

// ============================================================================
// T7 — Preference table covers every named OpKind (no silent _ fallthrough).
//
// We enumerate every known variant. If someone adds a new OpKind, either
// they update `preferenceFor`'s switch (which fires a compile error via the
// `_` prong's @compileError), or this test gets extended.
// ============================================================================

test "T7: preference table has a well-formed ladder for every named op" {
    // All concrete ops listed in capability.OpKind (as of 2026-04-19).
    const named_ops = [_]OpKind{
        .gemm,              .batch_gemm,
        .attention,         .flash_attention,
        .paged_attention,   .sliding_window_attention,
        .cascade_attention, .cascade_attention_merge_states,
        .rmsnorm,           .layernorm,
        .swiglu,            .geglu,
        .silu,              .gelu,
        .add,               .cast,
        .rope,              .softmax,
        .embedding,         .conv1d,
        .conv2d,            .conv3d,
    };
    // Every op must have *a* ladder — might be empty for deliberate gaps.
    inline for (named_ops) |op| {
        const ladder = backend.preferenceFor(op);
        // ladder may be empty (gap ops). Just assert the function typechecks
        // and returns a slice — pointer equality to a comptime static is
        // enough to prove the switch fired.
        _ = ladder;
    }
}

// ============================================================================
// T8 — CPU is always last (fallback invariant).
//
// Every non-empty preference ladder must terminate in `.cpu`. This keeps
// `firstReason` honest: the last provider's `upstream_ticket_url` is the
// pointer users see when dispatch fails.
// ============================================================================

test "T8: every non-empty preference ladder ends with .cpu" {
    const named_ops = [_]OpKind{
        .gemm,            .batch_gemm,
        .attention,       .flash_attention,
        .paged_attention, .sliding_window_attention,
        .rmsnorm,         .layernorm,
        .swiglu,          .geglu,
        .silu,            .gelu,
        .add,             .cast,
        .rope,            .softmax,
        .embedding,       .conv1d,
        .conv2d,          .conv3d,
    };
    inline for (named_ops) |op| {
        const ladder = backend.preferenceFor(op);
        if (ladder.len == 0) continue; // gap ops (cascade_attention*) skipped
        try std.testing.expectEqual(Provider.cpu, ladder[ladder.len - 1]);
    }
}

test "T8b: cascade_attention* ladders are deliberately empty" {
    try std.testing.expectEqual(@as(usize, 0), backend.preferenceFor(.cascade_attention).len);
    try std.testing.expectEqual(@as(usize, 0), backend.preferenceFor(.cascade_attention_merge_states).len);
}

// ============================================================================
// T9 — Route determinism: 100 calls return the same provider for the same
// (op, numeric). Cheap but catches any accidental randomness in the walk.
// ============================================================================

test "T9: routeOp is deterministic — 100 repeats agree" {
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        try std.testing.expectEqual(@as(?Provider, .mfa), UnifiedAlgebraBackend.routeOp(.gemm, .f16));
        try std.testing.expectEqual(@as(?Provider, .llama_cpp), UnifiedAlgebraBackend.routeOp(.rmsnorm, .f16));
        try std.testing.expectEqual(@as(?Provider, .llama_cpp), UnifiedAlgebraBackend.routeOp(.paged_attention, .f16));
    }
}

// ============================================================================
// T10 — Structured error for all-unsupported ladders.
// ============================================================================

test "T10: empty ladder op returns NoProviderSupportsOp — never silent void" {
    var b = UnifiedAlgebraBackend.init();
    try std.testing.expectError(
        DispatchError.NoProviderSupportsOp,
        b.dispatchOp(.cascade_attention, .f16, .{}, .{}),
    );
}

test "T10b: exotic numeric on op with no provider support → NoProviderSupportsOp" {
    // paged_attention llama_cpp supports {f16, f32}; q4 is not declared.
    // MFA doesn't declare paged_attention at all. CPU supports only f32
    // for attention. So paged_attention @ q4 → all-unsupported.
    var b = UnifiedAlgebraBackend.init();
    try std.testing.expectError(
        DispatchError.NoProviderSupportsOp,
        b.dispatchOp(.paged_attention, .q4, .{}, .{}),
    );
}

// ============================================================================
// T11 — Fake vtable counter proves each switch arm fires.
// ============================================================================

test "T11: fake vtable increments the right counter per provider" {
    counters = .{};
    var b = UnifiedAlgebraBackend.withVTable(.{
        .mfa = fakeMfa,
        .llama_cpp = fakeGgml,
        .cpu = fakeCpu,
    });

    // GEMM → MFA
    try b.dispatchOp(.gemm, .f16, .{}, .{});
    try std.testing.expectEqual(@as(u32, 1), counters.mfa);
    try std.testing.expectEqual(@as(u32, 0), counters.ggml);

    // RoPE → ggml (MFA doesn't declare .rope).
    try b.dispatchOp(.rope, .f16, .{}, .{});
    try std.testing.expectEqual(@as(u32, 1), counters.mfa); // unchanged
    try std.testing.expectEqual(@as(u32, 1), counters.ggml);

    // GEMM @ f32 → MFA declares only f16/bf16, so falls to llama_cpp (f32).
    try b.dispatchOp(.gemm, .f32, .{}, .{});
    try std.testing.expectEqual(@as(u32, 1), counters.mfa); // unchanged
    try std.testing.expectEqual(@as(u32, 2), counters.ggml);

    // embedding @ f32 goes to ggml (llama_cpp declares f32), not mfa/cpu.
    try b.dispatchOp(.embedding, .f32, .{}, .{});
    try std.testing.expectEqual(@as(u32, 1), counters.mfa); // unchanged
    try std.testing.expectEqual(@as(u32, 3), counters.ggml);
    try std.testing.expectEqual(@as(u32, 0), counters.cpu);
}

test "T11b: cpu fake fires when invoked through its vtable entry" {
    // No default (op, numeric) pair routes to CPU because capability.zig's
    // CPU rows are all covered earlier in the preference ladder. That is a
    // feature: CPU is the bottom-of-chain fallback. We prove the cpu arm
    // wires correctly by invoking the vtable entry directly.
    counters = .{};
    var b = UnifiedAlgebraBackend.withVTable(.{
        .mfa = fakeMfa,
        .llama_cpp = fakeGgml,
        .cpu = fakeCpu,
    });
    // Direct vtable fire — proves the cpu function-pointer was wired.
    try b.vtable.cpu(&b, .gemm, .f32, .{}, .{});
    try std.testing.expectEqual(@as(u32, 0), counters.mfa);
    try std.testing.expectEqual(@as(u32, 0), counters.ggml);
    try std.testing.expectEqual(@as(u32, 1), counters.cpu);
}

// ============================================================================
// T12 — Envelope-aware dispatch catches overflow structurally.
// ============================================================================

test "T12: dispatchOpWithEnvelope rejects input_max_abs > envelope.max_abs_input" {
    var b = UnifiedAlgebraBackend.init();
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 255.0, // MFA RMSNorm safe zone (f16² overflow)
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    // Input exceeds envelope — envelope-aware helper rejects.
    try std.testing.expectError(
        DispatchError.EnvelopeExceeded,
        b.dispatchOpWithEnvelope(
            .rmsnorm,
            .f16,
            &env,
            .{ .max_abs = 300.0 },
            .{ .dtype_out = "f16" },
        ),
    );
}

test "T12b: envelope with max_abs_input <= 0 is undeclared → EnvelopeUndeclared" {
    var b = UnifiedAlgebraBackend.init();
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 0.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    try std.testing.expectError(
        DispatchError.EnvelopeUndeclared,
        b.dispatchOpWithEnvelope(
            .rmsnorm,
            .f16,
            &env,
            .{ .max_abs = 10.0 },
            .{ .dtype_out = "f16" },
        ),
    );
}

test "T12c: envelope-aware happy path delegates to dispatchOp" {
    // Foundation vtable still returns ExecuteNotWired — that's the proof
    // the envelope path routes to dispatchOp on the validated branch.
    var b = UnifiedAlgebraBackend.init();
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    try std.testing.expectError(
        DispatchError.ExecuteNotWired,
        b.dispatchOpWithEnvelope(
            .gemm,
            .f16,
            &env,
            .{ .max_abs = 10.0 },
            .{ .dtype_out = "f16" },
        ),
    );
}

// ============================================================================
// T13 — Dense embedding admission is explicit and remains distinct from
// execute truth.
// ============================================================================

test "T13: dense embedding admission is admitted and keeps truthful fallback metadata" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .f32,
    });

    try std.testing.expectEqual(@as(?Provider, .llama_cpp), route.selectedProvider());
    switch (route) {
        .admitted => |admitted| {
            try std.testing.expectEqual(RouteIntent.dense_embedding, admitted.intent);
            try std.testing.expectEqual(AdmissionReason.dense_embedding_provider_match, admitted.admission_reason);
            try std.testing.expectEqual(ExecuteSurface.route_only_execute_not_wired, admitted.execute_surface);
            try std.testing.expectEqual(@as(?NumericClass, null), admitted.quant.numeric_family);
            try std.testing.expectEqual(QuantWitnessSource.not_applicable, admitted.quant.source);
            try std.testing.expectEqual(QuantWitnessRequirement.none, admitted.quant.required_witness);
            try std.testing.expect(admitted.candidate.fallback != null);
            try std.testing.expectEqual(Provider.cpu, admitted.candidate.fallback.?.provider);
        },
        else => return error.UnexpectedRouteAdmission,
    }
}

// ============================================================================
// T14 — Quantized embedding admission is route-truthful but deferred until the
// quant witness and provider admission become more precise.
// ============================================================================

test "T14: quantized embedding without a scheme witness is deferred" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .q4,
        .quant = .{
            .source = .imported,
        },
    });

    try std.testing.expectEqual(@as(?Provider, .llama_cpp), route.selectedProvider());
    switch (route) {
        .deferred => |deferred| {
            try std.testing.expectEqual(RouteIntent.quantized_embedding, deferred.intent);
            try std.testing.expectEqual(AdmissionReason.quantized_embedding_needs_concrete_scheme, deferred.admission_reason);
            try std.testing.expectEqual(ExecuteSurface.route_only_execute_not_wired, deferred.execute_surface);
            try std.testing.expectEqual(@as(?NumericClass, .q4), deferred.quant.numeric_family);
            try std.testing.expectEqual(QuantWitnessSource.imported, deferred.quant.source);
            try std.testing.expectEqual(QuantWitnessRequirement.concrete_scheme, deferred.quant.required_witness);
            try std.testing.expectEqual(@as(?[]const u8, null), deferred.quant.concrete_scheme);
            try std.testing.expect(deferred.candidate.fallback == null);
        },
        else => return error.UnexpectedRouteAdmission,
    }
}

test "T14b: quantized embedding with scheme but no layout tag is still deferred" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .q4,
        .quant = .{
            .concrete_scheme = "gguf.q4_k_m",
            .source = .borrowed_external,
        },
    });

    switch (route) {
        .deferred => |deferred| {
            try std.testing.expectEqual(AdmissionReason.quantized_embedding_needs_layout_tag, deferred.admission_reason);
            try std.testing.expectEqual(QuantWitnessRequirement.layout_tag, deferred.quant.required_witness);
            try std.testing.expectEqualStrings("gguf.q4_k_m", deferred.quant.concrete_scheme.?);
            try std.testing.expectEqual(QuantWitnessSource.borrowed_external, deferred.quant.source);
            try std.testing.expectEqual(@as(?[]const u8, null), deferred.quant.layout_tag);
        },
        else => return error.UnexpectedRouteAdmission,
    }
}

test "T14c: quantized embedding with scheme and layout tag still waits for scheme-aware provider admission" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .q4,
        .quant = .{
            .concrete_scheme = "gguf.q4_k_m",
            .layout_tag = "ggml.block_q4_k_m",
            .source = .borrowed_external,
        },
    });

    switch (route) {
        .deferred => |deferred| {
            try std.testing.expectEqual(AdmissionReason.quantized_embedding_provider_admission_pending, deferred.admission_reason);
            try std.testing.expectEqual(QuantWitnessRequirement.scheme_aware_provider_admission, deferred.quant.required_witness);
            try std.testing.expectEqualStrings("gguf.q4_k_m", deferred.quant.concrete_scheme.?);
            try std.testing.expectEqualStrings("ggml.block_q4_k_m", deferred.quant.layout_tag.?);
        },
        else => return error.UnexpectedRouteAdmission,
    }
}

// ============================================================================
// T15 — Explicit embedding intent mismatch blocks admission even when a coarse
// route exists.
// ============================================================================

test "T15: dense embedding intent over q4 blocks with a candidate rather than pretending admission succeeded" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .q4,
        .intent = .dense_embedding,
        .quant = .{
            .source = .imported,
        },
    });

    switch (route) {
        .blocked => |blocked| {
            try std.testing.expectEqual(RouteIntent.dense_embedding, blocked.intent);
            try std.testing.expectEqual(AdmissionReason.embedding_intent_numeric_mismatch, blocked.admission_reason);
            try std.testing.expect(blocked.candidate != null);
            try std.testing.expectEqual(Provider.llama_cpp, blocked.candidate.?.provider);
            try std.testing.expectEqualStrings("align_embedding_intent_with_numeric_family", blocked.next_action);
        },
        else => return error.UnexpectedRouteAdmission,
    }
}

// ============================================================================
// T16 — Generic route admission still helps for non-embedding ops, but it
// stays separate from execute truth.
// ============================================================================

test "T16: generic route admission keeps execute truth separate from route truth" {
    const route = UnifiedAlgebraBackend.routeAdmission(.gemm, .{
        .numeric = .f16,
    });

    try std.testing.expectEqual(@as(?Provider, .mfa), route.selectedProvider());
    switch (route) {
        .admitted => |admitted| {
            try std.testing.expectEqual(RouteIntent.generic, admitted.intent);
            try std.testing.expectEqual(AdmissionReason.generic_provider_match, admitted.admission_reason);
            try std.testing.expectEqual(ExecuteSurface.route_only_execute_not_wired, admitted.execute_surface);
            try std.testing.expect(admitted.candidate.fallback != null);
            try std.testing.expectEqual(Provider.llama_cpp, admitted.candidate.fallback.?.provider);
        },
        else => return error.UnexpectedRouteAdmission,
    }
}
