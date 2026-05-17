// test_dispatcher.zig — Wave 8.2 property tests for src/kernels/dispatcher.zig
//
// Why a separate barrel file (same reason as test_mfa_dispatcher_v2.zig):
// standalone `zig test src/kernels/dispatcher.zig` fails under Zig 0.15
// because the file's `@import("../ir/kernel_contract.zig")` reaches outside
// the module whose root is the file itself. Convention in this tree: a
// barrel at `src/` root covers the whole src tree so all relative imports
// resolve.
//
// Run:
//   zig test src/test_dispatcher.zig
//
// Coverage map (≥15 property tests; Wave 8.2 spec)
// =================================================
//   D1  Determinism: same (signature, envelope, cost_store) → same plan
//       across 10 calls.
//   D2  Signature match: MFA for GEMM f16 when envelope ok (hash-match path).
//   D3  Envelope violation filters MFA → falls through (capability_fallback).
//   D4  No cost data → falls back to capability preference with confidence
//       1.0 (sig-hash path) when signature row exists.
//   D5  All providers rejected → plan.provider == .none + gaps_url populated.
//   D6  Extension: adding a custom provider to a new Spec keeps old plans
//       stable for signatures already covered by the base chain.
//   D7  @sizeOf(Dispatcher) == 0 (zero-cost witness).
//   D8  Hot path free of HashMap / BoundedArray / *anyopaque — proven by the
//       fact that `dispatch` is callable in a comptime-inspectable way and
//       its return type is a plain struct with no opaque pointers.
//   D9  Confidence ordering: hash 1.0 > cost 0.8 > capability 0.5.
//   D10 Reason string cites concrete basis (sig_hash:8 / cost_winner /
//       capability_fallback / dispatcher.disabled / unknown_op).
//   D11 cost_estimate fields populated — not null sentinel values.
//   D12 Unknown op returns cpu fallback (CPU supports .cast f32 for any
//       numeric — we use a truly-unknown path: none-supported + returned
//       plan has reason == "unknown_op" or "no_provider").
//   D13 Provider preference overridable via Spec (llama before mfa).
//   D14 Disabled flag → plan.provider == .cpu + reason "dispatcher.disabled".
//   D15 Extension: adding a new signature case (e.g. "X" prefix) leaves old
//       hash matches intact.
//   D16 (extra) Cost source propagates: CostStore native_metal entry wins
//       and cost_estimate.source reflects it.

const std = @import("std");
const dispatcher = @import("kernels/dispatcher.zig");
const capability = @import("kernels/capability.zig");
const contract_mod = @import("ir/kernel_contract.zig");
const coststore_mod = @import("runtime/coststore.zig");

const DispatchPlan = dispatcher.DispatchPlan;
const Provider = dispatcher.Provider;
const NumericalEnvelope = dispatcher.NumericalEnvelope;
const DefaultDispatcher = dispatcher.DefaultDispatcher;
const DisabledDispatcher = dispatcher.DisabledDispatcher;
const CostStore = coststore_mod.CostStore;
const CostKey = coststore_mod.CostKey;
const ShapeKey = coststore_mod.ShapeKey;

// Helper: standard f16-safe envelope mirroring the post-fix MFA RMSNorm rule.
fn f16SafeEnvelope() NumericalEnvelope {
    return .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
}

// Helper: tight envelope that rejects |x|>5 — used to force the envelope
// filter to fail against realistic GEMM inputs.
fn tightEnvelope() NumericalEnvelope {
    return .{
        .dtype_in = "f16",
        .max_abs_input = 5.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
}

// Helper: a standard shape used by GEMM tests.
fn gemmShape() ShapeKey {
    return .{ .m = 256, .k = 256, .n = 256 };
}

// ============================================================================
// D1 — Determinism: 10 identical calls produce identical plans.
// ============================================================================

test "D1: determinism — same inputs → same plan across 10 calls" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const first = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        const p = DefaultDispatcher.dispatch(
            "C",
            .gemm,
            .f16,
            &env,
            &cs,
            gemmShape(),
            10.0,
        );
        try std.testing.expectEqual(first.provider, p.provider);
        try std.testing.expectEqualStrings(first.kernel_id, p.kernel_id);
        try std.testing.expectEqualStrings(first.reason, p.reason);
        try std.testing.expectEqual(first.confidence, p.confidence);
        try std.testing.expectEqual(first.cost_estimate.wallclock_us, p.cost_estimate.wallclock_us);
    }
}

// ============================================================================
// D2 — Signature match picks MFA for GEMM f16 when envelope ok.
// ============================================================================

test "D2: signature 'C' + gemm f16 + ok envelope → MFA (hash-match path)" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(Provider.mfa, plan.provider);
    try std.testing.expectEqualStrings("mfa_gemm", plan.kernel_id);
    try std.testing.expect(std.mem.startsWith(u8, plan.reason, "sig_hash:"));
    try std.testing.expectEqual(@as(f32, 1.0), plan.confidence);
}

// ============================================================================
// D3 — Envelope violation filters MFA → capability fallback.
// ============================================================================

test "D3: tight envelope rejects MFA → plan falls through (envelope-rejected branch)" {
    const env = tightEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        100.0, // |x|=100 exceeds tight envelope (5.0)
    );
    // The envelope fails, so step 3's CostStore path is skipped and we
    // land in the capability fallback. The reason must encode "envelope_rejected".
    try std.testing.expect(std.mem.indexOf(u8, plan.reason, "envelope_rejected") != null);
    // capability_fallback chooses the first preference-ordered provider that
    // covers the (op, numeric); for gemm f16 that's MFA again. Confidence
    // MUST be 0.5 (fallback), not 1.0.
    try std.testing.expectEqual(@as(f32, 0.5), plan.confidence);
    try std.testing.expectEqual(Provider.mfa, plan.provider);
}

// ============================================================================
// D4 — No cost data → falls back to capability preference (still confidence 1.0).
// ============================================================================

test "D4: no cost data, sig match → confidence 1.0 sig-hash path" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const plan = DefaultDispatcher.dispatch(
        "R", // rmsnorm signature
        .rmsnorm,
        .f16,
        &env,
        &cs,
        .{ .m = 32, .n = 4096 },
        10.0,
    );
    // Sig match found + no cost store entry ⇒ sig-hash path with first
    // capability-cleared candidate.
    try std.testing.expectEqual(@as(f32, 1.0), plan.confidence);
    try std.testing.expectEqual(Provider.mfa, plan.provider);
    try std.testing.expect(std.mem.startsWith(u8, plan.reason, "sig_hash:"));
}

// ============================================================================
// D5 — All providers rejected → structured .none plan with gaps_url.
// ============================================================================

test "D5: unsupported op → plan.provider == .none + gaps_url populated" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    // cascade_attention_merge_states is the Wave 7.3 gap — no provider
    // covers f16. Dispatcher returns .none with gaps_url.
    const plan = DefaultDispatcher.dispatch(
        "F",
        .cascade_attention_merge_states,
        .f16,
        &env,
        &cs,
        .{},
        1.0,
    );
    try std.testing.expectEqual(Provider.none, plan.provider);
    try std.testing.expectEqualStrings("no_provider", plan.kernel_id);
    try std.testing.expect(plan.gaps_url != null);
    try std.testing.expectEqualStrings("docs/capability_gaps.md", plan.gaps_url.?);
    try std.testing.expectEqual(@as(f32, 0.0), plan.confidence);
}

// ============================================================================
// D6 — Extension: new Spec with reordered providers keeps other results stable.
// ============================================================================

test "D6: override preference_order ⇒ llama first, but unchanged path for MFA-only ops" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const LlamaFirstSpec = dispatcher.DispatcherSpec{
        .signature_table = &dispatcher.DefaultSignatureTable,
        // Reverse: llama first; MFA second.
        .preference_order = &.{ .llama, .mfa, .cpu },
        .cost_backend = "metal-m1max",
        .disabled = false,
    };
    const LlamaFirstDispatcher = dispatcher.Dispatcher(LlamaFirstSpec, dispatcher.DefaultProviderTuple);

    // First check: for a GEMM f16 sig "C", the row candidates are
    // &.{ .mfa, .llama, .cpu } so MFA wins via sig-hash regardless of
    // preference_order (preference_order is only the fallback path).
    const plan = LlamaFirstDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(Provider.mfa, plan.provider);

    // Now force the fallback path by using a signature with NO table row
    // and envelope-passing inputs; preference_order decides.
    const fallback_plan = LlamaFirstDispatcher.dispatch(
        "Z", // unmapped signature char
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    // Sig unmatched → capability fallback. llama is first in the override.
    try std.testing.expectEqual(Provider.llama, fallback_plan.provider);
}

// ============================================================================
// D7 — @sizeOf(Dispatcher) == 0.
// ============================================================================

test "D7: @sizeOf(DefaultDispatcher) == 0 (zero-cost witness)" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DefaultDispatcher));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DisabledDispatcher));
}

// ============================================================================
// D8 — DispatchPlan is a plain struct; no hashmap / bounded-array / opaque
//      pointer fields. Verified by inspecting the type at comptime.
// ============================================================================

test "D8: DispatchPlan contains no *anyopaque / no hashmap / no bounded_array" {
    const info = @typeInfo(DispatchPlan).@"struct";
    inline for (info.fields) |f| {
        // Reject any opaque pointer type.
        const tinfo = @typeInfo(f.type);
        if (tinfo == .pointer) {
            const child = @typeInfo(tinfo.pointer.child);
            try std.testing.expect(child != .@"opaque");
        }
        // Reject any std.HashMap-ish or BoundedArray-ish type name.
        const type_name = @typeName(f.type);
        try std.testing.expect(std.mem.indexOf(u8, type_name, "HashMap") == null);
        try std.testing.expect(std.mem.indexOf(u8, type_name, "BoundedArray") == null);
    }
}

// ============================================================================
// D9 — Confidence reflects decision source.
// ============================================================================

test "D9: confidence ordering — hash 1.0 > cost 0.8 > capability 0.5" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    // Hash-match path (no cost data) → 1.0.
    const hash_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(@as(f32, 1.0), hash_plan.confidence);

    // Capability fallback path (unknown signature, envelope ok, op covered) → 0.5.
    const fallback_plan = DefaultDispatcher.dispatch(
        "Z",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(@as(f32, 0.5), fallback_plan.confidence);

    // CostStore winner path → 0.8. Seed two candidates and pick the cheaper.
    try cs.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = gemmShape(),
            .label = "mfa",
        },
        .time_us = 50.0,
        .source = .native_metal,
        .label = "mfa",
    });
    try cs.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = gemmShape(),
            .label = "llama",
        },
        .time_us = 20.0,
        .source = .native_metal,
        .label = "llama",
    });
    const cost_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(@as(f32, 0.8), cost_plan.confidence);
    try std.testing.expectEqual(Provider.llama, cost_plan.provider);
    try std.testing.expectEqualStrings("cost_winner", cost_plan.reason);
}

// ============================================================================
// D10 — Reason string cites a concrete basis.
// ============================================================================

test "D10: reason strings cite a concrete basis" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const hash_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expect(std.mem.startsWith(u8, hash_plan.reason, "sig_hash:"));

    // Force capability fallback (unknown signature).
    const fallback_plan = DefaultDispatcher.dispatch(
        "Q",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expect(std.mem.indexOf(u8, fallback_plan.reason, "capability_fallback") != null);

    // Seed cost entries to force cost_winner.
    try cs.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = gemmShape(),
            .label = "mfa",
        },
        .time_us = 10.0,
        .source = .native_metal,
        .label = "mfa",
    });
    const cost_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqualStrings("cost_winner", cost_plan.reason);

    // Disabled flag → "dispatcher.disabled".
    const disabled_plan = DisabledDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqualStrings("dispatcher.disabled", disabled_plan.reason);
}

// ============================================================================
// D11 — cost_estimate fields are populated (not zero sentinel for shape-
//       supplied ops). Roofline fallback still produces non-zero flops.
// ============================================================================

test "D11: cost_estimate fields populated for every plan (roofline floor)" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    // GEMM with shape → roofline produces non-zero flops + memory_bytes.
    const gemm_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        .{ .m = 1024, .k = 1024, .n = 1024 },
        10.0,
    );
    try std.testing.expect(gemm_plan.cost_estimate.flops > 0);
    try std.testing.expect(gemm_plan.cost_estimate.memory_bytes > 0);
    // Source is always populated (enum, never a null sentinel).
    try std.testing.expectEqual(coststore_mod.CostSource.roofline_derived, gemm_plan.cost_estimate.source);

    // With a cost entry, source propagates from CostStore.
    try cs.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = .{ .m = 1024, .k = 1024, .n = 1024 },
            .label = "mfa",
        },
        .time_us = 25.5,
        .source = .measured,
        .label = "mfa",
    });
    const cost_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        .{ .m = 1024, .k = 1024, .n = 1024 },
        10.0,
    );
    try std.testing.expectEqual(coststore_mod.CostSource.measured, cost_plan.cost_estimate.source);
    try std.testing.expectApproxEqAbs(@as(f32, 25.5), cost_plan.cost_estimate.wallclock_us, 0.001);
}

// ============================================================================
// D12 — Unknown op → cpu fallback OR structured no-provider plan.
// ============================================================================

test "D12: unknown op class → structured plan with reason unknown_op or no_provider" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    // Use an OpKind that no provider covers for the chosen numeric. The
    // `_` open-enum lets us construct an arbitrary tag outside the named
    // values so capability walks return false for all providers.
    const unknown_op: capability.OpKind = @enumFromInt(9999);
    const plan = DefaultDispatcher.dispatch(
        "Q", // no-table signature so sig_matched=false
        unknown_op,
        .f16,
        &env,
        &cs,
        .{},
        1.0,
    );
    try std.testing.expectEqual(Provider.none, plan.provider);
    // Reason must be either "unknown_op" (no sig match AND no capability)
    // or "no_provider". Both are legitimate structured answers.
    const ok = std.mem.eql(u8, plan.reason, "unknown_op") or
        std.mem.eql(u8, plan.reason, "no_provider");
    try std.testing.expect(ok);
    try std.testing.expect(plan.gaps_url != null);
}

// ============================================================================
// D13 — Provider preference order overridable via Spec.
// ============================================================================

test "D13: custom preference_order changes capability-fallback choice" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    // Only-CPU preference order; sig "Z" has no match, so fallback path.
    const CpuOnlySpec = dispatcher.DispatcherSpec{
        .signature_table = &dispatcher.DefaultSignatureTable,
        .preference_order = &.{.cpu},
        .cost_backend = "metal-m1max",
        .disabled = false,
    };
    const CpuOnlyDispatcher = dispatcher.Dispatcher(CpuOnlySpec, dispatcher.DefaultProviderTuple);
    const plan = CpuOnlyDispatcher.dispatch(
        "Q",
        .gemm,
        .f32,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(Provider.cpu, plan.provider);
    try std.testing.expectEqualStrings("cpu_sgemm", plan.kernel_id);
}

// ============================================================================
// D14 — Disabled flag produces cpu fallback with "dispatcher.disabled" reason.
// ============================================================================

test "D14: disabled spec → plan.provider == .cpu + reason dispatcher.disabled" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const plan = DisabledDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(Provider.cpu, plan.provider);
    try std.testing.expectEqualStrings("dispatcher.disabled", plan.reason);
    try std.testing.expectEqual(@as(f32, 0.0), plan.confidence);
}

// ============================================================================
// D15 — Extension: adding a signature case does not change existing matches.
// ============================================================================

test "D15: add new signature case 'X' → old matches unchanged" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const extended_table = [_]dispatcher.SignatureMatch{
        // Keep default 5-case rows.
        .{ .sig = "C", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "contraction" },
        .{ .sig = "R", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "reduction" },
        .{ .sig = "P", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "pointwise" },
        .{ .sig = "T", .prefix_match = true, .candidates = &.{ .llama, .cpu }, .note = "permutation" },
        .{ .sig = "D", .prefix_match = true, .candidates = &.{ .llama, .cpu }, .note = "datadep" },
        .{ .sig = "F", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "fused" },
        // NEW row — reserved for a future experimental class.
        .{ .sig = "X", .prefix_match = true, .candidates = &.{.cpu}, .note = "experimental" },
    };

    const ExtendedSpec = dispatcher.DispatcherSpec{
        .signature_table = &extended_table,
        .preference_order = &.{ .mfa, .llama, .cpu },
        .cost_backend = "metal-m1max",
        .disabled = false,
    };
    const ExtendedDispatcher = dispatcher.Dispatcher(ExtendedSpec, dispatcher.DefaultProviderTuple);

    // Old "C" match is unaffected.
    const c_plan = ExtendedDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(Provider.mfa, c_plan.provider);

    // New "X" routes to cpu as declared.
    const x_plan = ExtendedDispatcher.dispatch(
        "X",
        .gemm,
        .f32,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(Provider.cpu, x_plan.provider);
    // Custom signature not in the canonical 5-case switch falls back to a
    // generic "sig_hash match" tag — still the sig-hash path (confidence 1.0).
    try std.testing.expect(std.mem.indexOf(u8, x_plan.reason, "sig_hash") != null);
    try std.testing.expectEqual(@as(f32, 1.0), x_plan.confidence);
}

// ============================================================================
// D16 — CostStore source propagates into cost_estimate.source.
// ============================================================================

test "D16: cost_source from CostStore propagates into cost_estimate.source" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    try cs.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = gemmShape(),
            .label = "mfa",
        },
        .time_us = 25.5,
        .source = .native_metal,
        .label = "mfa",
        .tflops = 5.0,
    });
    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );
    try std.testing.expectEqual(coststore_mod.CostSource.native_metal, plan.cost_estimate.source);
    try std.testing.expect(plan.cost_estimate.flops > 0); // derived from tflops × wallclock
}

// ============================================================================
// Metrics counters advance on dispatch calls.
// ============================================================================

test "metrics: dispatch_total advances monotonically" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const before = dispatcher.metrics.snapshot().dispatch_total;
    _ = DefaultDispatcher.dispatch("C", .gemm, .f16, &env, &cs, gemmShape(), 10.0);
    _ = DefaultDispatcher.dispatch("C", .gemm, .f16, &env, &cs, gemmShape(), 10.0);
    const after = dispatcher.metrics.snapshot().dispatch_total;
    try std.testing.expect(after >= before + 2);
}

// ============================================================================
// format() smoke — DispatchPlan is printable.
// ============================================================================

test "format: DispatchPlan renders with provider / kernel_id / reason" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const plan = DefaultDispatcher.dispatch("C", .gemm, .f16, &env, &cs, gemmShape(), 10.0);
    var buf: [256]u8 = undefined;
    var w = std.io.Writer.fixed(&buf);
    try plan.format(&w);
    const out = w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, out, "DispatchPlan") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "mfa") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "mfa_gemm") != null);
}
