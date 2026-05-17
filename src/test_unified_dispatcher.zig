// test_unified_dispatcher.zig — U4 property tests for
// src/kernels/unified_dispatcher.zig.
//
// Why a separate barrel at src/ root: same reason as test_dispatcher.zig —
// standalone `zig test src/kernels/unified_dispatcher.zig` fails under
// Zig 0.15 because that file imports across module boundaries
// (`@import("../ir/kernel_contract.zig")` etc.). A barrel at src/ root
// re-roots the module so all relative imports resolve.
//
// Run:
//   zig test src/test_unified_dispatcher.zig
//   zig build test-unified-dispatcher
//
// Coverage map (≥16 property tests; U4 spec):
//   U1  Compiles and returns a plan (smoke).
//   U2  Determinism: 10 identical calls → identical plan.
//   U3  Parity fixture 1 — GEMM f16 happy path mirrors Wave 8.2.
//   U4  Parity fixture 2 — envelope reject mirrors Wave 8.2.
//   U5  Parity fixture 3 — no provider mirrors Wave 8.2.
//   U6  Custom envelope_gate replaces the default rule (gate accepts
//       where default would reject — proving the override is live).
//   U7  @sizeOf(UnifiedDispatcher) == 0 (zero-cost witness).
//   U8  Disabled flag → plan.provider == .cpu + reason "dispatcher.disabled".
//   U9  Custom gate rejecting input → envelope_rejected_by_custom_gate reason.
//   U10 Coproduct projection: .validated plan ↔ DispatchV2Result.validated.
//   U11 Coproduct projection: envelope-reject plan ↔ .rejected variant.
//   U12 Coproduct projection: none-provider plan ↔ .skipped variant.
//   U13 Cost winner: CostStore entry → confidence 0.8 + cost_winner reason.
//   U14 Confidence ordering: hash 1.0 > cost 0.8 > capability 0.5.
//   U15 cost_store = null parameter path is equivalent to an empty
//       CostStore path (both yield a sig-hash match for GEMM f16).
//   U16 Adding a new SignatureMatch row ("X") leaves existing matches intact.
//   U17 Extension: a user-declared UnifiedSpec with a reversed preference
//       order routes the fallback path to .llama first.
//   U18 envelope_gate_overridden_total increments only when a non-default
//       gate is installed.
//   U19 Metrics: dispatch_total increments on every call.

const std = @import("std");
const unified = @import("kernels/unified_dispatcher.zig");
const dispatcher82 = @import("kernels/dispatcher.zig");
const capability = @import("kernels/capability.zig");
const contract_mod = @import("ir/kernel_contract.zig");
const coststore_mod = @import("runtime/coststore.zig");

const Provider = unified.Provider;
const DispatchPlan = unified.DispatchPlan;
const NumericalEnvelope = unified.NumericalEnvelope;
const Input = unified.Input;
const UnifiedSpec = unified.UnifiedSpec;
const DefaultDispatcher = unified.DefaultDispatcher;
const DisabledDispatcher = unified.DisabledDispatcher;
const CostStore = coststore_mod.CostStore;
const CostKey = coststore_mod.CostKey;
const CostEntry = coststore_mod.CostEntry;
const ShapeKey = coststore_mod.ShapeKey;
const DispatchV2Result = unified.DispatchV2Result;

// ----------------------------------------------------------------------------
// Shared fixtures
// ----------------------------------------------------------------------------

fn f16SafeEnvelope() NumericalEnvelope {
    return .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
}

fn tightEnvelope() NumericalEnvelope {
    return .{
        .dtype_in = "f16",
        .max_abs_input = 5.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
}

fn gemmShape() ShapeKey {
    return .{ .m = 256, .k = 256, .n = 256 };
}

fn gemmInput() Input {
    return .{ .max_abs_input = 10.0, .shape = gemmShape() };
}

// Custom gate that rejects everything — used to exercise the override branch.
fn rejectAllGate(env: *const NumericalEnvelope, input: Input) bool {
    _ = env;
    _ = input;
    return false;
}

// Custom gate that accepts everything — proves override path is live.
fn acceptAllGate(env: *const NumericalEnvelope, input: Input) bool {
    _ = env;
    _ = input;
    return true;
}

// ============================================================================
// U1 — Smoke: dispatch returns a plan.
// ============================================================================

test "U1: smoke — DefaultDispatcher.dispatch returns a plan" {
    const env = f16SafeEnvelope();
    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    try std.testing.expect(plan.provider != .none);
    try std.testing.expect(plan.kernel_id.len > 0);
    try std.testing.expect(plan.reason.len > 0);
}

// ============================================================================
// U2 — Determinism: 10 identical calls → identical plan.
// ============================================================================

test "U2: determinism — 10 calls same inputs → identical plan" {
    const env = f16SafeEnvelope();
    const first = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        const p = DefaultDispatcher.dispatch(
            "C",
            .gemm,
            .f16,
            &env,
            gemmInput(),
            null,
        );
        try std.testing.expectEqual(first.provider, p.provider);
        try std.testing.expectEqualStrings(first.kernel_id, p.kernel_id);
        try std.testing.expectEqualStrings(first.reason, p.reason);
        try std.testing.expectEqual(first.confidence, p.confidence);
    }
}

// ============================================================================
// U3 — Parity fixture 1 — GEMM f16 happy path mirrors Wave 8.2.
// ============================================================================

test "U3: parity — GEMM f16 matches Wave 8.2 DefaultDispatcher" {
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const u4_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        &cs,
    );
    const w82_plan = dispatcher82.DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );

    try std.testing.expectEqual(w82_plan.provider, u4_plan.provider);
    try std.testing.expectEqualStrings(w82_plan.kernel_id, u4_plan.kernel_id);
    try std.testing.expectEqualStrings(w82_plan.reason, u4_plan.reason);
    try std.testing.expectEqual(w82_plan.confidence, u4_plan.confidence);
}

// ============================================================================
// U4 — Parity fixture 2 — envelope reject falls through to capability.
// ============================================================================

test "U4: parity — tight envelope → capability fallback (matches Wave 8.2)" {
    const env = tightEnvelope(); // max_abs 5; input 10 → reject
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const u4_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        &cs,
    );
    const w82_plan = dispatcher82.DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        gemmShape(),
        10.0,
    );

    try std.testing.expectEqual(w82_plan.provider, u4_plan.provider);
    try std.testing.expectEqualStrings(w82_plan.reason, u4_plan.reason);
    try std.testing.expectEqual(w82_plan.confidence, u4_plan.confidence);
}

// ============================================================================
// U5 — Parity fixture 3 — no provider path mirrors Wave 8.2.
// ============================================================================

test "U5: parity — rare op numeric → provider == .none, same as Wave 8.2" {
    // Pick an (op, numeric) pair that no provider covers: cascade_attention
    // with f8_e4m3 — MFA/llama/cpu all miss.
    const env = f16SafeEnvelope();
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const u4_plan = DefaultDispatcher.dispatch(
        "Z", // no signature row matches 'Z'
        .cascade_attention,
        .f8_e4m3,
        &env,
        .{ .max_abs_input = 1.0, .shape = .{ .m = 16, .k = 16, .n = 16 } },
        &cs,
    );
    const w82_plan = dispatcher82.DefaultDispatcher.dispatch(
        "Z",
        .cascade_attention,
        .f8_e4m3,
        &env,
        &cs,
        .{ .m = 16, .k = 16, .n = 16 },
        1.0,
    );

    try std.testing.expectEqual(w82_plan.provider, u4_plan.provider);
    try std.testing.expectEqualStrings(w82_plan.kernel_id, u4_plan.kernel_id);
    try std.testing.expectEqualStrings(w82_plan.reason, u4_plan.reason);
}

// ============================================================================
// U6 — Custom envelope_gate replaces the default rule (accept-all path).
// ============================================================================

test "U6: custom envelope_gate is live — accept-all keeps tight env safe" {
    // Build a Spec whose envelope_gate is accept-all. A tight envelope
    // that the DEFAULT rule would reject must now be accepted, yielding
    // a validated plan.
    const AcceptSpec: UnifiedSpec = .{
        .signature_table = &dispatcher82.DefaultSignatureTable,
        .preference_order = &.{ .mfa, .llama, .cpu },
        .cost_backend = "metal-m1max",
        .envelope_gate = &acceptAllGate,
    };
    const AcceptDispatcher = unified.UnifiedDispatcher(AcceptSpec, unified.DefaultProviderTuple);

    try std.testing.expect(!AcceptDispatcher.envelope_gate_is_default);

    const tight = tightEnvelope();
    const plan = AcceptDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &tight,
        gemmInput(),
        null,
    );
    try std.testing.expectEqual(Provider.mfa, plan.provider);
    try std.testing.expect(plan.confidence >= 0.5);
}

// ============================================================================
// U7 — Zero-cost witness: @sizeOf(Dispatcher) == 0.
// ============================================================================

test "U7: @sizeOf(DefaultDispatcher) == 0 (zero-cost witness)" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DefaultDispatcher));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DisabledDispatcher));
}

// ============================================================================
// U8 — Disabled flag → CPU fallback with reason dispatcher.disabled.
// ============================================================================

test "U8: disabled spec → CPU + reason \"dispatcher.disabled\"" {
    const env = f16SafeEnvelope();
    const plan = DisabledDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    try std.testing.expectEqual(Provider.cpu, plan.provider);
    try std.testing.expectEqualStrings("dispatcher.disabled", plan.reason);
    try std.testing.expectEqual(@as(f32, 0.0), plan.confidence);
}

// ============================================================================
// U9 — Custom gate rejection → envelope_rejected_by_custom_gate reason.
// ============================================================================

test "U9: custom reject-all gate → envelope_rejected_by_custom_gate" {
    const RejectSpec: UnifiedSpec = .{
        .signature_table = &dispatcher82.DefaultSignatureTable,
        .preference_order = &.{ .mfa, .llama, .cpu },
        .cost_backend = "metal-m1max",
        .envelope_gate = &rejectAllGate,
    };
    const RejectDispatcher = unified.UnifiedDispatcher(RejectSpec, unified.DefaultProviderTuple);

    const env = f16SafeEnvelope(); // would otherwise be accepted
    const plan = RejectDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    try std.testing.expectEqual(Provider.none, plan.provider);
    try std.testing.expectEqualStrings("envelope_rejected_by_custom_gate", plan.reason);
    try std.testing.expect(plan.gaps_url != null);
}

// ============================================================================
// U10 — Coproduct projection: validated plan projects to .validated.
// ============================================================================

test "U10: planToCoproduct → .validated for successful plans" {
    const env = f16SafeEnvelope();
    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    const coprod = unified.planToCoproduct(plan, .gemm, .f16);
    try std.testing.expect(coprod == .validated);
    switch (coprod) {
        .validated => |v| {
            try std.testing.expectEqualStrings("mfa", v.provider_name);
        },
        else => try std.testing.expect(false),
    }
}

// ============================================================================
// U11 — Coproduct projection: envelope reject → .rejected.
// ============================================================================

test "U11: planToCoproduct → .rejected for custom-gate rejection" {
    const RejectSpec: UnifiedSpec = .{
        .signature_table = &dispatcher82.DefaultSignatureTable,
        .preference_order = &.{ .mfa, .llama, .cpu },
        .cost_backend = "metal-m1max",
        .envelope_gate = &rejectAllGate,
    };
    const RejectDispatcher = unified.UnifiedDispatcher(RejectSpec, unified.DefaultProviderTuple);

    const env = f16SafeEnvelope();
    const plan = RejectDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    const coprod = unified.planToCoproduct(plan, .gemm, .f16);
    try std.testing.expect(coprod == .rejected);
}

// ============================================================================
// U12 — Coproduct projection: none-provider from unknown → .skipped.
// ============================================================================

test "U12: planToCoproduct → .skipped for no-provider plans" {
    const env = f16SafeEnvelope();
    const plan = DefaultDispatcher.dispatch(
        "Z",
        .cascade_attention,
        .f8_e4m3,
        &env,
        .{ .max_abs_input = 1.0 },
        null,
    );
    try std.testing.expectEqual(Provider.none, plan.provider);
    const coprod = unified.planToCoproduct(plan, .cascade_attention, .f8_e4m3);
    try std.testing.expect(coprod == .skipped);
}

// ============================================================================
// U13 — Cost winner: CostStore entry yields confidence 0.8.
// ============================================================================

test "U13: CostStore entry → cost_winner reason + confidence 0.8" {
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
        .time_us = 12.0,
        .source = .native_metal,
        .tflops = 9.18,
    });

    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        &cs,
    );
    try std.testing.expectEqual(Provider.mfa, plan.provider);
    try std.testing.expectEqualStrings("cost_winner", plan.reason);
    try std.testing.expectEqual(@as(f32, 0.8), plan.confidence);
    try std.testing.expect(plan.cost_estimate.wallclock_us > 0);
}

// ============================================================================
// U14 — Confidence ordering: hash 1.0 > cost 0.8 > capability 0.5.
// ============================================================================

test "U14: confidence ordering hash > cost > capability" {
    const env = f16SafeEnvelope();

    // Hash match: no cost data → confidence 1.0
    var cs_empty = try CostStore.init(std.testing.allocator);
    defer cs_empty.deinit();
    const hash_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        &cs_empty,
    );
    try std.testing.expectEqual(@as(f32, 1.0), hash_plan.confidence);

    // Cost winner: has cost entry → confidence 0.8
    var cs_cost = try CostStore.init(std.testing.allocator);
    defer cs_cost.deinit();
    try cs_cost.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = gemmShape(),
            .label = "mfa",
        },
        .time_us = 12.0,
        .source = .native_metal,
    });
    const cost_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        &cs_cost,
    );
    try std.testing.expectEqual(@as(f32, 0.8), cost_plan.confidence);

    // Capability fallback: tight envelope → 0.5
    const cap_plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &tightEnvelope(),
        gemmInput(),
        &cs_empty,
    );
    try std.testing.expectEqual(@as(f32, 0.5), cap_plan.confidence);

    try std.testing.expect(hash_plan.confidence > cost_plan.confidence);
    try std.testing.expect(cost_plan.confidence > cap_plan.confidence);
}

// ============================================================================
// U15 — cost_store = null is equivalent to an empty CostStore.
// ============================================================================

test "U15: null cost_store ≡ empty CostStore (same plan)" {
    const env = f16SafeEnvelope();
    var cs_empty = try CostStore.init(std.testing.allocator);
    defer cs_empty.deinit();

    const plan_null = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    const plan_empty = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        &cs_empty,
    );

    try std.testing.expectEqual(plan_null.provider, plan_empty.provider);
    try std.testing.expectEqualStrings(plan_null.kernel_id, plan_empty.kernel_id);
    try std.testing.expectEqualStrings(plan_null.reason, plan_empty.reason);
    try std.testing.expectEqual(plan_null.confidence, plan_empty.confidence);
}

// ============================================================================
// U16 — Extension: adding a new signature row leaves old matches intact.
// ============================================================================

test "U16: extended signature table preserves Default matches" {
    const extended_table = comptime blk: {
        // Copy default + append a new "X" row. Keeping the default rows
        // first preserves the Wave 8.2 semantics for every pre-existing
        // signature string.
        var rows: [dispatcher82.DefaultSignatureTable.len + 1]dispatcher82.SignatureMatch = undefined;
        for (dispatcher82.DefaultSignatureTable, 0..) |r, i| rows[i] = r;
        rows[dispatcher82.DefaultSignatureTable.len] = .{
            .sig = "X",
            .prefix_match = true,
            .candidates = &.{ .cpu, .llama },
            .note = "experimental-X",
        };
        const frozen = rows;
        break :blk frozen;
    };
    const ExtSpec: UnifiedSpec = .{
        .signature_table = &extended_table,
        .preference_order = &.{ .mfa, .llama, .cpu },
        .cost_backend = "metal-m1max",
    };
    const ExtDispatcher = unified.UnifiedDispatcher(ExtSpec, unified.DefaultProviderTuple);

    const env = f16SafeEnvelope();
    const old_plan = ExtDispatcher.dispatch("C", .gemm, .f16, &env, gemmInput(), null);
    const new_plan = ExtDispatcher.dispatch("X", .gemm, .f16, &env, gemmInput(), null);

    // Old match: still MFA (the default table's "C" row is unchanged).
    try std.testing.expectEqual(Provider.mfa, old_plan.provider);
    // New match: the "X" row lists .cpu first; CPU covers gemm only at
    // f32 — at f16 capability fails, so the dispatcher walks the X row's
    // second candidate (.llama) which DOES cover gemm f16.
    try std.testing.expectEqual(Provider.llama, new_plan.provider);
}

// ============================================================================
// U17 — Reversed preference_order routes the fallback path to .llama first.
// ============================================================================

test "U17: reversed preference_order → llama wins capability fallback" {
    const RevSpec: UnifiedSpec = .{
        .signature_table = &.{}, // empty → always capability fallback
        .preference_order = &.{ .llama, .mfa, .cpu },
        .cost_backend = "metal-m1max",
    };
    const RevDispatcher = unified.UnifiedDispatcher(RevSpec, unified.DefaultProviderTuple);

    const env = f16SafeEnvelope();
    const plan = RevDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        gemmInput(),
        null,
    );
    try std.testing.expectEqual(Provider.llama, plan.provider);
    try std.testing.expect(std.mem.startsWith(u8, plan.reason, "capability_fallback"));
}

// ============================================================================
// U18 — envelope_gate_overridden_total increments only on non-default gate.
// ============================================================================

test "U18: metrics — envelope_gate_overridden_total counts only overrides" {
    // Sample the counter BEFORE + AFTER. We cannot zero the process-scope
    // metrics (that would break other tests), so the test is differential.
    const before = unified.metrics.envelope_gate_overridden_total.load(.monotonic);

    // Default gate path: counter must NOT advance.
    _ = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &f16SafeEnvelope(),
        gemmInput(),
        null,
    );
    const mid = unified.metrics.envelope_gate_overridden_total.load(.monotonic);
    try std.testing.expectEqual(before, mid);

    // Override gate path: counter must advance by 1.
    const AcceptSpec: UnifiedSpec = .{
        .signature_table = &dispatcher82.DefaultSignatureTable,
        .preference_order = &.{ .mfa, .llama, .cpu },
        .cost_backend = "metal-m1max",
        .envelope_gate = &acceptAllGate,
    };
    const AcceptDispatcher = unified.UnifiedDispatcher(AcceptSpec, unified.DefaultProviderTuple);
    _ = AcceptDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &f16SafeEnvelope(),
        gemmInput(),
        null,
    );
    const after = unified.metrics.envelope_gate_overridden_total.load(.monotonic);
    try std.testing.expectEqual(mid + 1, after);
}

// ============================================================================
// U19 — Metrics: dispatch_total increments on every call.
// ============================================================================

test "U19: metrics — dispatch_total increments" {
    const before = unified.metrics.dispatch_total.load(.monotonic);
    _ = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &f16SafeEnvelope(),
        gemmInput(),
        null,
    );
    _ = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &f16SafeEnvelope(),
        gemmInput(),
        null,
    );
    const after = unified.metrics.dispatch_total.load(.monotonic);
    try std.testing.expect(after >= before + 2);
}

// ============================================================================
// U20 — provider count helper (extension CI assertion).
// ============================================================================

test "U20: providerCount comptime equals tuple length" {
    try std.testing.expectEqual(@as(comptime_int, 3), DefaultDispatcher.providerCount());
}
