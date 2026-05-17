// unified_dispatcher.zig — U4 FOUNDATION: one import, one namespace, one
// DispatchPlan. Consolidates Wave 6 (DispatchV2Result coproduct) × Wave 7.3
// (capability query) × Wave 8.2 (Dispatcher(Spec)) without retiring any of
// them. See `docs/u4_unified_dispatcher_research_2026_04_19.md` — ADD not MERGE.
//
// Pipeline (per call):
//   1. user `envelope_gate(env, input)` — defaults to Wave 6 rule.
//   2. Wave 8.2 Dispatcher: signature_table → CostStore → preference_order.
//   3. Output: `DispatchPlan` (re-exported), fully populated, no allocation.
//
// Zero-cost contract:
//   * `UnifiedDispatcher(Spec, Providers)` is a namespace; @sizeOf == 0.
//   * `envelope_gate` is a comptime function pointer; the default path
//     devirtualizes to an inline call. The override branch is guarded by
//     a `comptime` test that Zig folds away when gate == default.
//
// Canon: docs 127 (signature), 137 (cost), 140:353 (envelope), plan
// `generic-churning-aho.md` U4 row.

const std = @import("std");

const capability = @import("capability.zig");
const v2 = @import("mfa_dispatcher_v2.zig");
const dispatcher82 = @import("dispatcher.zig");
const contract_mod = @import("../ir/kernel_contract.zig");
const coststore_mod = @import("../runtime/coststore.zig");

// Re-exports so one `@import` gives callers the full vocabulary.

pub const OpKind = capability.OpKind;
pub const NumericClass = capability.NumericClass;
pub const NumericalEnvelope = contract_mod.NumericalEnvelope;
pub const Provider = dispatcher82.Provider;
pub const DispatchPlan = dispatcher82.DispatchPlan;
pub const CostEstimate = dispatcher82.CostEstimate;
pub const SignatureMatch = dispatcher82.SignatureMatch;
pub const AlgebraicSignatureSlice = dispatcher82.AlgebraicSignatureSlice;
pub const CostStore = coststore_mod.CostStore;
pub const ShapeKey = coststore_mod.ShapeKey;
pub const CostSource = coststore_mod.CostSource;
pub const DispatchV2Result = v2.DispatchV2Result;
pub const RejectReason = v2.RejectReason;

// Input — groups the Wave 8.2 `(shape, input_max_abs)` pair. Only
// `max_abs_input` is consumed by the default envelope_gate; shape is
// forwarded to Wave 8.2 for CostStore lookup. Extra fields (zero-copy,
// dtype_out) will be added when a caller actually needs them.
pub const Input = struct {
    max_abs_input: f32 = 0,
    shape: ShapeKey = .{},
};

// EnvelopeGate — injectable numeric gate. Wave 8.2 hard-codes
// `input.max_abs_input <= env.max_abs_input`; U4 makes it swappable so
// callers with stronger contracts (accumulator dtype, epsilon) can plug in.
// The default reproduces the Wave 8.2 rule so parity is by construction.
pub const EnvelopeGateFn = *const fn (env: *const NumericalEnvelope, input: Input) bool;

pub fn defaultEnvelopeGate(env: *const NumericalEnvelope, input: Input) bool {
    if (!(env.max_abs_input > 0.0)) return false;
    if (std.math.isNan(input.max_abs_input)) return false;
    return input.max_abs_input <= env.max_abs_input;
}

// UnifiedSpec — comptime policy bag. Superset of `DispatcherSpec` with
// `envelope_gate`. The provider tuple is passed separately (Zig struct
// fields can't hold `anytype`), same convention as Wave 8.2.
pub const UnifiedSpec = struct {
    schema_version: u8 = 1,
    signature_table: []const SignatureMatch,
    preference_order: []const Provider,
    cost_backend: []const u8 = "metal-m1max",
    disabled: bool = false,
    envelope_gate: EnvelopeGateFn = &defaultEnvelopeGate,
};

// Metrics — U4-specific counters. The underlying Wave 8.2 counters continue
// to fire from the inner dispatcher path.
pub const Metrics = struct {
    dispatch_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    envelope_gate_overridden_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    envelope_gate_rejects_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn snapshot(self: *const Metrics) struct {
        dispatch_total: u64,
        envelope_gate_overridden_total: u64,
        envelope_gate_rejects_total: u64,
    } {
        return .{
            .dispatch_total = self.dispatch_total.load(.monotonic),
            .envelope_gate_overridden_total = self.envelope_gate_overridden_total.load(.monotonic),
            .envelope_gate_rejects_total = self.envelope_gate_rejects_total.load(.monotonic),
        };
    }
};

pub var metrics: Metrics = .{};

// Project a DispatchPlan into the Wave 6 coproduct for callers that want
// exhaustive switch semantics. Classification rule: provider==.none AND
// reason contains "envelope" → .rejected; provider==.none otherwise →
// .skipped; provider != .none → .validated.
pub fn planToCoproduct(plan: DispatchPlan, op: OpKind, numeric: NumericClass) DispatchV2Result {
    if (plan.provider == .none) {
        if (std.mem.indexOf(u8, plan.reason, "envelope") != null) {
            return .{ .rejected = .{
                .provider_name = "<none>",
                .op = op,
                .numeric = numeric,
                .reason = .envelope_max_abs_input_exceeded,
                .detail = plan.reason,
                .gaps_url = plan.gaps_url,
            } };
        }
        return .{ .skipped = .{
            .op = op,
            .numeric = numeric,
            .gap = .{
                .provider_name = "<unified_fallback>",
                .op = op,
                .numeric = numeric,
                .note = plan.reason,
                .upstream_ticket_url = plan.gaps_url,
            },
        } };
    }
    return .{ .validated = .{
        .provider_name = plan.provider.name(),
        .op = op,
        .numeric = numeric,
        .note = plan.reason,
        .input_max_abs = 0.0,
        .envelope_dtype_in = "",
    } };
}

// UnifiedDispatcher(Spec, Providers) — the one namespace. `Providers` is a
// comptime tuple following the same contract as Wave 8.2 (`supportsOp`,
// `supportNote`, `spec`). The custom envelope_gate check runs BEFORE
// delegating to Wave 8.2, so the override never needs to touch the inner.
pub fn UnifiedDispatcher(comptime Spec: UnifiedSpec, comptime Providers: anytype) type {
    comptime {
        for (Providers) |P| {
            if (!@hasDecl(P, "supportsOp")) {
                @compileError("UnifiedDispatcher: each Provider must expose inline fn supportsOp(OpKind, NumericClass) bool");
            }
            if (!@hasDecl(P, "supportNote")) {
                @compileError("UnifiedDispatcher: each Provider must expose inline fn supportNote(OpKind, NumericClass) ?[]const u8");
            }
            if (!@hasDecl(P, "spec")) {
                @compileError("UnifiedDispatcher: each Provider must expose `spec: ProviderSpec`");
            }
        }
    }

    const InnerSpec: dispatcher82.DispatcherSpec = .{
        .schema_version = Spec.schema_version,
        .signature_table = Spec.signature_table,
        .preference_order = Spec.preference_order,
        .cost_backend = Spec.cost_backend,
        .disabled = Spec.disabled,
    };
    const Inner = dispatcher82.Dispatcher(InnerSpec, Providers);

    // Folds away when the user left the default gate in place; then U4 is
    // byte-identical to Wave 8.2 by construction.
    const gate_is_default: bool = Spec.envelope_gate == &defaultEnvelopeGate;

    return struct {
        /// @sizeOf witness (test U7). Carries zero runtime state.
        pub const zero_cost_witness: void = {};
        /// Spec exposed for tests / introspection.
        pub const spec: UnifiedSpec = Spec;
        /// Comptime flag — true when envelope_gate is the default pointer.
        pub const envelope_gate_is_default: bool = gate_is_default;

        /// Dispatch one op and return a fully populated DispatchPlan.
        /// When the custom envelope_gate rejects, emit an
        /// `envelope_rejected_by_custom_gate` plan without invoking Wave 8.2.
        /// Otherwise delegate to Wave 8.2 (byte-parity on the default path).
        pub inline fn dispatch(
            signature: AlgebraicSignatureSlice,
            op: OpKind,
            numeric: NumericClass,
            envelope: *const NumericalEnvelope,
            input: Input,
            cost_store: ?*const CostStore,
        ) DispatchPlan {
            _ = metrics.dispatch_total.fetchAdd(1, .monotonic);

            if (comptime !gate_is_default) {
                _ = metrics.envelope_gate_overridden_total.fetchAdd(1, .monotonic);
                if (!Spec.envelope_gate(envelope, input)) {
                    _ = metrics.envelope_gate_rejects_total.fetchAdd(1, .monotonic);
                    return envelope_reject_plan;
                }
            }

            const effective_cost_store: *const CostStore = cost_store orelse emptyCostStore();
            return Inner.dispatch(
                signature,
                op,
                numeric,
                envelope,
                effective_cost_store,
                input.shape,
                input.max_abs_input,
            );
        }

        /// Convenience: dispatch AND project into Wave 6 coproduct.
        pub inline fn dispatchCoproduct(
            signature: AlgebraicSignatureSlice,
            op: OpKind,
            numeric: NumericClass,
            envelope: *const NumericalEnvelope,
            input: Input,
            cost_store: ?*const CostStore,
        ) DispatchV2Result {
            const plan = dispatch(signature, op, numeric, envelope, input, cost_store);
            return planToCoproduct(plan, op, numeric);
        }

        /// Comptime provider count helper (CI assertion).
        pub fn providerCount() comptime_int {
            return Providers.len;
        }
    };
}

// Empty CostStore singleton — used when the caller passes `null` for
// `cost_store`. Wave 8.2's `bestCostFor` iterates `entries.items`, which is
// empty here, so the dispatcher falls through to the signature-match path
// — byte-identical to passing a real but empty CostStore. Lifetime = program.
var empty_cost_store_storage: CostStore = undefined;
var empty_cost_store_once = std.once(initEmptyCostStore);

fn initEmptyCostStore() void {
    empty_cost_store_storage = CostStore.init(std.heap.page_allocator) catch
        @panic("unified_dispatcher: failed to init empty CostStore singleton");
}

fn emptyCostStore() *const CostStore {
    empty_cost_store_once.call();
    return &empty_cost_store_storage;
}

// Plan emitted when a custom envelope_gate rejects, short-circuiting
// Wave 8.2. The reason starts with "envelope_" so `planToCoproduct`
// classifies it as `.rejected`, matching Wave 6 semantics.
const envelope_reject_plan: DispatchPlan = .{
    .provider = .none,
    .kernel_id = "no_provider",
    .reason = "envelope_rejected_by_custom_gate",
    .confidence = 0.0,
    .cost_estimate = .{
        .flops = 0,
        .memory_bytes = 0,
        .wallclock_us = 0,
        .source = .roofline_derived,
    },
    .gaps_url = "docs/u4_unified_dispatcher_research_2026_04_19.md",
};

// Default instantiations — same semantics as Wave 8.2, exposed through the
// U4 namespace so callers get the full API with one import.
pub const DefaultSignatureTable = dispatcher82.DefaultSignatureTable;
pub const DefaultProviderTuple = dispatcher82.DefaultProviderTuple;

pub const DefaultSpec: UnifiedSpec = .{
    .signature_table = &DefaultSignatureTable,
    .preference_order = &.{ .mfa, .llama, .cpu },
    .cost_backend = "metal-m1max",
};

pub const DefaultDispatcher = UnifiedDispatcher(DefaultSpec, DefaultProviderTuple);

pub const DisabledDispatcher = UnifiedDispatcher(.{
    .signature_table = &DefaultSignatureTable,
    .preference_order = &.{ .mfa, .llama, .cpu },
    .cost_backend = "metal-m1max",
    .disabled = true,
}, DefaultProviderTuple);

// Smoke tests — full property suite lives in `src/test_unified_dispatcher.zig`.

test "smoke: DefaultDispatcher.dispatch returns a plan" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        .{ .max_abs_input = 10.0, .shape = .{ .m = 256, .k = 256, .n = 256 } },
        null,
    );
    try std.testing.expect(plan.provider != .none);
}

test "smoke: @sizeOf(DefaultDispatcher) == 0" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DefaultDispatcher));
}

test "smoke: defaultEnvelopeGate mirrors Wave 8.2 rule" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    try std.testing.expect(defaultEnvelopeGate(&env, .{ .max_abs_input = 10.0 }));
    try std.testing.expect(!defaultEnvelopeGate(&env, .{ .max_abs_input = 300.0 }));
    try std.testing.expect(!defaultEnvelopeGate(&env, .{ .max_abs_input = std.math.nan(f32) }));
}
