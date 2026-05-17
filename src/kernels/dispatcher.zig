// dispatcher.zig — Wave 8.2: auto-dispatcher composing AlgebraicSignature ×
//                  NumericalEnvelope × CostStore over the capability chain.
//
// Why this file exists
// =====================
// Wave 6 WT-C3 landed `mfa_dispatcher_v2.zig` which turns a (op, numeric,
// envelope) query into a `DispatchV2Result` coproduct. That is the LOW-LEVEL
// execution dispatcher — it answers "is the kernel safe to fire right now".
//
// Wave 8.2 lives one layer above: given the SAME inputs plus the 5-case
// Algebraic Signature (canon 127) and the CostStore (canon 137), produce a
// deterministic, auditable `DispatchPlan` that the scheduler can emit. Every
// answer — success, miss, filter, fallback — is a structured plan with a
// reason string, NEVER a silent fallback (the anti-pattern Part V forbids).
//
// Algorithm (plan Part II Wave 8 row B2, canon 127 §2 + §4)
// =========================================================
//   1. Signature hash → comptime lookup: the 5-case Algebraic Signature
//      classifier (pointwise / reduction / contraction / permutation /
//      datadep) plus FUSED multi-op strings routes directly to a preferred
//      provider list. The table is a comptime slice; lookup is `inline for`.
//   2. Envelope filter: providers whose declared NumericalEnvelope is
//      incompatible with `input.max_abs_input` are dropped. This reuses the
//      WT-C3 `envelopeCovers` rule (input ≤ envelope.max_abs_input) so the
//      two dispatchers share the same numeric gate.
//   3. CostStore tiebreak: among surviving providers, pick the cheapest
//      `time_us` for the (kernel_name, backend, shape) key. Confidence
//      reflects CostSource (native_metal = 1.0, simulated = 0.6, etc.).
//   4. Capability fallback: if no CostStore entry and no signature table
//      hit, walk the capability chain (preference order from Spec) and take
//      the first provider that supports (op, numeric). Confidence = 0.5.
//
// Zero-cost contract (plan Part I.5)
// ==================================
//   * `Dispatcher(Spec)` is a namespace type, @sizeOf == 0. Proven by D7.
//   * Signature table is a comptime `[]const SignatureMatch` — `inline for`
//     over it produces straight-line code at the call site.
//   * NO HashMap, NO BoundedArray, NO *anyopaque vtable on the hot path.
//   * Metrics counters are `std.atomic.Value(u64)` — no mutex.
//   * `DispatchPlan` is a plain struct with all fields populated (enum +
//     scalars + static strings). No allocation.
//   * Optional `disabled: bool` field on the Spec folds to dead-code
//     elimination under `-Doptimize=ReleaseFast` when constant.
//
// Canon references
// ================
//   * docs 127 — 5-case Algebraic Signature.
//   * docs 137 — CostStore 4-level taxonomy + source confidence.
//   * docs 140:353 — NumericalEnvelope as a contract primitive.
//   * plan `generic-churning-aho.md` Wave 8 B2 row + Part I.5.

const std = @import("std");
const capability = @import("capability.zig");
const v2 = @import("mfa_dispatcher_v2.zig");
const contract_mod = @import("../ir/kernel_contract.zig");
const coststore_mod = @import("../runtime/coststore.zig");
const signature_mod = @import("../ir/pass/signature.zig");

// Re-export upstream types callers need.
pub const OpKind = capability.OpKind;
pub const NumericClass = capability.NumericClass;
pub const NumericalEnvelope = contract_mod.NumericalEnvelope;
pub const CostStore = coststore_mod.CostStore;
pub const CostKey = coststore_mod.CostKey;
pub const ShapeKey = coststore_mod.ShapeKey;
pub const CostSource = coststore_mod.CostSource;
pub const AlgebraicSignature = signature_mod.SigChar;
// The single-char (5-case) signatures plus multi-char FUSED strings.
// `AlgebraicSignatureSlice` is the string form the table keys on.
pub const AlgebraicSignatureSlice = []const u8;

// ============================================================================
// Provider — the stable enum the plan exposes. A superset of the concrete
// provider types in `capability.zig`: a user can extend `Provider` via Spec
// but the three canonical values map 1:1 with MfaProvider / LlamaCppProvider
// / CpuProvider.
// ============================================================================

pub const Provider = enum(u8) {
    mfa,
    llama,
    cpu,
    /// No provider selected (dispatcher disabled / unknown op). Callers treat
    /// this as a structured "no_provider" plan, not an error.
    none,

    pub fn name(self: Provider) []const u8 {
        return @tagName(self);
    }
};

// ============================================================================
// CostEstimate — populated on every DispatchPlan (D11 assertion).
//
// Fields are fully populated even when cost data is absent — in that case
// we report roofline-style estimates from signature type (pointwise reads
// less than contraction, etc.) so downstream scheduler code can still run
// a comparator. `source` records the actual origin so callers can weight
// the estimate against the measured rows.
// ============================================================================

pub const CostEstimate = struct {
    /// FLOPs required by this kernel at the given shape. For CostStore-
    /// backed plans this is copied from `CostEntry.tflops * wallclock_us`.
    /// For roofline fallbacks, derived from shape × signature class.
    flops: f64 = 0,
    /// Peak memory bytes touched by the kernel (scratch + I/O). Roofline
    /// fallback uses sizeof(dtype) * shape product.
    memory_bytes: u64 = 0,
    /// Expected wall-clock time in microseconds. 0 means "no data" when
    /// `source == .roofline_derived` and shape was zero — callers should
    /// treat as unbounded.
    wallclock_us: f32 = 0,
    /// Source of the estimate (same enum as CostStore; .roofline_derived
    /// when we synthesized the numbers from signature class).
    source: CostSource = .roofline_derived,
};

// ============================================================================
// DispatchPlan — the structured answer the scheduler consumes.
//
// Schema: every field is always populated (no sentinels). When the
// dispatcher cannot pick a provider it returns `.provider = .none` with a
// reason string pointing at capability_gaps.md. The scheduler can switch on
// provider and never see a silent zero.
// ============================================================================

pub const DispatchPlan = struct {
    /// Chosen provider. `.none` means "no provider available"; `reason`
    /// carries the explanation (dispatcher.disabled / unknown_op /
    /// no_provider).
    provider: Provider,
    /// Canonical kernel identifier (stable, human-readable). When
    /// provider == .none this is a descriptive tag like "no_provider" so
    /// consumers can still log it.
    kernel_id: []const u8,
    /// Short reason string (static; NEVER allocPrint). Encodes the decision
    /// source: "sig_hash:<8> match" / "cost_winner" / "capability_fallback"
    /// / "dispatcher.disabled" / "unknown_op" / "no_provider".
    reason: []const u8,
    /// Confidence in [0, 1]. Hash-match = 1.0, cost tiebreak = 0.8,
    /// capability fallback = 0.5, disabled/unknown = 0.0.
    confidence: f32,
    /// Cost estimate fields (flops / memory / wallclock_us / source).
    cost_estimate: CostEstimate,
    /// Optional URL into `docs/capability_gaps.md` for .none plans. Null
    /// when a provider was selected successfully.
    gaps_url: ?[]const u8 = null,

    pub fn format(self: DispatchPlan, writer: *std.io.Writer) !void {
        try writer.print(
            "DispatchPlan{{ provider={s}, kernel_id=\"{s}\", reason=\"{s}\", " ++
                "confidence={d:.2}, cost_us={d:.2}, cost_source={s} }}",
            .{
                self.provider.name(),
                self.kernel_id,
                self.reason,
                self.confidence,
                self.cost_estimate.wallclock_us,
                @tagName(self.cost_estimate.source),
            },
        );
    }
};

// ============================================================================
// SignatureMatch — one comptime row in the signature→candidate-providers
// table. Canon 127 exposes 5 irreducible classes (CPRTD) plus FUSED strings
// (e.g. "RPCPCP" for fused_rms_gate_up). Each row lists preferred providers
// in priority order.
// ============================================================================

pub const SignatureMatch = struct {
    /// Comptime signature string. Matched exactly, then by prefix when
    /// `prefix_match = true`. For single-char rows the prefix match lets
    /// a "C" rule cover any contraction op.
    sig: AlgebraicSignatureSlice,
    /// Whether `sig` matches ops whose signature starts with this string
    /// (e.g. "C" matches "C", "CC", "CP..."), or must equal exactly.
    /// Default false (exact match) so multi-char fused rules are specific.
    prefix_match: bool = false,
    /// Preferred providers, in order. First that passes envelope + capability
    /// wins. When empty, this row is a "no preference" marker that sends
    /// the dispatcher to the CostStore tiebreak path.
    candidates: []const Provider,
    /// Human-readable tag for the reason string (e.g. "pointwise").
    note: []const u8 = "",
};

// ============================================================================
// DispatcherSpec — the comptime configuration bag.
// ============================================================================

/// DispatcherSpec carries the comptime-known POLICY (signature table,
/// preference order, cost backend, disabled flag). The provider TUPLE is
/// passed as a separate `Providers: anytype` parameter to `Dispatcher`
/// because Zig struct fields cannot hold `anytype` directly. Keeping the
/// two parameters separate also makes `Dispatcher(Spec, Providers)`
/// composable: one Spec works for multiple provider chains (unit tests,
/// production, restricted sandboxes).
pub const DispatcherSpec = struct {
    /// Schema version. Bumped when the struct layout or field semantics
    /// change in a way that requires migrations.
    schema_version: u8 = 1,
    /// Comptime signature → provider-candidates table. Canon 127: 5 cases
    /// plus fused strings. Order matters — first matching row wins.
    signature_table: []const SignatureMatch,
    /// Default preference order used as the ultimate fallback. When a
    /// signature row is absent AND the CostStore has no entry, we walk
    /// this list and take the first provider whose capability covers
    /// (op, numeric).
    preference_order: []const Provider,
    /// Backend tag used when querying the CostStore (e.g. "metal-m1max").
    cost_backend: []const u8 = "metal-m1max",
    /// Master disable flag. When true, every dispatch returns a plan with
    /// `.provider = .cpu` and reason = "dispatcher.disabled". Mirrors the
    /// v2 dispatcher's feature flag.
    disabled: bool = false,
};

// ============================================================================
// Metrics — scrape-safe atomic counters.
// ============================================================================

pub const Metrics = struct {
    dispatch_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    sig_hash_matches: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cost_winners: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    capability_fallbacks: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    no_provider_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    disabled_returns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn snapshot(self: *const Metrics) struct {
        dispatch_total: u64,
        sig_hash_matches: u64,
        cost_winners: u64,
        capability_fallbacks: u64,
        no_provider_total: u64,
        disabled_returns: u64,
    } {
        return .{
            .dispatch_total = self.dispatch_total.load(.monotonic),
            .sig_hash_matches = self.sig_hash_matches.load(.monotonic),
            .cost_winners = self.cost_winners.load(.monotonic),
            .capability_fallbacks = self.capability_fallbacks.load(.monotonic),
            .no_provider_total = self.no_provider_total.load(.monotonic),
            .disabled_returns = self.disabled_returns.load(.monotonic),
        };
    }
};

pub var metrics: Metrics = .{};

// ============================================================================
// Internal helpers
// ============================================================================

/// Canonical kernel_id: "<op>_<provider>" for successful plans. Uses
/// comptime formatting via a small lookup so we return a static slice and
/// never allocPrint on the hot path.
inline fn canonicalKernelId(op: OpKind, provider: Provider) []const u8 {
    return switch (provider) {
        .mfa => switch (op) {
            .gemm, .batch_gemm => "mfa_gemm",
            .attention, .flash_attention => "mfa_flash_attention",
            .rmsnorm => "mfa_rmsnorm",
            .layernorm => "mfa_layernorm",
            .gelu => "mfa_gelu",
            .silu => "mfa_silu",
            .add => "mfa_add",
            .cast => "mfa_cast",
            .conv3d => "mfa_conv3d",
            else => "mfa_generic",
        },
        .llama => switch (op) {
            .gemm, .batch_gemm => "llama_gemm",
            .attention, .flash_attention => "llama_flash_attention",
            .paged_attention => "llama_paged_attention",
            .sliding_window_attention => "llama_sliding_attention",
            .rmsnorm => "llama_rmsnorm",
            .layernorm => "llama_layernorm",
            .swiglu => "llama_swiglu",
            .geglu => "llama_geglu",
            .silu => "llama_silu",
            .gelu => "llama_gelu",
            .add => "llama_add",
            .cast => "llama_cast",
            .rope => "llama_rope",
            .softmax => "llama_softmax",
            .embedding => "llama_embedding",
            .conv1d => "llama_conv1d",
            .conv2d => "llama_conv2d",
            else => "llama_generic",
        },
        .cpu => switch (op) {
            .gemm, .batch_gemm => "cpu_sgemm",
            .attention, .flash_attention => "cpu_attention",
            .rmsnorm => "cpu_rmsnorm",
            .layernorm => "cpu_layernorm",
            .silu => "cpu_silu",
            .gelu => "cpu_gelu",
            .swiglu => "cpu_swiglu",
            .add => "cpu_add",
            .cast => "cpu_cast",
            .softmax => "cpu_softmax",
            .rope => "cpu_rope",
            .embedding => "cpu_embedding",
            .cascade_attention_merge_states => "cpu_cascade_merge_ref",
            else => "cpu_generic",
        },
        .none => "no_provider",
    };
}

/// Canonical kernel name used to query the CostStore (lowercased op tag
/// prefixed to a short provider marker). Kept ASCII-stable so entries from
/// `cost_store_native.json` keep matching.
inline fn costStoreKernelName(op: OpKind) []const u8 {
    return switch (op) {
        .gemm, .batch_gemm => "gemm",
        .attention, .flash_attention, .paged_attention, .sliding_window_attention, .cascade_attention, .cascade_attention_merge_states => "flash_attention",
        .rmsnorm => "rms_norm",
        .layernorm => "layer_norm",
        .swiglu => "swiglu",
        .geglu => "geglu",
        .silu => "silu",
        .gelu => "gelu",
        .add => "add",
        .cast => "cast",
        .rope => "rope",
        .softmax => "softmax",
        .embedding => "embedding",
        .conv1d => "conv1d",
        .conv2d => "conv2d",
        .conv3d => "conv3d",
        else => "unknown",
    };
}

/// Comptime-walk `Providers` to check whether the provider named by
/// `provider` (the plan-level enum) supports (op, numeric). Returns true on
/// first match; false when no matching provider type exists OR the matching
/// provider rejects the (op, numeric).
///
/// We can't cast a runtime enum to a comptime type, so we map the enum to
/// the provider's comptime name (mfa / llama_cpp / cpu_fallback) and walk
/// the Providers tuple once. User-defined providers participate via their
/// own `ProviderSpec.name`.
inline fn capabilityCovers(
    comptime Providers: anytype,
    provider: Provider,
    op: OpKind,
    numeric: NumericClass,
) bool {
    // Walk the comptime provider tuple; match by spec.name() so user-defined
    // provider types participate via their own ProviderSpec.name. This keeps
    // the hot path at one pass over a comptime-known tuple.
    const target_name: []const u8 = switch (provider) {
        .mfa => "mfa",
        .llama => "llama_cpp",
        .cpu => "cpu_fallback",
        .none => return false,
    };
    inline for (Providers) |P| {
        if (std.mem.eql(u8, P.spec.name, target_name)) {
            return P.supportsOp(op, numeric);
        }
    }
    return false;
}

/// The first Provider in `preference_order` whose Spec supports (op, numeric),
/// or `.none` when the chain is exhausted.
inline fn capabilityFirstOn(
    comptime Providers: anytype,
    preference_order: []const Provider,
    op: OpKind,
    numeric: NumericClass,
) Provider {
    for (preference_order) |p| {
        if (capabilityCovers(Providers, p, op, numeric)) return p;
    }
    return .none;
}

/// Envelope check identical to v2 dispatcher's gate, kept inline so the two
/// paths share the same numeric rule.
inline fn envelopeCovers(env: *const NumericalEnvelope, input_max_abs: f32) bool {
    if (!(env.max_abs_input > 0.0)) return false;
    if (std.math.isNan(input_max_abs)) return false;
    return input_max_abs <= env.max_abs_input;
}

/// Roofline-style cost fallback when CostStore has no data. Uses shape
/// extents from `shape` when provided; otherwise returns zeros. The
/// numbers are DELIBERATELY coarse — they are meant to give a comparator
/// signal, not a precise estimate.
inline fn rooflineEstimate(op: OpKind, shape: ShapeKey) CostEstimate {
    const m: u64 = @intCast(@max(shape.m, 1));
    const k: u64 = @intCast(@max(shape.k, 1));
    const n: u64 = @intCast(@max(shape.n, 1));
    const seq: u64 = @intCast(@max(shape.seq, 1));
    const batch: u64 = @intCast(@max(shape.batch, 1));
    switch (op) {
        .gemm, .batch_gemm => {
            const flops: f64 = @as(f64, @floatFromInt(2 * m * n * k));
            const bytes: u64 = (m * k + k * n + m * n) * 2; // fp16 default
            return .{
                .flops = flops,
                .memory_bytes = bytes,
                .wallclock_us = 0,
                .source = .roofline_derived,
            };
        },
        .attention, .flash_attention, .paged_attention, .sliding_window_attention => {
            const flops: f64 = @as(f64, @floatFromInt(4 * batch * seq * seq * n));
            const bytes: u64 = (batch * seq * n) * 2 * 4;
            return .{
                .flops = flops,
                .memory_bytes = bytes,
                .wallclock_us = 0,
                .source = .roofline_derived,
            };
        },
        .rmsnorm, .layernorm => {
            const flops: f64 = @as(f64, @floatFromInt(6 * m * n));
            const bytes: u64 = (m * n) * 2 * 2;
            return .{
                .flops = flops,
                .memory_bytes = bytes,
                .wallclock_us = 0,
                .source = .roofline_derived,
            };
        },
        else => return .{
            .flops = 0,
            .memory_bytes = 0,
            .wallclock_us = 0,
            .source = .roofline_derived,
        },
    }
}

/// Best-cost CostStore entry for (kernel_name, backend, shape) across a
/// fixed list of provider "backend suffix" hints. We query each candidate
/// as `<backend_prefix>-<suffix>` so the caller's cost_store can track
/// MFA and llama.cpp separately under the same store.
///
/// Returns the cheapest entry's provider + CostEstimate, or null when no
/// entry matched any candidate.
fn bestCostFor(
    cost_store: *const CostStore,
    candidates: []const Provider,
    op: OpKind,
    shape: ShapeKey,
    cost_backend: []const u8,
) ?struct { provider: Provider, cost: CostEstimate } {
    const kernel_name = costStoreKernelName(op);
    var best_provider: Provider = .none;
    var best_time_us: f32 = std.math.floatMax(f32);
    var best_source: CostSource = .roofline_derived;
    var best_tflops: f32 = 0;

    for (candidates) |p| {
        // Keys we look up: exact backend tag first (when caller seeded a
        // single backend), then a per-provider suffixed variant for multi-
        // provider stores. We accept the first finite `time_us` for each.
        const key = CostKey{
            .kernel_name = kernel_name,
            .backend = cost_backend,
            .level = .l1_independent,
            .shape = shape,
            .label = providerLabel(p),
        };
        if (cost_store.find(key)) |entry| {
            if (entry.time_us > 0 and entry.time_us < best_time_us) {
                best_time_us = entry.time_us;
                best_provider = p;
                best_source = entry.source;
                best_tflops = entry.tflops;
            }
        }
    }

    if (best_provider == .none) return null;
    const seconds: f64 = @as(f64, best_time_us) * 1e-6;
    const flops: f64 = if (best_tflops > 0)
        @as(f64, best_tflops) * 1e12 * seconds
    else
        0;
    return .{
        .provider = best_provider,
        .cost = .{
            .flops = flops,
            .memory_bytes = 0,
            .wallclock_us = best_time_us,
            .source = best_source,
        },
    };
}

/// Canonical cost-store label suffix per provider so different providers
/// writing into the same store don't collide. Matches the `label` field
/// on CostKey (see coststore.zig:116).
inline fn providerLabel(p: Provider) []const u8 {
    return switch (p) {
        .mfa => "mfa",
        .llama => "llama",
        .cpu => "cpu",
        .none => "",
    };
}

/// Hash an AlgebraicSignature string to a truncated u32. Stable across runs
/// given the same input. Exposed for tests + callers who want to log the
/// hash alongside the plan (the plan itself returns a static reason string
/// so comparisons remain allocation-free and lifetime-stable).
pub fn sigHash(sig: AlgebraicSignatureSlice) u32 {
    var hasher = std.hash.Wyhash.init(0xc0fe);
    hasher.update(sig);
    const full = hasher.final();
    return @truncate(full);
}

/// Pick the static reason string for a sig-hash match. We emit one of 6
/// canonical tags per signature class so the return value is a comptime
/// string constant — no buffer, no allocation, identical across calls.
/// Callers wanting the hash hex can compute it themselves via `sigHash`.
fn sigReasonFor(sig: AlgebraicSignatureSlice) []const u8 {
    if (sig.len == 0) return "sig_match";
    return switch (sig[0]) {
        'C' => "sig_hash:C match (contraction)",
        'R' => "sig_hash:R match (reduction)",
        'P' => "sig_hash:P match (pointwise)",
        'T' => "sig_hash:T match (permutation)",
        'D' => "sig_hash:D match (datadep)",
        'F' => "sig_hash:F match (fused)",
        else => "sig_hash match",
    };
}

// ============================================================================
// Dispatcher(Spec) — comptime-parametrized namespace.
// ============================================================================

/// Build a monomorphized Dispatcher namespace from a comptime Spec.
///
/// Usage:
///     const Spec = DispatcherSpec{
///         .Providers = .{ capability.MfaProvider, capability.LlamaCppProvider, capability.CpuProvider },
///         .signature_table = &.{
///             .{ .sig = "C", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "contraction" },
///             .{ .sig = "R", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "reduction" },
///             .{ .sig = "P", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "pointwise" },
///             .{ .sig = "T", .prefix_match = true, .candidates = &.{ .llama, .cpu }, .note = "permutation" },
///             .{ .sig = "D", .prefix_match = true, .candidates = &.{ .llama, .cpu }, .note = "datadep" },
///         },
///         .preference_order = &.{ .mfa, .llama, .cpu },
///     };
///     const Dispatcher = @This().Dispatcher(Spec);
///     const plan = Dispatcher.dispatch("C", .gemm, .f16, &env, &cost_store, shape, input_max_abs);
pub fn Dispatcher(comptime Spec: DispatcherSpec, comptime Providers: anytype) type {
    // Compile-time sanity — Providers must expose supportsOp / supportNote / spec.
    comptime {
        for (Providers) |P| {
            if (!@hasDecl(P, "supportsOp")) {
                @compileError("Dispatcher: each Provider must expose inline fn supportsOp(OpKind, NumericClass) bool");
            }
            if (!@hasDecl(P, "supportNote")) {
                @compileError("Dispatcher: each Provider must expose inline fn supportNote(OpKind, NumericClass) ?[]const u8");
            }
            if (!@hasDecl(P, "spec")) {
                @compileError("Dispatcher: each Provider must expose `spec: ProviderSpec`");
            }
        }
    }

    return struct {
        /// Witness that the namespace is zero-size (no runtime fields).
        pub const zero_cost_witness: void = {};
        /// Comptime-exposed spec for tests + introspection.
        pub const spec: DispatcherSpec = Spec;

        /// The top-level dispatch entry. Returns a fully populated
        /// `DispatchPlan` — never a sentinel, never allocates.
        ///
        /// Args:
        ///   signature  — the AlgebraicSignature string of the subgraph /
        ///                op (e.g. "C", "R", "RPCPCP"). Borrowed.
        ///   op         — the OpKind the scheduler wants to dispatch.
        ///   numeric    — the NumericClass of the op's inputs.
        ///   envelope   — pointer to the op's NumericalEnvelope. Borrowed.
        ///   cost_store — pointer to the process CostStore. Borrowed.
        ///   shape      — ShapeKey for CostStore lookups. May be zeroed.
        ///   input_max_abs — measured / bounded max |x| of the input. Used
        ///                   by the envelope filter (same rule as v2).
        pub inline fn dispatch(
            signature: AlgebraicSignatureSlice,
            op: OpKind,
            numeric: NumericClass,
            envelope: *const NumericalEnvelope,
            cost_store: *const CostStore,
            shape: ShapeKey,
            input_max_abs: f32,
        ) DispatchPlan {
            _ = metrics.dispatch_total.fetchAdd(1, .monotonic);

            // ---- Feature flag: disabled → structured cpu fallback ----
            if (Spec.disabled) {
                _ = metrics.disabled_returns.fetchAdd(1, .monotonic);
                return .{
                    .provider = .cpu,
                    .kernel_id = canonicalKernelId(op, .cpu),
                    .reason = "dispatcher.disabled",
                    .confidence = 0.0,
                    .cost_estimate = rooflineEstimate(op, shape),
                    .gaps_url = null,
                };
            }

            // ---- Step 1: signature hash → candidate providers ---------
            // Walk the comptime table; first match wins. Prefix-match rows
            // accept any signature starting with `row.sig`. The matched
            // row's `.note` is not consumed here — the reason string is a
            // static comptime tag keyed off the leading signature char, so
            // we avoid runtime string formatting on the hot path.
            var sig_candidates: []const Provider = &.{};
            var sig_matched: bool = false;
            inline for (Spec.signature_table) |row| {
                if (!sig_matched) {
                    const hit = if (row.prefix_match)
                        signature.len >= row.sig.len and std.mem.eql(u8, signature[0..row.sig.len], row.sig)
                    else
                        std.mem.eql(u8, signature, row.sig);
                    if (hit) {
                        sig_candidates = row.candidates;
                        sig_matched = true;
                    }
                }
            }

            // ---- Step 2: envelope filter ------------------------------
            const envelope_ok = envelopeCovers(envelope, input_max_abs);

            // ---- Step 3: CostStore lookup among survivors -------------
            // Consider only candidates that (a) capability-cover (op, numeric)
            // and (b) pass the envelope gate. When no table hit, candidates
            // fall through to the preference_order path below.
            if (sig_matched and envelope_ok and sig_candidates.len > 0) {
                // Filter to capability-supporting providers first.
                var ok_buf: [8]Provider = undefined;
                var ok_len: usize = 0;
                for (sig_candidates) |p| {
                    if (ok_len >= ok_buf.len) break;
                    if (capabilityCovers(Providers, p, op, numeric)) {
                        ok_buf[ok_len] = p;
                        ok_len += 1;
                    }
                }
                if (ok_len > 0) {
                    // Prefer the CostStore winner if any entry exists.
                    if (bestCostFor(cost_store, ok_buf[0..ok_len], op, shape, Spec.cost_backend)) |hit| {
                        _ = metrics.cost_winners.fetchAdd(1, .monotonic);
                        return .{
                            .provider = hit.provider,
                            .kernel_id = canonicalKernelId(op, hit.provider),
                            .reason = "cost_winner",
                            .confidence = 0.8,
                            .cost_estimate = hit.cost,
                            .gaps_url = null,
                        };
                    }
                    // No cost data → signature-hash selection wins with the
                    // first capability-cleared candidate. This is the
                    // deterministic "hash match" path (confidence 1.0).
                    _ = metrics.sig_hash_matches.fetchAdd(1, .monotonic);
                    return .{
                        .provider = ok_buf[0],
                        .kernel_id = canonicalKernelId(op, ok_buf[0]),
                        .reason = sigReasonFor(signature),
                        .confidence = 1.0,
                        .cost_estimate = rooflineEstimate(op, shape),
                        .gaps_url = null,
                    };
                }
            }

            // ---- Step 4: capability fallback --------------------------
            // Either envelope failed (sig_matched but numeric unsafe), or
            // no signature row matched, or no candidate supports (op,
            // numeric). Walk the preference_order and emit a plan.
            const fallback_provider = capabilityFirstOn(Providers, Spec.preference_order, op, numeric);
            if (fallback_provider == .none) {
                _ = metrics.no_provider_total.fetchAdd(1, .monotonic);
                // Structured "no_provider" plan — the reason describes why.
                const reason: []const u8 = if (!sig_matched)
                    "unknown_op"
                else if (!envelope_ok)
                    "envelope_rejected_no_fallback"
                else
                    "no_provider";
                return .{
                    .provider = .none,
                    .kernel_id = "no_provider",
                    .reason = reason,
                    .confidence = 0.0,
                    .cost_estimate = rooflineEstimate(op, shape),
                    .gaps_url = "docs/capability_gaps.md",
                };
            }

            _ = metrics.capability_fallbacks.fetchAdd(1, .monotonic);
            const reason: []const u8 = if (!sig_matched)
                "capability_fallback (unknown_sig)"
            else if (!envelope_ok)
                "capability_fallback (envelope_rejected)"
            else
                "capability_fallback";
            return .{
                .provider = fallback_provider,
                .kernel_id = canonicalKernelId(op, fallback_provider),
                .reason = reason,
                .confidence = 0.5,
                .cost_estimate = rooflineEstimate(op, shape),
                .gaps_url = null,
            };
        }

        /// Comptime-known count of providers (ForwardCI assertion helper).
        pub fn providerCount() comptime_int {
            return Providers.len;
        }
    };
}

// ============================================================================
// Default specs — the canonical Wave 8.2 tuple. Callers wanting bespoke
// behavior can instantiate `Dispatcher(.{ ... })` themselves.
// ============================================================================

/// The canonical signature table matching canon 127's 5-case classifier.
pub const DefaultSignatureTable = [_]SignatureMatch{
    // Contraction ops: matmul / GEMM. MFA wins on Metal; llama covers the
    // quantized + f32 CPU paths.
    .{ .sig = "C", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "contraction" },
    // Reduction ops: rmsnorm / layernorm / softmax. MFA has encoders wired.
    .{ .sig = "R", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "reduction" },
    // Pointwise: silu / gelu / add / cast. MFA ships encoders; llama+cpu cover.
    .{ .sig = "P", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "pointwise" },
    // Permutation: transpose / reshape. No MFA specialization; llama+cpu.
    .{ .sig = "T", .prefix_match = true, .candidates = &.{ .llama, .cpu }, .note = "permutation" },
    // Data-dependent: embedding / gather. Llama+cpu.
    .{ .sig = "D", .prefix_match = true, .candidates = &.{ .llama, .cpu }, .note = "datadep" },
    // Fused: defer to specific named strings. Attention fused "F".
    .{ .sig = "F", .prefix_match = true, .candidates = &.{ .mfa, .llama, .cpu }, .note = "fused" },
};

/// Canonical DispatcherSpec — policy without the provider tuple. The tuple
/// is passed separately to `Dispatcher(Spec, Providers)` because Zig struct
/// fields cannot hold `anytype`.
pub const DefaultSpec: DispatcherSpec = .{
    .signature_table = &DefaultSignatureTable,
    .preference_order = &.{ .mfa, .llama, .cpu },
    .cost_backend = "metal-m1max",
    .disabled = false,
};

/// Canonical provider tuple — MFA → llama.cpp → CPU fallback.
pub const DefaultProviderTuple = .{
    capability.MfaProvider,
    capability.LlamaCppProvider,
    capability.CpuProvider,
};

/// Production dispatcher instance. Wire-in point for WT-C5.
pub const DefaultDispatcher = Dispatcher(DefaultSpec, DefaultProviderTuple);

/// Dispatcher with the disabled flag — for A/B validation + tests.
pub const DisabledDispatcher = Dispatcher(.{
    .signature_table = &DefaultSignatureTable,
    .preference_order = &.{ .mfa, .llama, .cpu },
    .cost_backend = "metal-m1max",
    .disabled = true,
}, DefaultProviderTuple);

// ============================================================================
// Smoke tests — standalone `zig test` sanity. Full property suite lives in
// `src/test_dispatcher.zig`.
// ============================================================================

test "smoke: DefaultDispatcher compiles and returns a plan" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const plan = DefaultDispatcher.dispatch(
        "C",
        .gemm,
        .f16,
        &env,
        &cs,
        .{ .m = 256, .k = 256, .n = 256 },
        10.0,
    );
    try std.testing.expect(plan.provider != .none);
}

test "smoke: @sizeOf(DefaultDispatcher) == 0" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DefaultDispatcher));
}
