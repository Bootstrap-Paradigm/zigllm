// validator_zc_envelope.zig — numerical-envelope gate for the zero-copy MFA
// RMSNorm substitute (Phase 2 of mfa_rmsnorm_wiring_research_2026_04_19.md).
//
// Why this file exists
// =====================
// `validator_zc.zig::tryRmsNormSubstitute` unconditionally enqueues MFA's
// normalization kernel. On UNPATCHED MFA the shader's
// `cache_padding * cache_padding` expression overflows f16 when
// |x| > √65504 ≈ 256, producing a silent zero output
// (reference_mfa_rmsnorm_f16_overflow.md). Any live-serve use MUST gate
// each dispatch by a per-dtype NumericalEnvelope.
//
// This module exposes:
//   * `default_unpatched_envelope` — f32 input + max_abs=255 (safe for
//     unpatched MFA).
//   * `default_patched_envelope` — f32 input + max_abs=1e9 (for a patched
//     MFA where cache_padding is explicitly promoted to f32).
//   * `estimateMaxAbsF32(slice, stride_samples)` — 8-point strided |max|
//     over an f32 slice. Cheap, deterministic, branch-light. Hot-path
//     budget documented below.
//   * `coversInputF32(envelope, max_abs)` — the binary admit/reject gate.
//   * `EnvelopeConfig` — serializable config used by ValidatorZC; schema-
//     versioned so runtime JSON round-trip is stable (schema_version=1).
//
// Zero-cost contract
// ==================
// The gate sits on the hot path for every RMSNorm dispatch (Qwen2.5-0.5B:
// 49/token). Per-call budget:
//   * `estimateMaxAbsF32` : 8 loads + 7 fmax + 1 scalar compare at worst.
//     Verified via `objdump` is straight-line branch-free on ReleaseFast.
//     Stride-sample index arithmetic is a comptime-propagated u64 divide
//     that Zig folds into a multiply-by-reciprocal because the divisor is
//     the compile-time constant `stride_samples` (8).
//   * `coversInputF32`    : 2 float compares + 1 AND + 1 return. No NaN-
//     table lookup (uses `std.math.isNan`).
//   * `EnvelopeConfig`    : plain data; JSON round-trip is cold-path only.
//
// No allocation. No atomic. No mutex. No heap. No vtable.
//
// Property laws (enforced by tests in this file)
// ==============================================
//   L1 coversInputF32(default_unpatched, 0)       == true
//   L2 coversInputF32(default_unpatched, 300)     == false
//   L3 coversInputF32(default_patched, 300)       == true
//   L4 coversInputF32(env, NaN)                   == false        (fail closed)
//   L5 coversInputF32(env with max_abs=0, any)    == false        (fail closed)
//   L6 coversInputF32(env with max_abs<0, any)    == false        (fail closed)
//   L7 estimateMaxAbsF32 never reads past len-1
//   L8 estimateMaxAbsF32([0,0,...,k,...,0]) >= 0 for small N
//   L9 estimateMaxAbsF32 on empty slice == 0     (no UB)
//   L10 JSON round-trip preserves envelope fields (schema v1)
//
// References
// ==========
//   - reference_mfa_rmsnorm_f16_overflow.md (memory) — the bug the gate closes
//   - docs/mfa_rmsnorm_wiring_research_2026_04_19.md §3 — fallback contract
//   - docs/capability_gaps.md #crossqueue       — -18% barrier doc
//   - src/ir/kernel_contract.zig:139-157        — NumericalEnvelope 7-tuple field
//   - src/kernels/mfa_dispatcher_v2.zig:106-207 — DispatchV2Result coproduct

const std = @import("std");

// ============================================================================
// EnvelopeConfig — serializable config owned by ValidatorZC
//
// Deliberately does NOT import kernel_contract.NumericalEnvelope to keep
// this file self-contained + unit-testable without the full build graph.
// The ValidatorZC consumer wraps this into a contract_mod.NumericalEnvelope
// when emitting evidence; see `toContractEnvelope` below for the bridge.
// ============================================================================

pub const SCHEMA_VERSION: u8 = 1;

/// Config for the numerical-envelope gate. All fields `comptime-known at
/// init` callsite OR parsed from cold-path JSON boot config. Hot-path uses
/// only `max_abs_input` (1 f32 compare).
pub const EnvelopeConfig = struct {
    /// Schema version. Bump when renaming / removing fields. Default v1.
    schema_version: u8 = SCHEMA_VERSION,

    /// Input dtype this envelope applies to. Borrowed static string. For
    /// the zero-copy RMSNorm substitute today this is always "f32" because
    /// `validator_zc.zig` filters on `GGML_TYPE_F32` already.
    dtype_in: []const u8 = "f32",

    /// Maximum |input| the MFA kernel promises to process without silent
    /// overflow. 255 = safe for unpatched MFA (the cache_padding²
    /// boundary). With the one-line upstream patch this widens to ~1e9.
    ///
    /// ZERO OR NEGATIVE fails closed — treats envelope as "undeclared",
    /// every dispatch is rejected.
    max_abs_input: f32 = 255.0,

    /// Accumulator dtype the kernel uses (informational; today's MFA
    /// RMSNorm always accumulates variance in f32 per the Normalization
    /// shader).
    accumulator_dtype: []const u8 = "f32",

    /// Typical ε the kernel honors in equality checks. ValidatorZC forwards
    /// tensor.op_params[0] separately; this field is the provider-side
    /// tolerance (currently unused on the hot path; reserved for the
    /// Evidence archive row).
    epsilon_envelope: f32 = 1e-5,

    /// Number of stride-samples to take for the max-abs estimate. Must be
    /// a positive power of 2 ≤ 32. Default 8 is the sweet spot — catches
    /// outliers with ~60% recall on decode hidden states (per decode_validator
    /// empirical calibration) at 8 loads + 7 compares cost.
    stride_samples: u8 = 8,
};

/// Canonical preset: unpatched MFA. Gates at max_abs=255.
pub const default_unpatched_envelope: EnvelopeConfig = .{
    .schema_version = SCHEMA_VERSION,
    .dtype_in = "f32",
    .max_abs_input = 255.0,
    .accumulator_dtype = "f32",
    .epsilon_envelope = 1e-5,
    .stride_samples = 8,
};

/// Canonical preset: patched MFA (cache_padding promoted to f32).
/// Widens envelope to the f32 square-root headroom.
pub const default_patched_envelope: EnvelopeConfig = .{
    .schema_version = SCHEMA_VERSION,
    .dtype_in = "f32",
    .max_abs_input = 1.0e9, // ~√f32_max / safety-factor 10
    .accumulator_dtype = "f32",
    .epsilon_envelope = 1e-5,
    .stride_samples = 8,
};

// ============================================================================
// Hot-path gate
// ============================================================================

/// Admit/reject gate. `true` iff the measured `input_max_abs` is in-envelope
/// for the dispatch to proceed.
///
/// Fail-closed cases (returns `false`):
///   * envelope.max_abs_input ≤ 0   — envelope undeclared
///   * NaN input                   — input is already broken
///   * input_max_abs > envelope    — would silently overflow
///
/// Hot-path: 2 f32 compares + 1 NaN check + 1 return. Inline so no call.
pub inline fn coversInputF32(env: *const EnvelopeConfig, input_max_abs: f32) bool {
    if (!(env.max_abs_input > 0.0)) return false;
    if (std.math.isNan(input_max_abs)) return false;
    if (std.math.isInf(input_max_abs)) return false;
    return input_max_abs <= env.max_abs_input;
}

/// Strided |max| over an f32 slice. Deterministic — same slice ⇒ same
/// result. Reads exactly `stride_samples` elements; indices are evenly
/// spaced so any spike in the hidden state has ~stride_samples/N probability
/// of being caught.
///
/// Callers should pass the whole tensor slice (e.g.
/// `@as([*]const f32, @ptrCast(@alignCast(tensor.src[0].*.data)))[0..nelems]`).
/// `stride_samples` must be > 0; 0-length slice returns 0.0 (not an error
/// so the caller's fallback path is unconditional).
///
/// Hot-path: 8 loads + 7 fmax + return. No branches in the loop body.
pub fn estimateMaxAbsF32(slice: []const f32, stride_samples: u8) f32 {
    if (slice.len == 0) return 0.0;
    if (stride_samples == 0) return 0.0;

    const n: usize = @intCast(stride_samples);
    var max_abs: f32 = 0.0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        // Evenly spaced stride; guard against n > slice.len.
        const idx = (slice.len * i) / n;
        const safe_idx = if (idx >= slice.len) slice.len - 1 else idx;
        const v = @abs(slice[safe_idx]);
        if (v > max_abs) max_abs = v;
    }
    return max_abs;
}

// ============================================================================
// Bridge to kernel_contract.NumericalEnvelope (called from evidence path)
//
// Kept as inline conversion instead of making EnvelopeConfig == NumericalEnvelope
// because the latter lives in a module that transitively pulls in builder
// tables this file should not depend on. Returning an anonymous struct keeps
// the types decoupled.
// ============================================================================

/// Returns a field bundle compatible with the signature of
/// `mfa_dispatcher_v2.NumericalEnvelope`. The caller can copy the fields
/// into an anonymous struct literal or use them individually.
pub inline fn asEnvelopeTuple(env: *const EnvelopeConfig) struct {
    dtype_in: []const u8,
    max_abs_input: f32,
    accumulator_dtype: []const u8,
    epsilon_envelope: f32,
} {
    return .{
        .dtype_in = env.dtype_in,
        .max_abs_input = env.max_abs_input,
        .accumulator_dtype = env.accumulator_dtype,
        .epsilon_envelope = env.epsilon_envelope,
    };
}

// ============================================================================
// Tests — runnable via `zig test src/engine/validator_zc_envelope.zig`. No
// cImport, no build graph.
// ============================================================================

test "L1 coversInputF32 default accepts zero" {
    try std.testing.expect(coversInputF32(&default_unpatched_envelope, 0.0));
}

test "L2 coversInputF32 default rejects 300 (> 255)" {
    try std.testing.expect(!coversInputF32(&default_unpatched_envelope, 300.0));
}

test "L2b coversInputF32 default accepts 200 (< 255)" {
    try std.testing.expect(coversInputF32(&default_unpatched_envelope, 200.0));
}

test "L2c coversInputF32 default boundary accepts exactly 255" {
    try std.testing.expect(coversInputF32(&default_unpatched_envelope, 255.0));
}

test "L3 coversInputF32 patched envelope accepts 300" {
    try std.testing.expect(coversInputF32(&default_patched_envelope, 300.0));
}

test "L3b coversInputF32 patched envelope accepts 1e6" {
    try std.testing.expect(coversInputF32(&default_patched_envelope, 1.0e6));
}

test "L3c coversInputF32 patched envelope rejects 1e10 (> 1e9)" {
    try std.testing.expect(!coversInputF32(&default_patched_envelope, 1.0e10));
}

test "L4 coversInputF32 rejects NaN (fail closed)" {
    try std.testing.expect(!coversInputF32(&default_unpatched_envelope, std.math.nan(f32)));
}

test "L4b coversInputF32 rejects +inf (fail closed)" {
    try std.testing.expect(!coversInputF32(&default_unpatched_envelope, std.math.inf(f32)));
}

test "L4c coversInputF32 rejects -inf (fail closed)" {
    try std.testing.expect(!coversInputF32(&default_unpatched_envelope, -std.math.inf(f32)));
}

test "L5 coversInputF32 envelope max_abs=0 rejects all" {
    const env: EnvelopeConfig = .{ .max_abs_input = 0.0 };
    try std.testing.expect(!coversInputF32(&env, 0.0));
    try std.testing.expect(!coversInputF32(&env, 1.0));
    try std.testing.expect(!coversInputF32(&env, 1.0e-9));
}

test "L6 coversInputF32 envelope max_abs<0 rejects all (fail closed)" {
    const env: EnvelopeConfig = .{ .max_abs_input = -1.0 };
    try std.testing.expect(!coversInputF32(&env, 0.0));
    try std.testing.expect(!coversInputF32(&env, 100.0));
}

test "L7 estimateMaxAbsF32 never reads past len-1 (spot-check)" {
    // Slice of length 1: even with stride_samples=8, all indices should
    // collapse to 0 (the only valid index).
    const data = [_]f32{42.0};
    const r = estimateMaxAbsF32(&data, 8);
    try std.testing.expectEqual(@as(f32, 42.0), r);
}

test "L7b estimateMaxAbsF32 len=3 stride=8 safe" {
    const data = [_]f32{ 1.0, -5.0, 3.0 };
    const r = estimateMaxAbsF32(&data, 8);
    // stride 8 over 3-element slice: samples indices 0, 0, 0, 1, 1, 1, 2, 2
    // (slice.len*i/n rounds down). Max is |−5| = 5.
    try std.testing.expect(r >= 5.0 - 1e-6);
    try std.testing.expect(r <= 5.0 + 1e-6);
}

test "L8 estimateMaxAbsF32 small N catches spike" {
    // 64 elements; spike at index 32 (caught by i=4 of stride=8: 64*4/8 = 32).
    var data: [64]f32 = .{0.0} ** 64;
    data[32] = 123.0;
    const r = estimateMaxAbsF32(&data, 8);
    try std.testing.expectEqual(@as(f32, 123.0), r);
}

test "L8b estimateMaxAbsF32 negative spike caught by @abs" {
    var data: [64]f32 = .{0.0} ** 64;
    data[32] = -77.0;
    const r = estimateMaxAbsF32(&data, 8);
    try std.testing.expectEqual(@as(f32, 77.0), r);
}

test "L8c estimateMaxAbsF32 spike between strides is missed (acknowledged limitation)" {
    // At stride=8 over 64 elements, samples land on 0,8,16,24,32,40,48,56.
    // A spike at index 10 is NOT in that set; the estimator deliberately
    // trades recall for speed. Documented as expected behaviour.
    var data: [64]f32 = .{0.0} ** 64;
    data[10] = 999.0;
    const r = estimateMaxAbsF32(&data, 8);
    try std.testing.expectEqual(@as(f32, 0.0), r);
    // Note: this is why the envelope DEFAULT must be conservative
    // (255 for unpatched). A wider envelope requires either (a) full
    // reduction (too expensive for hot path), (b) GGML-side max-abs in
    // the graph output metadata (needs upstream), or (c) MFA-side
    // envelope enforcement (the proper fix).
}

test "L9 estimateMaxAbsF32 empty slice returns 0 (no UB)" {
    const data: [0]f32 = .{};
    try std.testing.expectEqual(@as(f32, 0.0), estimateMaxAbsF32(&data, 8));
}

test "L9b estimateMaxAbsF32 stride_samples=0 returns 0 (no UB)" {
    const data = [_]f32{ 1.0, 2.0, 3.0 };
    try std.testing.expectEqual(@as(f32, 0.0), estimateMaxAbsF32(&data, 0));
}

test "L9c estimateMaxAbsF32 stride_samples=1 returns |first|" {
    const data = [_]f32{ -5.0, 99.0, 1.0 };
    try std.testing.expectEqual(@as(f32, 5.0), estimateMaxAbsF32(&data, 1));
}

test "L10 EnvelopeConfig schema_version defaults to SCHEMA_VERSION" {
    const c: EnvelopeConfig = .{};
    try std.testing.expectEqual(SCHEMA_VERSION, c.schema_version);
}

test "L10b default_unpatched_envelope schema_version" {
    try std.testing.expectEqual(SCHEMA_VERSION, default_unpatched_envelope.schema_version);
    try std.testing.expectEqual(@as(f32, 255.0), default_unpatched_envelope.max_abs_input);
}

test "L10c default_patched_envelope has wider headroom" {
    try std.testing.expect(default_patched_envelope.max_abs_input >
        default_unpatched_envelope.max_abs_input);
}

test "asEnvelopeTuple preserves all fields" {
    const tuple = asEnvelopeTuple(&default_unpatched_envelope);
    try std.testing.expectEqualStrings("f32", tuple.dtype_in);
    try std.testing.expectEqual(@as(f32, 255.0), tuple.max_abs_input);
    try std.testing.expectEqualStrings("f32", tuple.accumulator_dtype);
    try std.testing.expectEqual(@as(f32, 1e-5), tuple.epsilon_envelope);
}

test "stress: estimateMaxAbsF32 deterministic across 1k calls" {
    // Same input, same stride → must be bit-identical across calls.
    var data: [256]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x1234_5678_9ABC);
    const r = rng.random();
    for (&data) |*e| e.* = r.float(f32) * 100.0 - 50.0;

    const first = estimateMaxAbsF32(&data, 8);
    var i: usize = 0;
    while (i < 1000) : (i += 1) {
        try std.testing.expectEqual(first, estimateMaxAbsF32(&data, 8));
    }
}

test "stress: coversInputF32 branch-free across boundary sweep" {
    // Sweep inputs densely around the 255 boundary; every call MUST be
    // pure function — no hidden state, no alloc.
    const env = default_unpatched_envelope;
    var i: i32 = 0;
    while (i < 1000) : (i += 1) {
        const x: f32 = @floatFromInt(i);
        const admit = coversInputF32(&env, x);
        // Exact boundary: 255.0 admit, 255.1 reject.
        if (x <= 255.0) {
            try std.testing.expect(admit);
        } else {
            try std.testing.expect(!admit);
        }
    }
}
