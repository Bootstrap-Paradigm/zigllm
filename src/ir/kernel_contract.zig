// kernel_contract.zig — KernelContract 7-tuple data layer.
//
// Canonical design: 140_kernel_contract_compiler_synthesis.md:170-196.
//
//     KernelContract = (
//       semantics,        -- what the kernel computes
//       preconditions,    -- shape/dtype/placement to be usable
//       postconditions,   -- output shape/layout/aliasing/saved
//       differential,     -- backward / transpose / save-vs-recompute
//       partition,        -- PartitionLaw (distributed legality)
//       numerics,         -- NumericalContract (ε / determinism / accum +
//                             per-dtype NumericalEnvelope list)
//       resources,        -- scratch / peak / stream / cost hints
//     )
//
// This file is the DATA LAYER. It declares the structs + their JSON parse
// shape + an in-memory canonical representation. The `select()` that uses
// them (Phase A of Layer 2 evolution) consumes these structs via a
// GraphContext and returns Evidence packets.
//
// Design decisions:
//
// 1. All sub-structs use `?T` / optional slices at the leaf level so a
//    partial JSON still parses. Validator (contract_validator.zig) is the
//    place that turns "missing required field" into a warning/error, not
//    the parser. This keeps the 7-tuple as a pure data spec, decoupled from
//    strictness policy.
//
// 2. String fields are allocator-owned — caller passes its allocator at
//    load time; KernelContract.deinit frees.
//
// 3. No business logic here. No parsing of einsum strings or cost formulas.
//    Those are future contractual additions. For now the strings are
//    validated-for-presence, not validated-for-meaning.

const std = @import("std");

// ============================================================================
// 7-tuple components
// ============================================================================

/// SemanticFormula: what the kernel computes (the "math" of the kernel).
///
/// `signature` is the 5-case char string used by Layer 2's HashMap matcher
/// (e.g. "C", "RP", "CRC", "RPCPCP"). `einsum` is human-readable notation.
/// `fuses` is the equivalent op-sequence for FUSED kernels (vocabulary:
/// Op enum names + composite names like "gemm(QK)").
pub const SemanticFormula = struct {
    type: MathType,
    signature: []const u8,
    einsum: []const u8, // required non-empty per validator
    fuses: []const []const u8 = &.{},
    /// If present, overrides the static Op.effect() for kernels that are
    /// contextually pure (e.g. matmul is usually pure but in a paged KV
    /// context becomes reads_external_state). Currently advisory only;
    /// selector may consume in a later sprint.
    effect_override: ?EffectClass = null,

    pub const MathType = enum { contraction, reduction, pointwise, permutation, datadep, fused, unknown };

    pub const EffectClass = enum {
        pure,
        reads_external_state,
        writes_external_state,
        async_launch,
        host_callback,
        collective_barrier,
        may_rollback,
        nondeterministic,
    };
};

/// Preconditions: what must hold at the inputs for this kernel to apply.
pub const Preconditions = struct {
    dtype_in: []const []const u8 = &.{},
    dtype_out: []const []const u8 = &.{},
    /// Free-form shape constraints expressed as strings (e.g. "j % 16 == 0").
    /// Not parsed yet; validator only checks format.
    shape_constraints: []const []const u8 = &.{},
    /// Minimum / maximum element counts along named axes. Null = unconstrained.
    min_tokens: ?u32 = null,
    max_tokens: ?u32 = null,
};

/// Postconditions: what the output looks like + what's saved for backward.
pub const Postconditions = struct {
    /// Names of tensors saved for backward (will be referenced in
    /// DifferentialLaw.saves when this kernel is selected as forward).
    saves_for_backward: []const []const u8 = &.{},
    /// Whether the output aliases any input (for memory_plan reuse).
    output_aliases_input: bool = false,
};

/// DifferentialLaw: Ouroboros — backward kernel(s) that invert this one.
///
/// Per 140:184: backward / transpose / linearization / save-vs-recompute.
/// Layer 2's matcher re-runs on the backward DAG using these refs.
pub const DifferentialLaw = struct {
    /// Map from input-gradient name to the kernel ref used to compute it.
    /// e.g. {"dX": "fused_rms_residual_backward", "dW": "reduction"}.
    /// Empty means backward not declared (validator WARNS, not errors).
    gradients: []const GradientRef = &.{},

    pub const GradientRef = struct {
        /// Which input-gradient this describes, e.g. "dX".
        name: []const u8,
        /// Kernel to dispatch to compute it.
        kernel_ref: []const u8,
        /// Values saved from forward that this backward kernel needs.
        saves: []const []const u8 = &.{},
    };
};

/// PartitionLaw (per 140:549-557): the distributed legality of this kernel.
pub const PartitionLaw = struct {
    input_partitions: []const []const u8 = &.{},
    output_partitions: []const []const u8 = &.{},
    required_collectives: []const []const u8 = &.{},
    /// Named mesh axes on which this kernel is legal (e.g. "tp", "cp", "ep").
    legal_mesh_axes: []const []const u8 = &.{},
    supports_partial: bool = false,
};

/// NumericalEnvelope: per-(input-dtype) safe numerical range declaration.
///
/// Declares the maximum |x| a kernel's shader math can tolerate before
/// overflow/underflow in the chosen accumulator. Used by the dispatcher
/// at cover-time to REJECT kernels whose envelope doesn't cover the graph
/// op's observed / statically-bounded inputs.
///
/// Origin: MFA's RMSNorm shader had an f16 overflow when `cache_padding *
/// cache_padding` overflowed f16 max (~65504) for |x|>256. We caught it
/// via a cb_eval validator; the durable fix is to declare each kernel's
/// safe envelope so the selector refuses to dispatch to it when the op's
/// numerical range exceeds the declared `max_abs_input`.
///
/// See `reference_mfa_rmsnorm_f16_overflow.md` +
/// `project_zerocopy_mfa_substitute_design.md` for the wiring story.
pub const NumericalEnvelope = struct {
    /// Input dtype this envelope applies to (e.g. "f16", "bf16", "f32").
    /// The selector matches on this to pick the right row per input dtype.
    dtype_in: []const u8,
    /// Maximum |x| the shader promises to process without overflow in the
    /// declared `accumulator_dtype`. Must be a finite, positive number.
    ///
    /// Example: an MFA rms_norm with the f16 padding-square fix advertises
    /// `max_abs_input = 10000` in f16 (empirically safe headroom vs f16 max
    /// of 65504); in f32 it advertises `1e19`.
    max_abs_input: f32,
    /// Dtype used to accumulate reductions (often "f32" even for f16 inputs).
    accumulator_dtype: []const u8,
    /// Typical ε / tolerance this kernel honors in equality checks. Used
    /// by Evidence machinery to bound downstream algebraic rewrites. For
    /// reductions in f16→f32 accumulation, a realistic envelope is ~1e-3;
    /// f32→f32 clears 1e-6.
    epsilon_envelope: f32,
};

/// NumericalContract (per 140:353-359): numeric properties that constrain
/// when algebraic rewrites are legal in fp16/bf16/int8.
///
/// Aggregates both envelope-wide properties (associative_safe, determinism,
/// accumulator) and a per-dtype list of `NumericalEnvelope` rows that let
/// the selector reject kernels whose safe range doesn't cover op inputs.
///
/// Previously this struct was called `NumericalEnvelope`; the name has
/// been promoted to `NumericalContract` to make room for the per-dtype
/// `NumericalEnvelope` leaf. See kernel_registry.zig for JSON wiring.
pub const NumericalContract = struct {
    associative_safe: bool = false,
    deterministic: bool = true,
    max_ulp_error: ?f32 = null,
    /// Dtype used to accumulate (often f32 for mixed-precision).
    accumulation_dtype: ?[]const u8 = null,
    requires_stable_reduction_order: bool = false,
    /// Per-(input-dtype) safe envelope rows. When empty, the kernel has
    /// NOT declared its numerical range — the validator emits
    /// `W_ENVELOPE_MISSING` for reduction kernels (warning, not error).
    numerical_envelopes: []const NumericalEnvelope = &.{},

    /// Look up the envelope row matching `dtype_in`. Returns null when
    /// no envelope is declared for that dtype; the selector treats null as
    /// "can't prove this kernel covers the op's inputs → refuse to dispatch".
    pub fn envelopeFor(self: NumericalContract, dtype_in: []const u8) ?NumericalEnvelope {
        for (self.numerical_envelopes) |env| {
            if (std.mem.eql(u8, env.dtype_in, dtype_in)) return env;
        }
        return null;
    }
};

/// ResourceContract (per 140:193): scratch, peak bytes, stream affinity,
/// async semantics, cost hooks.
pub const ResourceContract = struct {
    /// Scratch bytes as a string formula (e.g. "2*B*H*S*D*dtype_bytes").
    /// Not parsed yet; cost.zig / CostStore will consume later.
    scratch_bytes_formula: ?[]const u8 = null,
    /// Peak activation memory formula (same string DSL).
    peak_bytes_formula: ?[]const u8 = null,
    /// Flops formula (e.g. "2*M*N*K"). Same caveat.
    flops_formula: ?[]const u8 = null,
    /// Memory-bandwidth formula.
    memory_formula: ?[]const u8 = null,
    /// Stream affinity (e.g. "compute", "comm", "any"). Advisory.
    stream_affinity: ?[]const u8 = null,
    async_launch: bool = false,
    /// Free-form note (e.g. "ZINC bench: 56μs for 512×2304"). Human-only.
    note: ?[]const u8 = null,
};

// ============================================================================
// The 7-tuple itself
// ============================================================================

pub const KernelContract = struct {
    /// Declared schema version. Validator rejects unknown versions.
    schema_version: []const u8 = "1.0",
    /// Kernel name — the identity in the registry.
    name: []const u8,

    // The 7 primitives (per 140:172-195)
    semantics: SemanticFormula,
    preconditions: Preconditions = .{},
    postconditions: Postconditions = .{},
    differential: DifferentialLaw = .{},
    partition: PartitionLaw = .{},
    numerics: NumericalContract = .{},
    resources: ResourceContract = .{},
};

// ============================================================================
// Content hash — 64-bit fingerprint of canonical serialization.
// Two kernels with bit-identical contracts hash identical (smell #10).
// ============================================================================

pub fn contentHash(c: *const KernelContract) u64 {
    // Stable hash over the declared fields. Ordering is intentional —
    // changing it breaks Evidence round-trip signatures.
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(c.schema_version);
    hasher.update(c.name);
    hasher.update(@tagName(c.semantics.type));
    hasher.update(c.semantics.signature);
    hasher.update(c.semantics.einsum);
    for (c.semantics.fuses) |f| hasher.update(f);
    for (c.preconditions.dtype_in) |d| hasher.update(d);
    for (c.preconditions.dtype_out) |d| hasher.update(d);
    for (c.preconditions.shape_constraints) |s| hasher.update(s);
    if (c.preconditions.min_tokens) |v| hasher.update(std.mem.asBytes(&v));
    if (c.preconditions.max_tokens) |v| hasher.update(std.mem.asBytes(&v));
    for (c.postconditions.saves_for_backward) |s| hasher.update(s);
    hasher.update(std.mem.asBytes(&c.postconditions.output_aliases_input));
    for (c.differential.gradients) |g| {
        hasher.update(g.name);
        hasher.update(g.kernel_ref);
        for (g.saves) |s| hasher.update(s);
    }
    for (c.partition.input_partitions) |p| hasher.update(p);
    for (c.partition.output_partitions) |p| hasher.update(p);
    for (c.partition.required_collectives) |col| hasher.update(col);
    for (c.partition.legal_mesh_axes) |a| hasher.update(a);
    hasher.update(std.mem.asBytes(&c.partition.supports_partial));
    hasher.update(std.mem.asBytes(&c.numerics.associative_safe));
    hasher.update(std.mem.asBytes(&c.numerics.deterministic));
    if (c.numerics.max_ulp_error) |v| hasher.update(std.mem.asBytes(&v));
    if (c.numerics.accumulation_dtype) |v| hasher.update(v);
    hasher.update(std.mem.asBytes(&c.numerics.requires_stable_reduction_order));
    for (c.numerics.numerical_envelopes) |env| {
        hasher.update(env.dtype_in);
        hasher.update(std.mem.asBytes(&env.max_abs_input));
        hasher.update(env.accumulator_dtype);
        hasher.update(std.mem.asBytes(&env.epsilon_envelope));
    }
    if (c.resources.scratch_bytes_formula) |v| hasher.update(v);
    if (c.resources.peak_bytes_formula) |v| hasher.update(v);
    if (c.resources.flops_formula) |v| hasher.update(v);
    if (c.resources.memory_formula) |v| hasher.update(v);
    if (c.resources.stream_affinity) |v| hasher.update(v);
    hasher.update(std.mem.asBytes(&c.resources.async_launch));
    if (c.resources.note) |v| hasher.update(v);
    return hasher.final();
}

// ============================================================================
// Tests
// ============================================================================

test "KernelContract defaults to empty but valid" {
    const c = KernelContract{
        .name = "unit_test",
        .semantics = .{
            .type = .pointwise,
            .signature = "P",
            .einsum = "Y = X",
        },
    };
    try std.testing.expectEqualStrings("1.0", c.schema_version);
    try std.testing.expectEqualStrings("unit_test", c.name);
    try std.testing.expectEqual(@as(usize, 0), c.preconditions.dtype_in.len);
    try std.testing.expectEqual(false, c.numerics.associative_safe);
    try std.testing.expectEqual(true, c.numerics.deterministic);
}

test "contentHash: identical contracts hash identical" {
    const a = KernelContract{
        .name = "same",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y=X@W" },
    };
    const b = KernelContract{
        .name = "same",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y=X@W" },
    };
    try std.testing.expectEqual(contentHash(&a), contentHash(&b));
}

test "contentHash: differing name produces different hash" {
    const a = KernelContract{
        .name = "a",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y=X@W" },
    };
    const b = KernelContract{
        .name = "b",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y=X@W" },
    };
    try std.testing.expect(contentHash(&a) != contentHash(&b));
}

test "contentHash: differing signature produces different hash" {
    const a = KernelContract{
        .name = "x",
        .semantics = .{ .type = .fused, .signature = "RP", .einsum = "..." },
    };
    const b = KernelContract{
        .name = "x",
        .semantics = .{ .type = .fused, .signature = "CRC", .einsum = "..." },
    };
    try std.testing.expect(contentHash(&a) != contentHash(&b));
}

test "contentHash: differing differential produces different hash" {
    const grads_a = [_]DifferentialLaw.GradientRef{
        .{ .name = "dX", .kernel_ref = "k_a" },
    };
    const grads_b = [_]DifferentialLaw.GradientRef{
        .{ .name = "dX", .kernel_ref = "k_b" },
    };
    const a = KernelContract{
        .name = "k",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "..." },
        .differential = .{ .gradients = &grads_a },
    };
    const b = KernelContract{
        .name = "k",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "..." },
        .differential = .{ .gradients = &grads_b },
    };
    try std.testing.expect(contentHash(&a) != contentHash(&b));
}

test "NumericalEnvelope: declared rows are reachable via envelopeFor" {
    // Mirror the MFA rms_norm post-fix declaration: f16 tolerates up to
    // |x|=10000 with f32 accum; f32 clears up to 1e19.
    const envelopes = [_]NumericalEnvelope{
        .{
            .dtype_in = "f16",
            .max_abs_input = 10000.0,
            .accumulator_dtype = "f32",
            .epsilon_envelope = 1e-3,
        },
        .{
            .dtype_in = "f32",
            .max_abs_input = 1e19,
            .accumulator_dtype = "f32",
            .epsilon_envelope = 1e-6,
        },
    };
    const c = KernelContract{
        .name = "rms_norm",
        .semantics = .{ .type = .reduction, .signature = "R", .einsum = "Y=X/rms" },
        .numerics = .{
            .associative_safe = true,
            .deterministic = true,
            .numerical_envelopes = &envelopes,
        },
    };
    // The envelope list survives construction.
    try std.testing.expectEqual(@as(usize, 2), c.numerics.numerical_envelopes.len);
    // Lookup by dtype picks the right row.
    const f16_row = c.numerics.envelopeFor("f16") orelse return error.ExpectedF16Envelope;
    try std.testing.expectEqual(@as(f32, 10000.0), f16_row.max_abs_input);
    try std.testing.expectEqualStrings("f32", f16_row.accumulator_dtype);
    const f32_row = c.numerics.envelopeFor("f32") orelse return error.ExpectedF32Envelope;
    try std.testing.expectEqual(@as(f32, 1e19), f32_row.max_abs_input);
    // Unknown dtype returns null → dispatcher reads "no cover declared" and
    // refuses to schedule (conservative, per design).
    try std.testing.expectEqual(@as(?NumericalEnvelope, null), c.numerics.envelopeFor("int8"));
}

test "contentHash: differing numerical_envelopes produces different hash" {
    const env_a = [_]NumericalEnvelope{
        .{
            .dtype_in = "f16",
            .max_abs_input = 10000.0,
            .accumulator_dtype = "f32",
            .epsilon_envelope = 1e-3,
        },
    };
    const env_b = [_]NumericalEnvelope{
        .{
            .dtype_in = "f16",
            // different headroom → must change the hash
            .max_abs_input = 256.0,
            .accumulator_dtype = "f32",
            .epsilon_envelope = 1e-3,
        },
    };
    const a = KernelContract{
        .name = "k",
        .semantics = .{ .type = .reduction, .signature = "R", .einsum = "..." },
        .numerics = .{ .numerical_envelopes = &env_a },
    };
    const b = KernelContract{
        .name = "k",
        .semantics = .{ .type = .reduction, .signature = "R", .einsum = "..." },
        .numerics = .{ .numerical_envelopes = &env_b },
    };
    try std.testing.expect(contentHash(&a) != contentHash(&b));
}
