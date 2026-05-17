// capability.zig — Wave 7.3: KernelCapability comptime query + graceful fallback.
//
// Purpose
// =======
// Sit BETWEEN `ir/dispatch/mfa_dispatcher.zig` (which already maps op×shape×dtype
// to a Provider) and the actual MFA / llama.cpp / CPU encoders. The dispatcher
// currently picks a provider based on shape buckets; this module answers the
// orthogonal question:
//
//     "Does the chosen provider's WIRED kernel surface support the
//      (op, numeric) combination AT ALL today?"
//
// If not, we route to `docs/capability_gaps.md` with a structured reason —
// NEVER the anti-pattern "downgrade to F2 (pending upstream)" called out in
// `~/.claude/plans/generic-churning-aho.md` Part V.
//
// Design constraints (Plan Part I.5: zero-cost discipline)
// ========================================================
//   - Capability matrix is a `comptime` slice per provider. NO runtime HashMap.
//   - `Provider(comptime Spec: ProviderSpec)` is monomorphized per spec.
//   - `supportsOp(op, numeric)` is `inline fn` and reduces to:
//       * pure straight-line code when (op, numeric) are comptime-known
//       * one tag compare + one membership scan over a fixed slice when at runtime
//   - No `*anyopaque`, no vtable, no allocator. Pure data + comptime generics.
//   - The provider type itself has `@sizeOf == 0` (it's a namespace, not a value);
//     all data lives in the comptime `Spec`.
//
// Live gaps this module documents (cross-ref `capability_gaps.md`)
// ================================================================
//   1. MFA cascade_attention_merge_states     (no per-half-LSE primitive upstream)
//   2. MFA cross-queue barrier (zero-copy 18% perf gap)
//   3. MFA validators only cover RMS_NORM / NORM (GEMM/Attention/Swish missing)
//   4. IREE backend.forward returns null logits (`src/backend/iree/backend.zig:261`)
//   5. Spill worker disabled (`src/scheduler/scheduler.zig:243`)
//
// Each gap has:
//   * a `CapabilityRow` with `.note` summarizing the blocker
//   * `Spec.upstream_ticket_url` pointing back to the doc
//   * a property test in `test_capability.zig` asserting the gap status
//
// Adding a new provider is `~10 LOC`: declare a comptime `[]const CapabilityRow`,
// wrap in `ProviderSpec`, instantiate via `Provider(spec)`. Old test paths
// don't change (extension-without-modification, Plan checklist row 18).

const std = @import("std");
const quant = @import("../runtime/quant_witness.zig");

// ============================================================================
// Op vocabulary
// ============================================================================

/// Op kind for capability queries. Open enum (`_`) so callers can extend
/// without forking this file (e.g. add `mla_attention_v2` from a downstream
/// module). Producers should prefer the named tags below to keep the
/// capability matrix scrutable.
pub const OpKind = enum(u16) {
    gemm,
    batch_gemm,
    attention,
    flash_attention,
    paged_attention,
    sliding_window_attention,
    cascade_attention,
    /// The exact gap that forced Wave 7.3 to exist: a per-half LSE merge
    /// primitive that lets `scheduler/cascade_attention.zig:42` actually have
    /// a kernel-side caller. No provider supports it today; the test asserts
    /// MFA returns `false` here.
    cascade_attention_merge_states,
    rmsnorm,
    layernorm,
    swiglu,
    geglu,
    silu,
    gelu,
    add,
    cast,
    rope,
    softmax,
    embedding,
    conv1d,
    conv2d,
    conv3d,
    /// Open suffix — downstream modules may extend without forking this enum.
    _,
};

/// Numeric class — coarser than the full `tensor.DType` because capability
/// matrices group quantization formats (q4 covers q4_0, q4_1, q4_K, ...).
/// The dispatcher already filtered to a Provider by precise dtype; here we
/// only need "is the kernel wired for this *family* of numerics".
pub const NumericClass = enum(u8) {
    f32,
    f16,
    bf16,
    f8_e4m3,
    f8_e5m2,
    q4,
    q6,
    q8,
    i8,
};

pub const QuantFamily = quant.QuantFamily;
pub const QuantSource = quant.QuantSource;
pub const QuantLayout = quant.QuantLayout;
pub const QuantScheme = quant.QuantScheme;
pub const QuantWitness = quant.QuantWitness;

// ============================================================================
// CapabilityRow — one (op, numerics) entry in a provider's matrix
// ============================================================================

pub const QuantSupport = struct {
    scheme: QuantScheme,
    layout: ?QuantLayout = null,
    group_size: ?u16 = null,
    has_scales: ?bool = null,
    has_offsets: ?bool = null,
    note: []const u8 = "",

    pub inline fn matches(self: QuantSupport, witness: QuantWitness) bool {
        if (witness.scheme != self.scheme) return false;
        if (self.layout) |layout| if (witness.layout != layout) return false;
        if (self.group_size) |group_size| if (witness.group_size != group_size) return false;
        if (self.has_scales) |has_scales| if (witness.has_scales != has_scales) return false;
        if (self.has_offsets) |has_offsets| if (witness.has_offsets != has_offsets) return false;
        return true;
    }
};

/// Optional shape constraint hint. Today this is documentation-only; a future
/// dispatcher pass may consume it. Keeping the field keeps the schema stable
/// when the constraint becomes load-bearing.
pub const ShapeConstraint = struct {
    /// Free-form shape rule, e.g. "M,N,K >= 64" or "head_dim <= 256".
    /// Must be a comptime string literal (or arena-owned) so capability rows
    /// stay free of allocator concerns.
    rule: []const u8,
};

pub const CapabilityRow = struct {
    op: OpKind,
    /// Numerics this row covers. Empty slice means the provider does NOT
    /// support this op (kept for documentation symmetry; usually you just
    /// omit the row instead).
    supported_numerics: []const NumericClass,
    /// Optional scheme-aware quant support. When empty, the provider only
    /// claims coarse-family support for this row and cannot truthfully
    /// answer concrete quant witness queries yet.
    supported_quant_schemes: []const QuantSupport = &.{},
    /// Optional shape gate; currently advisory.
    shape_constraints: ?ShapeConstraint = null,
    /// Human-readable note. For gaps: "blocked by upstream MFA, see ticket".
    /// For supported rows: empty or "live since 2026-04-18".
    note: []const u8 = "",
};

// ============================================================================
// ProviderSpec — comptime configuration for one kernel provider
// ============================================================================

pub const ProviderSpec = struct {
    /// Stable identifier; used in error messages and `/metrics` labels.
    name: []const u8,
    /// Schema version of this Spec. Bump when the field set changes so old
    /// JSON-serialized snapshots can be migrated.
    schema_version: u8 = 1,
    /// The capability matrix. Comptime-known so `inline for` over it
    /// produces straight-line code with no hashmap lookup or pointer chase.
    capabilities: []const CapabilityRow,
    /// URL to the upstream blocker ticket / doc when capabilities are
    /// constrained by external limits (e.g. MFA upstream missing primitive).
    /// Producers should point at `docs/capability_gaps.md#section` when the
    /// gap is internal, or the upstream issue tracker when it's external.
    upstream_ticket_url: ?[]const u8 = null,
};

// ============================================================================
// Provider(Spec) — the monomorphized provider namespace
// ============================================================================

/// Reason returned when a query fails. Carries the static gap doc URL so
/// callers can report it back to the user without inventing strings.
pub const NotSupported = struct {
    provider_name: []const u8,
    op: OpKind,
    numeric: NumericClass,
    quant_scheme: ?QuantScheme = null,
    required_layout: ?QuantLayout = null,
    required_group_size: ?u16 = null,
    /// Static-string explanation. May be empty when the row is simply absent.
    note: []const u8,
    /// Pointer to capability_gaps.md (or upstream ticket) for follow-up.
    upstream_ticket_url: ?[]const u8,
};

/// Build a provider namespace from a comptime Spec.
///
/// Usage:
///     const Mfa = Provider(MfaSpec);
///     if (Mfa.supportsOp(.gemm, .f16)) { ... }
///     const why = Mfa.reason(.cascade_attention_merge_states, .f16);
///
/// `supportsOp` is `inline`, and the body is `inline for` over a comptime
/// slice — when the call site passes a comptime-known op + numeric pair the
/// whole call collapses to a constant; otherwise it's a tight switch on
/// integer tag values. No allocator, no heap, no vtable.
pub fn Provider(comptime Spec: ProviderSpec) type {
    return struct {
        /// Spec exposed for tests / introspection.
        pub const spec: ProviderSpec = Spec;

        /// True iff the spec contains a row matching `op` whose
        /// `supported_numerics` list contains `numeric`.
        pub inline fn supportsOp(op: OpKind, numeric: NumericClass) bool {
            inline for (Spec.capabilities) |row| {
                if (row.op == op) {
                    inline for (row.supported_numerics) |n| {
                        if (n == numeric) return true;
                    }
                    return false;
                }
            }
            return false;
        }

        inline fn expectedFamily(numeric: NumericClass) QuantFamily {
            return switch (numeric) {
                .f32, .f16, .bf16, .f8_e4m3, .f8_e5m2 => .dense_fp,
                .q4 => .q4,
                .q6 => .q6,
                .q8 => .q8,
                .i8 => .i8,
            };
        }

        /// Scheme-aware admission. This keeps the old coarse `supportsOp`
        /// contract intact while letting callers ask the more truthful
        /// "does this provider admit this exact quantized artifact?" question.
        pub inline fn supportsOpWithWitness(op: OpKind, numeric: NumericClass, witness: QuantWitness) bool {
            if (!supportsOp(op, numeric)) return false;
            if (witness.family != expectedFamily(numeric)) return false;
            if (witness.family == .dense_fp) return true;

            inline for (Spec.capabilities) |row| {
                if (row.op == op) {
                    inline for (row.supported_quant_schemes) |supported| {
                        if (supported.matches(witness)) return true;
                    }
                    return false;
                }
            }
            return false;
        }

        /// Returns the row note or the scheme-specific note when the
        /// witness-aware path is admitted.
        pub inline fn supportNoteWithWitness(op: OpKind, numeric: NumericClass, witness: QuantWitness) ?[]const u8 {
            if (!supportsOpWithWitness(op, numeric, witness)) return null;
            if (witness.family == .dense_fp) return supportNote(op, numeric);

            inline for (Spec.capabilities) |row| {
                if (row.op == op) {
                    inline for (row.supported_quant_schemes) |supported| {
                        if (supported.matches(witness)) {
                            return if (supported.note.len != 0) supported.note else row.note;
                        }
                    }
                    return row.note;
                }
            }
            return null;
        }

        /// Returns the row's `.note` if the (op,numeric) is supported,
        /// otherwise null. Useful for rationale strings.
        pub inline fn supportNote(op: OpKind, numeric: NumericClass) ?[]const u8 {
            inline for (Spec.capabilities) |row| {
                if (row.op == op) {
                    inline for (row.supported_numerics) |n| {
                        if (n == numeric) return row.note;
                    }
                    return null;
                }
            }
            return null;
        }

        /// Returns a structured `NotSupported` describing why `op` cannot run
        /// on this provider with `numeric` today, OR null when the op IS
        /// supported. Always carries `Spec.upstream_ticket_url` so callers
        /// can route users to `capability_gaps.md`.
        pub inline fn reason(op: OpKind, numeric: NumericClass) ?NotSupported {
            if (supportsOp(op, numeric)) return null;
            // Try to find an op-row even if the numeric didn't match — this
            // gives a more specific note like "MFA cascade attention has no
            // per-half LSE primitive".
            inline for (Spec.capabilities) |row| {
                if (row.op == op) {
                    if (row.note.len != 0) {
                        return .{
                            .provider_name = Spec.name,
                            .op = op,
                            .numeric = numeric,
                            .note = row.note,
                            .upstream_ticket_url = Spec.upstream_ticket_url,
                        };
                    }
                    return .{
                        .provider_name = Spec.name,
                        .op = op,
                        .numeric = numeric,
                        .note = "no capability row declared",
                        .upstream_ticket_url = Spec.upstream_ticket_url,
                    };
                }
            }
            return .{
                .provider_name = Spec.name,
                .op = op,
                .numeric = numeric,
                .note = "no capability row declared",
                .upstream_ticket_url = Spec.upstream_ticket_url,
            };
        }

        pub inline fn reasonWithWitness(op: OpKind, numeric: NumericClass, witness: QuantWitness) ?NotSupported {
            if (supportsOpWithWitness(op, numeric, witness)) return null;
            if (!supportsOp(op, numeric)) {
                const coarse = reason(op, numeric) orelse unreachable;
                return .{
                    .provider_name = coarse.provider_name,
                    .op = coarse.op,
                    .numeric = coarse.numeric,
                    .quant_scheme = witness.scheme,
                    .note = coarse.note,
                    .upstream_ticket_url = coarse.upstream_ticket_url,
                };
            }

            if (witness.family != expectedFamily(numeric)) {
                return .{
                    .provider_name = Spec.name,
                    .op = op,
                    .numeric = numeric,
                    .quant_scheme = witness.scheme,
                    .note = "quant witness family does not match the coarse numeric class",
                    .upstream_ticket_url = Spec.upstream_ticket_url,
                };
            }

            inline for (Spec.capabilities) |row| {
                if (row.op == op) {
                    if (row.supported_quant_schemes.len == 0) {
                        return .{
                            .provider_name = Spec.name,
                            .op = op,
                            .numeric = numeric,
                            .quant_scheme = witness.scheme,
                            .note = "provider only declares coarse numeric support for this op; no concrete quant scheme is admitted yet",
                            .upstream_ticket_url = Spec.upstream_ticket_url,
                        };
                    }

                    inline for (row.supported_quant_schemes) |supported| {
                        if (supported.scheme == witness.scheme) {
                            return .{
                                .provider_name = Spec.name,
                                .op = op,
                                .numeric = numeric,
                                .quant_scheme = witness.scheme,
                                .required_layout = supported.layout,
                                .required_group_size = supported.group_size,
                                .note = if (supported.note.len != 0) supported.note else "quant scheme declared, but the witness layout metadata does not satisfy provider assumptions",
                                .upstream_ticket_url = Spec.upstream_ticket_url,
                            };
                        }
                    }

                    return .{
                        .provider_name = Spec.name,
                        .op = op,
                        .numeric = numeric,
                        .quant_scheme = witness.scheme,
                        .note = "provider does not admit this concrete quant scheme for the op",
                        .upstream_ticket_url = Spec.upstream_ticket_url,
                    };
                }
            }

            return .{
                .provider_name = Spec.name,
                .op = op,
                .numeric = numeric,
                .quant_scheme = witness.scheme,
                .note = "no capability row declared",
                .upstream_ticket_url = Spec.upstream_ticket_url,
            };
        }
    };
}

// ============================================================================
// Concrete provider specs — current truth as of 2026-04-19
//
// MfaSpec — extracted from `src/ir/dispatch/mfa_dispatcher.zig` rationale
// strings + `src/engine/mfa_ops.zig` encoders + the JSON kernel cards under
// `kernel_schema/kernels/`. Only ops with a live `encode*` path or a wired
// engine.zig dispatch entry are listed.
//
// Current MFA wired surface (per `mfa_dispatcher.zig:21-24`):
//   * GEMM  (matmul, batch_matmul)         — engine.zig L188-211
//   * Attention (attention, flash_attention) — engine.zig L261-305
// Encoders that exist in `mfa_ops.zig` but engine dispatch NOT wired yet:
//   * Normalization (layer_norm, rms_norm) — encoder ready (mfa_ops.zig:93)
//   * Gelu / Silu / Add / Cast / Conv3D    — encoders ready, dispatch pending
// We list the encoder-ready ops as supported (capability is "kernel exists",
// not "engine.zig path exists"); the engine-wiring gap is a SEPARATE row
// in `capability_gaps.md`.
// ============================================================================

const mfa_capabilities = [_]CapabilityRow{
    // Wired through engine.zig today.
    .{
        .op = .gemm,
        .supported_numerics = &.{ .f16, .bf16 },
        .shape_constraints = .{ .rule = "M,N,K >= 64 (below this dispatch overhead beats MFA's ~10% win)" },
        .note = "live: ccv/mfa GEMM 9.18 TFLOPS at 4096^2 (memory: reference_mfa_draw_things_kernels)",
    },
    .{
        .op = .batch_gemm,
        .supported_numerics = &.{ .f16, .bf16 },
        .shape_constraints = .{ .rule = "M,N,K >= 64" },
        .note = "live: same ccv/mfa GEMM kernel batched",
    },
    .{
        .op = .attention,
        .supported_numerics = &.{ .f16, .bf16 },
        .shape_constraints = .{ .rule = "seq_len >= 64, head_dim <= 256" },
        .note = "live: mfa_flash_attention via engine.zig",
    },
    .{
        .op = .flash_attention,
        .supported_numerics = &.{ .f16, .bf16 },
        .shape_constraints = .{ .rule = "seq_len >= 64, head_dim <= 256" },
        .note = "live: mfa_flash_attention.json min_efficient_M=64",
    },
    // Encoder-ready but engine.zig dispatch not yet wired (F3 follow-up).
    // We list these as supported because the capability is "kernel exists".
    // The dispatcher is responsible for not picking them until F3 closes.
    .{
        .op = .rmsnorm,
        .supported_numerics = &.{ .f16, .f32 },
        .shape_constraints = .{ .rule = "encoded via mfa_ops.encodeNormalization (kind=rms_norm)" },
        .note = "live encoder; engine dispatch pending (project_mfa_integration_scope)",
    },
    .{
        .op = .layernorm,
        .supported_numerics = &.{ .f16, .f32 },
        .shape_constraints = .{ .rule = "encoded via mfa_ops.encodeNormalization (kind=layer_norm)" },
        .note = "live encoder; engine dispatch pending (project_mfa_integration_scope)",
    },
    .{
        .op = .gelu,
        .supported_numerics = &.{ .f16, .f32 },
        .note = "live encoder mfa_ops.encodeGelu; engine dispatch pending (F3)",
    },
    .{
        .op = .silu,
        .supported_numerics = &.{ .f16, .f32 },
        .note = "live encoder mfa_ops.encodeSwish (Swish-1 = SiLU); engine dispatch pending (F3)",
    },
    .{
        .op = .add,
        .supported_numerics = &.{ .f16, .f32 },
        .note = "live encoder mfa_ops.encodeAdd (2..4 inputs); engine dispatch pending (F3)",
    },
    .{
        .op = .cast,
        .supported_numerics = &.{ .f16, .bf16, .f32, .i8 },
        .note = "live encoder mfa_ops.encodeCast for fp32<->fp16 / int8<->fp16",
    },
    .{
        .op = .conv3d,
        .supported_numerics = &.{ .f16, .f32 },
        .note = "live encoder mfa_ops.encodeConv3D (Wan/VAE)",
    },
    // GAP ROW — the row that forced Wave 7.3.
    // No supported_numerics: the merge primitive is NOT exposed by upstream
    // MFA; reference_impl in src/scheduler/cascade_attention.zig:42 is pure
    // Zig and has zero kernel call sites. Reported as `reason()` with the
    // ticket URL pointing at capability_gaps.md.
    .{
        .op = .cascade_attention_merge_states,
        .supported_numerics = &.{},
        .note = "BLOCKED: upstream MFA exposes no per-half-LSE primitive. " ++
            "Pure-Zig reference at src/scheduler/cascade_attention.zig:42-77 " ++
            "is correct but has zero kernel-side callers. See capability_gaps.md#1.",
    },
    // Cascade attention as-a-whole — also a gap, separate row so callers
    // querying just `.cascade_attention` get a useful note.
    .{
        .op = .cascade_attention,
        .supported_numerics = &.{},
        .note = "BLOCKED: needs cascade_attention_merge_states primitive first.",
    },
    // paged / sliding / streaming variants — MFA flash_attention does not
    // ship paged block-table indirection (mfa_dispatcher.zig:158-172).
    .{
        .op = .paged_attention,
        .supported_numerics = &.{},
        .note = "MFA flash_attention has no paged block-table indirection; " ++
            "use llama.cpp paths. capability_gaps.md#paged.",
    },
    .{
        .op = .sliding_window_attention,
        .supported_numerics = &.{},
        .note = "Not in MFA wired surface. Use llama.cpp.",
    },
    // Convolution: only Conv3D ships in MFA; conv1d/conv2d need im2col.
    .{
        .op = .conv1d,
        .supported_numerics = &.{},
        .note = "MFA ships Conv3D only; llama.cpp has im2col path.",
    },
    .{
        .op = .conv2d,
        .supported_numerics = &.{},
        .note = "MFA ships Conv3D only; llama.cpp has im2col path.",
    },
};

pub const MfaSpec: ProviderSpec = .{
    .name = "mfa",
    .schema_version = 1,
    .capabilities = &mfa_capabilities,
    .upstream_ticket_url = "docs/capability_gaps.md",
};

pub const MfaProvider = Provider(MfaSpec);

// ----------------------------------------------------------------------------
// LlamaCppProvider — the ggml/llama.cpp Metal+CPU surface. Conservative list
// (only what zigllm actually links today). f32 is the lowest common
// denominator on CPU; quantized formats live on the Metal backend.
// ----------------------------------------------------------------------------

const llama_cpp_quant_schemes = [_]QuantSupport{
    .{
        .scheme = .ggml_q4_0,
        .layout = .ggml_block,
        .group_size = 32,
        .has_scales = true,
        .has_offsets = false,
        .note = "ggml q4_0 block layout admitted by llama.cpp quant kernels.",
    },
    .{
        .scheme = .ggml_q4_k,
        .layout = .ggml_k_block,
        .group_size = 256,
        .has_scales = true,
        .has_offsets = true,
        .note = "ggml q4_k super-block layout admitted by llama.cpp quant kernels.",
    },
    .{
        .scheme = .ggml_q6_k,
        .layout = .ggml_k_block,
        .group_size = 256,
        .has_scales = true,
        .has_offsets = true,
    },
    .{
        .scheme = .ggml_q8_0,
        .layout = .ggml_block,
        .group_size = 32,
        .has_scales = true,
        .has_offsets = false,
    },
    .{
        .scheme = .ggml_q8_k,
        .layout = .ggml_k_block,
        .group_size = 256,
        .has_scales = true,
        .has_offsets = true,
    },
};

const llama_cpp_quant_and_i8_schemes = [_]QuantSupport{
    .{
        .scheme = .ggml_q4_0,
        .layout = .ggml_block,
        .group_size = 32,
        .has_scales = true,
        .has_offsets = false,
        .note = "ggml q4_0 block layout admitted by llama.cpp quant kernels.",
    },
    .{
        .scheme = .ggml_q4_k,
        .layout = .ggml_k_block,
        .group_size = 256,
        .has_scales = true,
        .has_offsets = true,
        .note = "ggml q4_k super-block layout admitted by llama.cpp quant kernels.",
    },
    .{
        .scheme = .ggml_q6_k,
        .layout = .ggml_k_block,
        .group_size = 256,
        .has_scales = true,
        .has_offsets = true,
    },
    .{
        .scheme = .ggml_q8_0,
        .layout = .ggml_block,
        .group_size = 32,
        .has_scales = true,
        .has_offsets = false,
    },
    .{
        .scheme = .ggml_q8_k,
        .layout = .ggml_k_block,
        .group_size = 256,
        .has_scales = true,
        .has_offsets = true,
    },
    .{
        .scheme = .rowwise_i8,
        .layout = .rowwise,
        .group_size = 1,
        .has_scales = false,
        .has_offsets = false,
        .note = "rowwise i8 admitted by llama.cpp fallback kernels.",
    },
};

const llama_cpp_capabilities = [_]CapabilityRow{
    .{
        .op = .gemm,
        .supported_numerics = &.{ .f32, .f16, .bf16, .q4, .q6, .q8, .i8 },
        .supported_quant_schemes = &llama_cpp_quant_and_i8_schemes,
        .note = "llama.cpp ggml-metal + cuBLAS-style fallback for quants.",
    },
    .{
        .op = .batch_gemm,
        .supported_numerics = &.{ .f32, .f16, .bf16, .q4, .q6, .q8 },
        .supported_quant_schemes = &llama_cpp_quant_schemes,
    },
    .{
        .op = .attention,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .flash_attention,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .paged_attention,
        .supported_numerics = &.{ .f32, .f16 },
        .note = "ggml paged attention via block table (used by zigllm scheduler).",
    },
    .{
        .op = .sliding_window_attention,
        .supported_numerics = &.{ .f32, .f16 },
    },
    .{
        .op = .rmsnorm,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .layernorm,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .swiglu,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .geglu,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .silu,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .gelu,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .add,
        .supported_numerics = &.{ .f32, .f16, .bf16, .q4, .q6, .q8 },
        .supported_quant_schemes = &llama_cpp_quant_schemes,
    },
    .{
        .op = .cast,
        .supported_numerics = &.{ .f32, .f16, .bf16, .i8 },
    },
    .{
        .op = .rope,
        .supported_numerics = &.{ .f32, .f16, .bf16 },
    },
    .{
        .op = .softmax,
        .supported_numerics = &.{ .f32, .f16 },
    },
    .{
        .op = .embedding,
        .supported_numerics = &.{ .f32, .f16, .bf16, .q4, .q6, .q8 },
        .supported_quant_schemes = &llama_cpp_quant_schemes,
    },
    .{
        .op = .conv1d,
        .supported_numerics = &.{ .f32, .f16 },
        .note = "ggml im2col + matmul.",
    },
    .{
        .op = .conv2d,
        .supported_numerics = &.{ .f32, .f16 },
    },
    // llama.cpp has no native cascade-attention merge either; explicit gap row.
    .{
        .op = .cascade_attention_merge_states,
        .supported_numerics = &.{},
        .note = "llama.cpp: no cascade-attention LSE merge kernel. " ++
            "Same gap as MFA. capability_gaps.md#1.",
    },
};

pub const LlamaCppSpec: ProviderSpec = .{
    .name = "llama_cpp",
    .schema_version = 1,
    .capabilities = &llama_cpp_capabilities,
    .upstream_ticket_url = "docs/capability_gaps.md",
};

pub const LlamaCppProvider = Provider(LlamaCppSpec);

// ----------------------------------------------------------------------------
// CpuProvider — Accelerate-framework / naive Zig fallback. Always wins for
// "trivially correct" requirements (deterministic, f32, small shapes). Must
// support every op listed so the queryFirst chain has a true bottom.
// ----------------------------------------------------------------------------

const cpu_capabilities = [_]CapabilityRow{
    .{ .op = .gemm, .supported_numerics = &.{.f32}, .note = "Accelerate cblas_sgemm." },
    .{ .op = .batch_gemm, .supported_numerics = &.{.f32} },
    .{ .op = .attention, .supported_numerics = &.{.f32}, .note = "naive O(n^2) reference." },
    .{ .op = .flash_attention, .supported_numerics = &.{.f32}, .note = "naive O(n^2) reference; not flash." },
    .{ .op = .rmsnorm, .supported_numerics = &.{.f32} },
    .{ .op = .layernorm, .supported_numerics = &.{.f32} },
    .{ .op = .silu, .supported_numerics = &.{.f32} },
    .{ .op = .gelu, .supported_numerics = &.{.f32} },
    .{ .op = .swiglu, .supported_numerics = &.{.f32} },
    .{ .op = .add, .supported_numerics = &.{ .f32, .f16 } },
    .{ .op = .cast, .supported_numerics = &.{ .f32, .f16, .bf16 } },
    .{ .op = .softmax, .supported_numerics = &.{.f32} },
    .{ .op = .rope, .supported_numerics = &.{.f32} },
    .{ .op = .embedding, .supported_numerics = &.{.f32} },
    // CPU has the cascade attention gap closed via the pure-Zig reference
    // mergeStates! That's the irony: the only "provider" that could call
    // the existing reference is the CPU path, but the scheduler doesn't
    // route there for performance reasons. Listed honestly.
    .{
        .op = .cascade_attention_merge_states,
        .supported_numerics = &.{.f32},
        .note = "Pure-Zig reference at src/scheduler/cascade_attention.zig:42-77 " ++
            "(f32 only). Fast enough for prefix lengths < ~1k tokens.",
    },
};

pub const CpuSpec: ProviderSpec = .{
    .name = "cpu_fallback",
    .schema_version = 1,
    .capabilities = &cpu_capabilities,
    .upstream_ticket_url = "docs/capability_gaps.md",
};

pub const CpuProvider = Provider(CpuSpec);

// ============================================================================
// queryFirst — comptime-ordered preference walk over a tuple of provider types.
//
// Usage:
//     const ProviderTuple = .{ MfaProvider, LlamaCppProvider, CpuProvider };
//     const choice = queryFirst(.gemm, .f16, ProviderTuple);
//     // choice == .{ .provider_name = "mfa", ... }
//
// `Providers` is a tuple of provider TYPES (not values). The preference order
// is structural: first match wins. The walk is `inline for` so the chain
// collapses to straight-line code at the call site; for N providers the hot
// path is N tag compares, no indirect calls.
// ============================================================================

pub const Choice = struct {
    provider_name: []const u8,
    op: OpKind,
    numeric: NumericClass,
    note: ?[]const u8,
};

pub const QuantChoice = struct {
    provider_name: []const u8,
    op: OpKind,
    numeric: NumericClass,
    witness: QuantWitness,
    note: ?[]const u8,
};

/// Returns the first provider in `Providers` that supports (op, numeric).
/// Returns null when none cover; callers should follow up with
/// `firstReason` to obtain a structured `NotSupported` for the user-facing
/// error path.
pub inline fn queryFirst(
    op: OpKind,
    numeric: NumericClass,
    comptime Providers: anytype,
) ?Choice {
    inline for (Providers) |P| {
        if (P.supportsOp(op, numeric)) {
            return .{
                .provider_name = P.spec.name,
                .op = op,
                .numeric = numeric,
                .note = P.supportNote(op, numeric),
            };
        }
    }
    return null;
}

/// Witness-aware variant of `queryFirst`. This is the truthful path for
/// quantized artifacts once the caller knows the concrete scheme/layout.
pub inline fn queryFirstWithWitness(
    op: OpKind,
    numeric: NumericClass,
    witness: QuantWitness,
    comptime Providers: anytype,
) ?QuantChoice {
    inline for (Providers) |P| {
        if (P.supportsOpWithWitness(op, numeric, witness)) {
            return .{
                .provider_name = P.spec.name,
                .op = op,
                .numeric = numeric,
                .witness = witness,
                .note = P.supportNoteWithWitness(op, numeric, witness),
            };
        }
    }
    return null;
}

/// Returns a structured `NotSupported` from the LAST provider in the
/// preference chain when `queryFirst` would return null. The last provider
/// is assumed to be the "best-effort fallback" whose `Spec.upstream_ticket_url`
/// is the most informative (typically `cpu_fallback` -> capability_gaps.md).
pub inline fn firstReason(
    op: OpKind,
    numeric: NumericClass,
    comptime Providers: anytype,
) NotSupported {
    // Walk in order; collect the last gap reason so the caller sees the
    // canonical fallback's perspective.
    var last_reason: NotSupported = .{
        .provider_name = "<no-providers>",
        .op = op,
        .numeric = numeric,
        .note = "empty provider tuple",
        .upstream_ticket_url = "docs/capability_gaps.md",
    };
    inline for (Providers) |P| {
        if (P.reason(op, numeric)) |r| last_reason = r;
    }
    return last_reason;
}

pub inline fn firstReasonWithWitness(
    op: OpKind,
    numeric: NumericClass,
    witness: QuantWitness,
    comptime Providers: anytype,
) NotSupported {
    var last_reason: NotSupported = .{
        .provider_name = "<no-providers>",
        .op = op,
        .numeric = numeric,
        .quant_scheme = witness.scheme,
        .note = "empty provider tuple",
        .upstream_ticket_url = "docs/capability_gaps.md",
    };
    inline for (Providers) |P| {
        if (P.reasonWithWitness(op, numeric, witness)) |r| last_reason = r;
    }
    return last_reason;
}

// ============================================================================
// Tests live in src/test_capability.zig (separate file per the parallel-agent
// disjoint-files rule). Compile-only smoke here keeps `zig test capability.zig`
// honest in case someone runs it standalone.
// ============================================================================

test "capability: MfaProvider compiles and supports gemm f16" {
    try std.testing.expect(MfaProvider.supportsOp(.gemm, .f16));
}

test "capability: cascade_attention_merge_states is the live gap" {
    // This is the load-bearing assertion of Wave 7.3: the reason this
    // module exists is that NO Metal/GPU provider covers the merge today.
    try std.testing.expect(!MfaProvider.supportsOp(.cascade_attention_merge_states, .f16));
    try std.testing.expect(!LlamaCppProvider.supportsOp(.cascade_attention_merge_states, .f16));
    // Only the CPU fallback (calling the pure-Zig reference) covers it,
    // and only for f32 — see CpuSpec note.
    try std.testing.expect(CpuProvider.supportsOp(.cascade_attention_merge_states, .f32));
}
