// backend_algebra_unified.zig — U11: unified MFA + ggml algebra backend.
//
// Purpose (user directive, 2026-04-19):
//
//     "algebra 可以用到一些 ggml 的东西也完全没有问题的. 只是要有一个收束，
//      大家都是统一的接口就非常爽了"
//
// The algebra backend may freely consume ggml kernels. The ask is a single
// *unified* interface where MFA and ggml are both first-class providers
// selected per op by the existing capability algebra.
//
// Design (documented in detail at docs/u11_algebra_unified_research_2026_04_19.md)
// ================================================================================
//
//   UnifiedAlgebraBackend.dispatchOp(comptime op, numeric, inputs, output)
//     │
//     ├── preference = preference_per_op[op]                   // comptime table
//     ├── inline for (preference) |provider|:
//     │       if (capability.P.supportsOp(op, numeric))        // comptime collapse
//     │           return vtable.execute_on(provider, ...)
//     │
//     └── return error.NoProviderSupportsOp                    // exhausted chain
//
// Preference per op (compiled from evidence ledger — see research doc):
//
//   GEMM, batch_gemm, attention, flash_attention, conv3d       → MFA first
//   rmsnorm, layernorm, silu, gelu, swiglu, add, cast, rope,   → llama.cpp first
//   softmax, embedding, paged_attention, sliding_window,
//   conv1d, conv2d
//
//   Every ladder ends with `.cpu` so `queryFirst` always has a terminal node
//   whose `upstream_ticket_url` points at capability_gaps.md (invariant T8).
//
// Zero-cost discipline (plan Part I.5, research doc §"Zero-cost")
// ================================================================
//   * preference_per_op is a `[N][]const Provider` const table — static rodata.
//   * dispatchOp is `inline fn`; op-tag is comptime → provider slice is a
//     constant at the call site.
//   * Provider walk is `inline for` — zero runtime loop for known tuples.
//   * `supportsOp` collapses to a constant when (op, numeric) are comptime.
//   * @sizeOf(UnifiedAlgebraBackend) == 2 × @sizeOf(?*anyopaque) (two ctx
//     pointers); the preference table lives in .rodata.
//
// Non-goals (Foundation-before-Integration)
// ==========================================
//   * Does NOT modify src/backend_algebra.zig (parallel file; parity guard).
//   * Does NOT execute MFA kernels itself. The execute vtable returns
//     `error.ExecuteNotWired` today. Serve integration wires real encode
//     calls in a follow-up unit.
//   * Does NOT wire into serve.zig.
//
// Canon refs
// ==========
//   * src/kernels/capability.zig — ProviderSpec + inline supportsOp.
//   * src/kernels/mfa_dispatcher_v2.zig — DispatchV2 (composed, not forked).
//   * src/ir/kernel_contract.zig — NumericalEnvelope {dtype_in, max_abs_input,
//     accumulator_dtype, epsilon_envelope}.
//   * docs/u11_algebra_unified_research_2026_04_19.md — full rationale.

const std = @import("std");
// Relative imports (same pattern as src/test_capability.zig). Using NAMED
// modules here would create a Zig-0.15 "file exists in two modules"
// conflict: mfa_dispatcher_v2.zig imports `capability.zig` relatively, so
// if we also declared `kernel_capability` as a named module the file
// would be reachable via two module roots.
const capability = @import("kernels/capability.zig");
const contract_mod = @import("ir/kernel_contract.zig");

// Re-exports for caller convenience (tests + future integration).
pub const OpKind = capability.OpKind;
pub const NumericClass = capability.NumericClass;
pub const NumericalEnvelope = contract_mod.NumericalEnvelope;

// ============================================================================
// Provider enum — the three concrete execution targets.
//
// Matches the `capability.Provider(spec)` namespaces. We use a value enum here
// (not the comptime types) so `preference_per_op` can be a data table that
// runtime code iterates. The capability check itself dispatches on this enum
// via `providerSupports` below.
// ============================================================================

pub const Provider = enum(u8) {
    mfa,
    llama_cpp,
    cpu,

    pub fn name(self: Provider) []const u8 {
        return switch (self) {
            .mfa => capability.MfaSpec.name,
            .llama_cpp => capability.LlamaCppSpec.name,
            .cpu => capability.CpuSpec.name,
        };
    }

    /// Route the capability query through the matching comptime Provider.
    /// `op` and `numeric` are runtime-passable here — the underlying
    /// `supportsOp` still uses comptime `inline for` internally.
    pub fn supports(self: Provider, op: OpKind, numeric: NumericClass) bool {
        return switch (self) {
            .mfa => capability.MfaProvider.supportsOp(op, numeric),
            .llama_cpp => capability.LlamaCppProvider.supportsOp(op, numeric),
            .cpu => capability.CpuProvider.supportsOp(op, numeric),
        };
    }

    pub fn supportNote(self: Provider, op: OpKind, numeric: NumericClass) ?[]const u8 {
        return switch (self) {
            .mfa => capability.MfaProvider.supportNote(op, numeric),
            .llama_cpp => capability.LlamaCppProvider.supportNote(op, numeric),
            .cpu => capability.CpuProvider.supportNote(op, numeric),
        };
    }

    pub fn reason(self: Provider, op: OpKind, numeric: NumericClass) ?capability.NotSupported {
        return switch (self) {
            .mfa => capability.MfaProvider.reason(op, numeric),
            .llama_cpp => capability.LlamaCppProvider.reason(op, numeric),
            .cpu => capability.CpuProvider.reason(op, numeric),
        };
    }
};

// ============================================================================
// Per-op preference table.
//
// Ladder rationale — see research doc §"Per-op preference ladder":
//
//   GEMM (compute-bound)                  → MFA   +10% vs ggml
//   Attention (compute-bound)             → MFA   Wave 6 proven
//   RMSNorm / LayerNorm (launch-bound)    → ggml  MFA cross-queue barrier -82%
//   Small ops (add / silu / gelu / cast)  → ggml  launch-bound
//   RoPE / softmax / embedding            → ggml  MFA doesn't ship
//   paged / sliding-window attention      → ggml  MFA has no paged indirection
//   conv3d (Wan/VAE)                      → MFA   ggml has no native
//   conv1d / conv2d                       → ggml  MFA is 3D-only
//   cascade_attention_merge_states        → (empty — all providers gap; see
//                                            capability_gaps.md #1)
//
// Invariant: every non-empty ladder ends with `.cpu` so `queryFirst` always
// has a terminal fallback whose `upstream_ticket_url` points at capability-
// _gaps.md. Enforced by property test T8 `cpu_is_always_last`.
// ============================================================================

const MFA_PREF: []const Provider = &.{ .mfa, .llama_cpp, .cpu };
const GGML_PREF: []const Provider = &.{ .llama_cpp, .mfa, .cpu };
const GGML_ONLY_PREF: []const Provider = &.{ .llama_cpp, .cpu };
const MFA_ONLY_PREF: []const Provider = &.{ .mfa, .cpu };
const EMPTY_PREF: []const Provider = &.{};

/// Lookup a preference ladder for `op` at comptime. The function is
/// `inline` + `switch` so callers that pass a comptime op resolve the
/// result to a constant slice at the call site.
pub inline fn preferenceFor(comptime op: OpKind) []const Provider {
    return switch (op) {
        // Compute-bound — MFA leads.
        .gemm, .batch_gemm => MFA_PREF,
        .attention, .flash_attention => MFA_PREF,
        .conv3d => MFA_ONLY_PREF, // ggml has no native 3D

        // Launch-bound — ggml leads; MFA back-up when its encoder exists.
        .rmsnorm, .layernorm => GGML_PREF,
        .silu, .gelu => GGML_PREF,
        .add, .cast => GGML_PREF,
        .swiglu, .geglu => GGML_ONLY_PREF,

        // ggml-only (MFA surface does not cover).
        .rope, .softmax, .embedding => GGML_ONLY_PREF,
        .paged_attention, .sliding_window_attention => GGML_ONLY_PREF,
        .conv1d, .conv2d => GGML_ONLY_PREF,

        // Open gap — no provider supports per capability_gaps.md #1.
        .cascade_attention, .cascade_attention_merge_states => EMPTY_PREF,

        // Open enum sentinel — callers adding a new op are forced to extend
        // this switch at compile time. Deliberate compile error.
        _ => @compileError("UnifiedAlgebraBackend.preferenceFor: new OpKind variant must be added to the preference table"),
    };
}

// ============================================================================
// Route / admission surface — Wave 1 truthful objects.
//
// `routeOp()` remains the minimal "which provider wins?" helper.
// `routeAdmission()` is the Wave 1 surface: explicit route candidate, fallback
// candidate, embedding intent, quant witness placeholders, and a separate
// execute-readiness field that stays fixed at "not wired" in this unit.
// ============================================================================

pub const RouteIntent = enum {
    generic,
    dense_embedding,
    quantized_embedding,
};

pub const ExecuteSurface = enum {
    route_only_execute_not_wired,
};

pub const QuantWitnessSource = enum {
    not_applicable,
    unknown,
    imported,
    quantized_here,
    borrowed_external,
};

pub const QuantWitnessRequirement = enum {
    none,
    concrete_scheme,
    layout_tag,
    scheme_aware_provider_admission,
};

pub const QuantAdmissionInput = struct {
    concrete_scheme: ?[]const u8 = null,
    layout_tag: ?[]const u8 = null,
    source: QuantWitnessSource = .unknown,
};

pub const QuantAdmission = struct {
    numeric_family: ?NumericClass = null,
    concrete_scheme: ?[]const u8 = null,
    layout_tag: ?[]const u8 = null,
    source: QuantWitnessSource = .not_applicable,
    required_witness: QuantWitnessRequirement = .none,
};

pub const RouteQuery = struct {
    numeric: NumericClass,
    intent: ?RouteIntent = null,
    quant: QuantAdmissionInput = .{},
};

pub const FallbackCandidate = struct {
    provider: Provider,
    preference_index: u8,
    support_note: []const u8 = "",
};

pub const RouteCandidate = struct {
    provider: Provider,
    preference_index: u8,
    support_note: []const u8 = "",
    fallback: ?FallbackCandidate = null,
};

pub const AdmissionReason = enum {
    generic_provider_match,
    dense_embedding_provider_match,
    quantized_embedding_needs_concrete_scheme,
    quantized_embedding_needs_layout_tag,
    quantized_embedding_provider_admission_pending,
    embedding_intent_numeric_mismatch,
    no_provider_supports_numeric,
};

pub const AdmittedRoute = struct {
    op: OpKind,
    numeric: NumericClass,
    intent: RouteIntent,
    candidate: RouteCandidate,
    admission_reason: AdmissionReason,
    execute_surface: ExecuteSurface = .route_only_execute_not_wired,
    note: []const u8,
    quant: QuantAdmission = .{},
};

pub const DeferredRoute = struct {
    op: OpKind,
    numeric: NumericClass,
    intent: RouteIntent,
    candidate: RouteCandidate,
    admission_reason: AdmissionReason,
    execute_surface: ExecuteSurface = .route_only_execute_not_wired,
    note: []const u8,
    next_action: []const u8,
    quant: QuantAdmission,
};

pub const BlockedRoute = struct {
    op: OpKind,
    numeric: NumericClass,
    intent: RouteIntent,
    admission_reason: AdmissionReason,
    note: []const u8,
    next_action: []const u8,
    candidate: ?RouteCandidate = null,
    quant: QuantAdmission = .{},
    primary_gap: ?capability.NotSupported = null,
    fallback_gap: ?capability.NotSupported = null,
};

pub const RouteAdmission = union(enum) {
    admitted: AdmittedRoute,
    deferred: DeferredRoute,
    blocked: BlockedRoute,

    pub fn candidate(self: RouteAdmission) ?RouteCandidate {
        return switch (self) {
            .admitted => |route| route.candidate,
            .deferred => |route| route.candidate,
            .blocked => |route| route.candidate,
        };
    }

    pub fn selectedProvider(self: RouteAdmission) ?Provider {
        if (self.candidate()) |selected| return selected.provider;
        return null;
    }
};

fn isQuantizedNumeric(numeric: NumericClass) bool {
    return switch (numeric) {
        .q4, .q6, .q8 => true,
        else => false,
    };
}

fn isDenseEmbeddingNumeric(numeric: NumericClass) bool {
    return switch (numeric) {
        .f32, .f16, .bf16, .f8_e4m3, .f8_e5m2 => true,
        else => false,
    };
}

fn resolveRouteIntent(
    comptime op: OpKind,
    numeric: NumericClass,
    requested: ?RouteIntent,
) RouteIntent {
    if (op != .embedding) return .generic;
    if (requested) |intent| {
        if (intent != .generic) return intent;
    }
    if (isQuantizedNumeric(numeric)) return .quantized_embedding;
    if (isDenseEmbeddingNumeric(numeric)) return .dense_embedding;
    return .generic;
}

fn buildQuantAdmission(
    numeric: NumericClass,
    input: QuantAdmissionInput,
    required_witness: QuantWitnessRequirement,
) QuantAdmission {
    return .{
        .numeric_family = if (isQuantizedNumeric(numeric)) numeric else null,
        .concrete_scheme = input.concrete_scheme,
        .layout_tag = input.layout_tag,
        .source = if (isQuantizedNumeric(numeric)) input.source else .not_applicable,
        .required_witness = required_witness,
    };
}

fn routeCandidateFor(
    comptime op: OpKind,
    numeric: NumericClass,
) ?RouteCandidate {
    const preference = comptime preferenceFor(op);
    var selected_provider: ?Provider = null;
    var selected_index: usize = 0;
    var selected_note: []const u8 = "";
    var fallback: ?FallbackCandidate = null;

    for (preference, 0..) |provider, i| {
        if (!provider.supports(op, numeric)) continue;
        if (selected_provider == null) {
            selected_provider = provider;
            selected_index = i;
            selected_note = provider.supportNote(op, numeric) orelse "";
            continue;
        }
        fallback = .{
            .provider = provider,
            .preference_index = @as(u8, @intCast(i)),
            .support_note = provider.supportNote(op, numeric) orelse "",
        };
        break;
    }

    if (selected_provider) |provider| {
        return .{
            .provider = provider,
            .preference_index = @as(u8, @intCast(selected_index)),
            .support_note = selected_note,
            .fallback = fallback,
        };
    }
    return null;
}

fn rejectionAt(
    comptime op: OpKind,
    numeric: NumericClass,
    ordinal: usize,
) ?capability.NotSupported {
    const preference = comptime preferenceFor(op);
    var seen: usize = 0;
    for (preference) |provider| {
        if (provider.reason(op, numeric)) |reason| {
            if (seen == ordinal) return reason;
            seen += 1;
        }
    }
    return null;
}

fn blockNoProvider(
    comptime op: OpKind,
    query: RouteQuery,
    intent: RouteIntent,
) RouteAdmission {
    return .{
        .blocked = .{
            .op = op,
            .numeric = query.numeric,
            .intent = intent,
            .admission_reason = .no_provider_supports_numeric,
            .note = "preference ladder exhausted; no provider declares support for this numeric family",
            .next_action = "change_numeric_family_or_extend_provider_capability",
            .quant = buildQuantAdmission(query.numeric, query.quant, .none),
            .primary_gap = rejectionAt(op, query.numeric, 0),
            .fallback_gap = rejectionAt(op, query.numeric, 1),
        },
    };
}

fn blockEmbeddingIntentMismatch(
    comptime op: OpKind,
    query: RouteQuery,
    intent: RouteIntent,
    candidate: RouteCandidate,
) RouteAdmission {
    return .{
        .blocked = .{
            .op = op,
            .numeric = query.numeric,
            .intent = intent,
            .admission_reason = .embedding_intent_numeric_mismatch,
            .note = switch (intent) {
                .dense_embedding => "dense embedding intent requires a dense floating-point numeric family",
                .quantized_embedding => "quantized embedding intent requires a q4/q6/q8 numeric family",
                .generic => "embedding intent mismatch",
            },
            .next_action = "align_embedding_intent_with_numeric_family",
            .candidate = candidate,
            .quant = buildQuantAdmission(query.numeric, query.quant, .none),
        },
    };
}

fn admitDenseEmbedding(
    comptime op: OpKind,
    numeric: NumericClass,
    candidate: RouteCandidate,
) RouteAdmission {
    return .{
        .admitted = .{
            .op = op,
            .numeric = numeric,
            .intent = .dense_embedding,
            .candidate = candidate,
            .admission_reason = .dense_embedding_provider_match,
            .note = "dense embedding route is admitted on a dense floating-point family; execute remains unwired in foundation",
        },
    };
}

fn deferQuantizedEmbedding(
    comptime op: OpKind,
    query: RouteQuery,
    candidate: RouteCandidate,
) RouteAdmission {
    if (query.quant.concrete_scheme == null) {
        return .{
            .deferred = .{
                .op = op,
                .numeric = query.numeric,
                .intent = .quantized_embedding,
                .candidate = candidate,
                .admission_reason = .quantized_embedding_needs_concrete_scheme,
                .note = "coarse quantized embedding route exists, but concrete quant scheme is missing",
                .next_action = "attach_concrete_quant_scheme_witness",
                .quant = buildQuantAdmission(query.numeric, query.quant, .concrete_scheme),
            },
        };
    }
    if (query.quant.layout_tag == null) {
        return .{
            .deferred = .{
                .op = op,
                .numeric = query.numeric,
                .intent = .quantized_embedding,
                .candidate = candidate,
                .admission_reason = .quantized_embedding_needs_layout_tag,
                .note = "concrete quant scheme is attached, but layout_tag is missing",
                .next_action = "attach_quant_layout_tag",
                .quant = buildQuantAdmission(query.numeric, query.quant, .layout_tag),
            },
        };
    }
    return .{
        .deferred = .{
            .op = op,
            .numeric = query.numeric,
            .intent = .quantized_embedding,
            .candidate = candidate,
            .admission_reason = .quantized_embedding_provider_admission_pending,
            .note = "concrete quant scheme and layout_tag are attached, but provider admission is still numeric-family only in this unit",
            .next_action = "upgrade_provider_query_to_scheme_aware_admission",
            .quant = buildQuantAdmission(query.numeric, query.quant, .scheme_aware_provider_admission),
        },
    };
}

// ============================================================================
// Dispatch error set.
//
// Structured, not silent. Every variant carries enough context for the caller
// to emit a 4xx/5xx with a stable error code.
// ============================================================================

pub const DispatchError = error{
    /// No provider in the chain declares support for this (op, numeric).
    /// The op's preference ladder is either empty (e.g. cascade_attention_
    /// merge_states) or every provider's capability.supportsOp returned
    /// false for this numeric.
    NoProviderSupportsOp,
    /// The op IS supported by at least one provider, but the concrete
    /// encode path has not been wired yet. Deliberately returned by the
    /// foundation-only vtable; replaced by real encoders during serve
    /// integration.
    ExecuteNotWired,
    /// Caller passed a NumericalEnvelope whose `max_abs_input <= 0` —
    /// "undeclared envelope". Surfaced for callers of the envelope-aware
    /// path so undeclared contracts don't silently pass.
    EnvelopeUndeclared,
    /// Caller passed an `input.max_abs_input` that exceeds the envelope's
    /// `max_abs_input` — the MFA-RMSNorm-f16²-overflow class of bug caught
    /// structurally rather than silently.
    EnvelopeExceeded,
};

// ============================================================================
// Execute vtable — Foundation-only stubs.
//
// Serve integration replaces these with real encoders:
//   * mfa  → src/engine/mfa_ops.zig encode* calls.
//   * ggml → llama.cpp sub-op encoders (llama_decode chunks, ggml-metal).
//   * cpu  → Accelerate cblas_sgemm / naive reductions.
//
// Today they ALL return ExecuteNotWired so the "Foundation does not execute"
// invariant is self-evident in the compiled binary.
// ============================================================================

/// Minimal input/output descriptors — kept shallow so Foundation is
/// independent of the concrete engine tensor type. Serve integration will
/// replace these with the real `engine.Tensor` handles.
pub const InputView = struct {
    /// Opaque pointer to the caller-owned input tensor handle. nullable so
    /// tests can pass scalar args.
    data: ?*const anyopaque = null,
    /// Measured max(|x|) across the input tensor. Used by the envelope-aware
    /// `dispatchOpWithEnvelope` path. Advisory for the bare dispatch path.
    max_abs: f32 = 0.0,
    /// Optional shape hint (free-form). Advisory only today.
    shape_note: []const u8 = "",
};

pub const OutputView = struct {
    data: ?*anyopaque = null,
    /// Declared output dtype ("f16" / "bf16" / "f32"). Static string.
    dtype_out: []const u8 = "",
};

/// Foundation vtable — the execute entries return ExecuteNotWired today.
/// Serve integration replaces each function with a real encoder; the
/// dispatch API (comptime provider walk) does NOT change.
const ExecuteFn = *const fn (
    backend: *UnifiedAlgebraBackend,
    op: OpKind,
    numeric: NumericClass,
    input: InputView,
    output: OutputView,
) DispatchError!void;

fn executeMfaStub(
    _: *UnifiedAlgebraBackend,
    _: OpKind,
    _: NumericClass,
    _: InputView,
    _: OutputView,
) DispatchError!void {
    return error.ExecuteNotWired;
}

fn executeGgmlStub(
    _: *UnifiedAlgebraBackend,
    _: OpKind,
    _: NumericClass,
    _: InputView,
    _: OutputView,
) DispatchError!void {
    return error.ExecuteNotWired;
}

fn executeCpuStub(
    _: *UnifiedAlgebraBackend,
    _: OpKind,
    _: NumericClass,
    _: InputView,
    _: OutputView,
) DispatchError!void {
    return error.ExecuteNotWired;
}

pub const ExecuteVTable = struct {
    mfa: ExecuteFn,
    llama_cpp: ExecuteFn,
    cpu: ExecuteFn,

    /// Default vtable — all stubs return ExecuteNotWired. Tests swap in
    /// counter-tracking fakes via `UnifiedAlgebraBackend.withVTable`.
    pub const foundation: ExecuteVTable = .{
        .mfa = executeMfaStub,
        .llama_cpp = executeGgmlStub,
        .cpu = executeCpuStub,
    };
};

// ============================================================================
// UnifiedAlgebraBackend — the namespace-ish struct itself.
//
// Holds two opaque context pointers (MFA + ggml); neither is dereferenced
// here. Serve integration gives them real types (MfaContext / GgmlContext).
// The vtable is a value field so tests can inject fakes without mutating
// the module.
// ============================================================================

pub const UnifiedAlgebraBackend = struct {
    /// MFA context (engine.MfaContext in serve integration). Null until an
    /// MFA-capable session is created.
    mfa_ctx: ?*anyopaque = null,
    /// llama.cpp / ggml context (engine.GgmlContext in serve integration).
    /// Non-null expected in production; nullable here so Foundation tests
    /// can pass a pure-enum backend.
    ggml_ctx: ?*anyopaque = null,
    /// Execute vtable. Default = foundation stubs returning ExecuteNotWired.
    vtable: ExecuteVTable = ExecuteVTable.foundation,

    /// Fresh backend with no contexts and the foundation vtable.
    pub fn init() UnifiedAlgebraBackend {
        return .{};
    }

    /// Build a backend with a specific vtable (for tests injecting fakes).
    pub fn withVTable(v: ExecuteVTable) UnifiedAlgebraBackend {
        return .{ .vtable = v };
    }

    /// Core dispatch — the "收束" of U11.
    ///
    /// Hot path (all comptime-collapsed when `op` is comptime):
    ///   1. Look up the per-op preference ladder (constant slice).
    ///   2. `inline for` over providers in preference order.
    ///   3. `p.supports(op, numeric)` — capability check.
    ///   4. First match → execute via vtable; return success.
    ///   5. No match → NoProviderSupportsOp.
    ///
    /// Zero heap, zero allocator, zero *anyopaque vtable on the decision
    /// path (the vtable for EXECUTE is one indirect call, unavoidable).
    pub inline fn dispatchOp(
        self: *UnifiedAlgebraBackend,
        comptime op: OpKind,
        numeric: NumericClass,
        input: InputView,
        output: OutputView,
    ) DispatchError!void {
        const preference = comptime preferenceFor(op);
        inline for (preference) |provider| {
            if (provider.supports(op, numeric)) {
                @branchHint(.likely);
                const exec = switch (provider) {
                    .mfa => self.vtable.mfa,
                    .llama_cpp => self.vtable.llama_cpp,
                    .cpu => self.vtable.cpu,
                };
                return exec(self, op, numeric, input, output);
            }
        }
        return error.NoProviderSupportsOp;
    }

    /// Route-only helper: return the provider that WOULD be selected for
    /// (op, numeric) without actually executing. Useful for tests and
    /// diagnostic metrics (`/metrics/algebra_route`).
    ///
    /// Returns null iff no provider in the ladder supports the pair.
    pub inline fn routeOp(
        comptime op: OpKind,
        numeric: NumericClass,
    ) ?Provider {
        const preference = comptime preferenceFor(op);
        inline for (preference) |provider| {
            if (provider.supports(op, numeric)) return provider;
        }
        return null;
    }

    /// Wave 1 truthful route/admission query.
    ///
    /// This keeps three concerns separate:
    ///   1. route candidate truth (`candidate` + optional fallback),
    ///   2. admission truth (`admitted` / `deferred` / `blocked`),
    ///   3. execute truth (`route_only_execute_not_wired` for this unit).
    ///
    /// Embedding gets the extra Wave 1 honesty:
    ///   * dense floating-point embedding can be admitted at route layer
    ///   * quantized embedding stays deferred until concrete scheme/layout
    ///     witnesses and scheme-aware provider admission exist
    pub inline fn routeAdmission(
        comptime op: OpKind,
        query: RouteQuery,
    ) RouteAdmission {
        const intent = resolveRouteIntent(op, query.numeric, query.intent);
        const candidate = routeCandidateFor(op, query.numeric) orelse return blockNoProvider(op, query, intent);

        if (op == .embedding) {
            switch (intent) {
                .dense_embedding => {
                    if (!isDenseEmbeddingNumeric(query.numeric)) {
                        return blockEmbeddingIntentMismatch(op, query, intent, candidate);
                    }
                    return admitDenseEmbedding(op, query.numeric, candidate);
                },
                .quantized_embedding => {
                    if (!isQuantizedNumeric(query.numeric)) {
                        return blockEmbeddingIntentMismatch(op, query, intent, candidate);
                    }
                    return deferQuantizedEmbedding(op, query, candidate);
                },
                .generic => {},
            }
        }

        return .{
            .admitted = .{
                .op = op,
                .numeric = query.numeric,
                .intent = .generic,
                .candidate = candidate,
                .admission_reason = .generic_provider_match,
                .note = "provider route is truthful for this (op, numeric); execute remains unwired in foundation",
            },
        };
    }

    /// Envelope-aware variant — gate the dispatch on the
    /// `NumericalEnvelope` contract BEFORE the provider walk, catching the
    /// MFA-RMSNorm-f16²-overflow class of bug (|x|>255 in f16) structurally
    /// instead of silently returning garbage.
    ///
    /// Happy path delegates to `dispatchOp`, so envelope-aware callers get
    /// the same zero-cost provider-selection path plus explicit envelope
    /// errors.
    pub inline fn dispatchOpWithEnvelope(
        self: *UnifiedAlgebraBackend,
        comptime op: OpKind,
        numeric: NumericClass,
        envelope: *const NumericalEnvelope,
        input: InputView,
        output: OutputView,
    ) DispatchError!void {
        if (!(envelope.max_abs_input > 0.0)) return error.EnvelopeUndeclared;
        if (input.max_abs > envelope.max_abs_input) return error.EnvelopeExceeded;
        return self.dispatchOp(op, numeric, input, output);
    }
};

// ============================================================================
// Inline smoke tests — keep `zig test src/backend_algebra_unified.zig`
// minimally sound even without the barrel test module. Full property suite
// lives in src/test_backend_algebra_unified.zig.
// ============================================================================

test "smoke: GEMM f16 routes to MFA" {
    try std.testing.expectEqual(
        Provider.mfa,
        UnifiedAlgebraBackend.routeOp(.gemm, .f16).?,
    );
}

test "smoke: RMSNorm f16 routes to llama_cpp (ggml)" {
    try std.testing.expectEqual(
        Provider.llama_cpp,
        UnifiedAlgebraBackend.routeOp(.rmsnorm, .f16).?,
    );
}

test "smoke: cascade_attention_merge_states has no route" {
    try std.testing.expectEqual(
        @as(?Provider, null),
        UnifiedAlgebraBackend.routeOp(.cascade_attention_merge_states, .f16),
    );
}

test "smoke: dispatchOp returns ExecuteNotWired on foundation vtable" {
    var backend = UnifiedAlgebraBackend.init();
    try std.testing.expectError(
        error.ExecuteNotWired,
        backend.dispatchOp(.gemm, .f16, .{}, .{}),
    );
}

test "smoke: dense embedding admission is explicit and execute stays unwired" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .f32,
    });
    try std.testing.expectEqual(@as(?Provider, .llama_cpp), route.selectedProvider());
    switch (route) {
        .admitted => |admitted| {
            try std.testing.expectEqual(RouteIntent.dense_embedding, admitted.intent);
            try std.testing.expectEqual(ExecuteSurface.route_only_execute_not_wired, admitted.execute_surface);
            try std.testing.expect(admitted.candidate.fallback != null);
            try std.testing.expectEqual(Provider.cpu, admitted.candidate.fallback.?.provider);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "smoke: quantized embedding admission defers without a concrete scheme witness" {
    const route = UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .q4,
    });
    try std.testing.expectEqual(@as(?Provider, .llama_cpp), route.selectedProvider());
    switch (route) {
        .deferred => |deferred| {
            try std.testing.expectEqual(RouteIntent.quantized_embedding, deferred.intent);
            try std.testing.expectEqual(AdmissionReason.quantized_embedding_needs_concrete_scheme, deferred.admission_reason);
            try std.testing.expectEqual(ExecuteSurface.route_only_execute_not_wired, deferred.execute_surface);
            try std.testing.expectEqual(QuantWitnessRequirement.concrete_scheme, deferred.quant.required_witness);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "smoke: @sizeOf bounded (two ctx ptrs + vtable of three fn ptrs)" {
    // UnifiedAlgebraBackend holds 2 pointers + a 3-ptr vtable = 5 usize.
    // Adjust upward only if fields are added; the invariant is "constant".
    const size = @sizeOf(UnifiedAlgebraBackend);
    try std.testing.expect(size <= 8 * @sizeOf(usize));
}
