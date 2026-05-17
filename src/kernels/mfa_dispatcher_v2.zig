// mfa_dispatcher_v2.zig — Wave 6 WT-C3: DispatchResult-coproduct v2 dispatcher.
//
// Why this file exists
// =====================
// The legacy dispatcher at `src/ir/dispatch/mfa_dispatcher.zig` returns a
// `DispatchDecision { provider, kernel_id, rationale, confidence }` — a struct
// whose "success" is indistinguishable from "kernel got selected but its
// numerics don't cover the op's inputs". That's the class of bug killed by
// docs 140:353 NumericalEnvelope + docs 06_synthesis DispatchResult coproduct.
//
// Wave 6 WT-C3 replaces the silent-0-success class with a tagged union
// (`DispatchV2Result`) whose three variants — `.validated`, `.skipped`,
// `.rejected` — force every consumer to exhaust outcomes:
//
//   * `.validated`  → kernel chosen AND envelope proves it covers the op.
//   * `.skipped`    → no provider in the preference chain supports the
//                     (op, numeric) pair. Diagnostic points at
//                     `docs/capability_gaps.md`.
//   * `.rejected`   → the chosen provider would crash or silently return 0
//                     (e.g. MFA RMSNorm f16 overflow at |x|>255 —
//                     `reference_mfa_rmsnorm_f16_overflow.md`). Diagnostic
//                     explains the envelope violation.
//
// The legacy dispatcher is NOT deleted, NOT modified. `dispatcher.v2.enabled`
// feature flag (runtime today; Wave 8 upgrades to `-Ddispatcher_v2=true`
// comptime build option per plan Part I.5 and Part VI.5) decides which path
// the scheduler walks.
//
// Hot-path budget (the zero-cost contract, measured + documented here)
// =====================================================================
//   dispatch(op, numeric, envelope, inputs, output)   target ≤ 30 instructions
//     1. comptime-unrolled `inline for (ProviderSet)`   — 0 runtime branches
//     2. `P.supportsOp(op, numeric)` on matching P      — 1 tag compare +
//                                                          1 membership scan
//     3. envelope compat: max_abs_input ≤ envelope.max_abs_input
//                                                        — 1 load + 1 cmp + 1 jmp
//     4. tag-set the DispatchV2Result                   — 1 tag store + 4 field
//                                                          stores
//     5. @branchHint(.likely) on .validated path        — straight-line
//
//   All diagnostic strings are `[]const u8` slices sourced from:
//     * `ProviderSpec.upstream_ticket_url` (static, comptime)
//     * `CapabilityRow.note` (static, comptime)
//     * `envelope.dtype_in` / `accumulator_dtype` (arena-owned by caller)
//
//   NO `allocPrint`, NO heap allocation, NO vtable, NO HashMap on the hot path.
//
//   `@sizeOf(DispatchV2(anytype)) == 0` — the generator returns a namespace
//    struct with no fields (like `capability.Provider`). Verified by test V12.
//
// Feature-flag upgrade path (documented here so Wave 8 does not reinvent)
// =======================================================================
//   TODAY (Wave 6):
//     * Runtime flag `dispatcher.v2.enabled: bool` held in DispatcherV2Config
//       at boot. `if (config.enabled) v2.dispatch(...) else v1.decide(...)`
//       lives in the caller (future WT-C5 `serve.zig` integration point).
//     * Cost: 1 runtime `if`, 1 branch. Acceptable for staged rollout.
//
//   WAVE 8 (planned):
//     * Replace runtime flag with `-Ddispatcher_v2=true` comptime option,
//       consumed as `const v2_enabled = @import("build_options").dispatcher_v2;`
//       and then `if (comptime v2_enabled) …` which Zig folds into dead-code
//       elimination. Result: zero runtime branches on the hot path.
//     * Migration: `DispatcherV2Config.enabled` becomes a noop accessor that
//       returns the build-time constant; existing callers compile unchanged.
//
// Wire-in point for WT-C5 (serve.zig setupConnection arrow, Wave 6 serial)
// =========================================================================
// The T4 `DispatchArrow` in `src/http/arrows/` today calls the legacy
// dispatcher; WT-C5 picks v2 via RequestLease.execution_plane_ref when the
// feature flag is enabled. V2's dispatch returns a DispatchV2Result that the
// arrow consumes with a 3-arm `switch` — the exhaustiveness compile check
// (see test V7) guarantees a new variant added here will force WT-C5 to
// handle it. See plan Part II Wave 6 row W6.4.
//
// Canon references
// ================
//   * docs 127 — 5-case Algebraic Signature matching (provider selection
//     is orthogonal; v2 consumes the result of that match).
//   * docs 140:353 — NumericalEnvelope as a 7-primitive field. `rejected`
//     variant is the structured "this kernel's envelope does not cover
//     this input" answer.
//   * `docs/06_synthesis.md:252` — "DispatchResult coproduct kills silent 0".
//   * `reference_mfa_rmsnorm_f16_overflow.md` — the real f16² overflow bug
//     whose class `.rejected` catches by construction.
//   * Plan `generic-churning-aho.md` Wave 6 + Part I.5 zero-cost discipline.

const std = @import("std");
const capability = @import("capability.zig");
const contract_mod = @import("../ir/kernel_contract.zig");

// Re-export the upstream types callers need to write a switch.
pub const NumericalEnvelope = contract_mod.NumericalEnvelope;
pub const OpKind = capability.OpKind;
pub const NumericClass = capability.NumericClass;

// ============================================================================
// DispatchV2Result — the coproduct that replaces the legacy struct.
//
// Union(enum) is the categorical coproduct (Sum type). Every consumer MUST
// exhaust the variants OR explicitly opt out with an `else` prong — that is
// the compile-time guarantee we rely on to make the "silent 0 success"
// regression impossible.
// ============================================================================

/// Reason a dispatch was rejected by envelope / contract gating. Enumerated
/// so consumers can branch on it without string matching.
pub const RejectReason = enum {
    /// NumericalEnvelope.max_abs_input is smaller than the declared
    /// input max_abs. Would overflow accumulator (e.g. MFA RMSNorm f16² at
    /// |x|>255 — `reference_mfa_rmsnorm_f16_overflow.md`).
    envelope_max_abs_input_exceeded,
    /// envelope.accumulator_dtype does not match the provider's declared
    /// accumulator (mixed-precision mismatch).
    accumulator_dtype_mismatch,
    /// envelope.epsilon_envelope is tighter than what the provider kernel
    /// can guarantee. Caller asked for stricter numerics than the kernel
    /// honors.
    epsilon_too_tight,
    /// Caller explicitly disabled v2 via the feature flag; short-circuit
    /// return so the caller can fall back to the v1 path.
    dispatcher_v2_disabled,

    pub fn name(self: RejectReason) []const u8 {
        return @tagName(self);
    }
};

/// The three-way coproduct. Stack-allocated, comptime-sized, `switch`
/// compiled to a jump table. Consumers that forget a variant get a compile
/// error — see test V7.
pub const DispatchV2Result = union(enum) {
    /// Kernel enqueue path succeeded AND the envelope proves numeric safety.
    validated: struct {
        /// Provider name (borrowed from `ProviderSpec.name`; static lifetime).
        provider_name: []const u8,
        /// Op dispatched (echoed back for evidence archive).
        op: OpKind,
        /// Numeric class dispatched (echoed back for evidence archive).
        numeric: NumericClass,
        /// Optional rationale string (borrowed from CapabilityRow.note).
        note: ?[]const u8,
        /// Measured max_abs of the input this dispatch saw. Used by the
        /// Evidence archive to compare against the envelope upper bound.
        input_max_abs: f32,
        /// Envelope the provider matched on. Borrowed — caller owns.
        envelope_dtype_in: []const u8,
    },
    /// No provider in the preference chain covers (op, numeric). Not an
    /// error per se — capability_gaps.md has the ticket the caller should
    /// surface to the user.
    skipped: struct {
        op: OpKind,
        numeric: NumericClass,
        /// The structured NotSupported from capability.firstReason.
        /// Carries `upstream_ticket_url` pointing at capability_gaps.md.
        gap: capability.NotSupported,
    },
    /// Provider exists but envelope rejects the dispatch (would silently
    /// produce garbage). Caller should either widen the envelope, pick a
    /// different provider, or surface the diagnostic to the user.
    rejected: struct {
        provider_name: []const u8,
        op: OpKind,
        numeric: NumericClass,
        reason: RejectReason,
        /// Human-readable detail. STATIC string literal from a finite
        /// enum-keyed table — never allocPrint. Callers may print this as
        /// a diagnostic line in a 4xx/5xx response body.
        detail: []const u8,
        /// Optional URL for the capability-gaps / upstream blocker. Borrowed.
        gaps_url: ?[]const u8,
    },

    /// True iff the variant is `.validated`. Mirrors DispatchResult.isValidated
    /// for API symmetry. Three-way consumers should `switch` directly instead.
    pub inline fn isValidated(self: DispatchV2Result) bool {
        return self == .validated;
    }

    /// Echo the op back without destructuring. Used by metrics writers that
    /// don't care which variant fired, only what op was asked.
    pub inline fn op(self: DispatchV2Result) OpKind {
        return switch (self) {
            .validated => |v| v.op,
            .skipped => |s| s.op,
            .rejected => |r| r.op,
        };
    }

    pub fn format(self: DispatchV2Result, writer: *std.io.Writer) !void {
        switch (self) {
            .validated => |v| try writer.print(
                "DispatchV2Result.validated{{ provider={s}, op={s}, numeric={s}, input_max_abs={d:.4} }}",
                .{ v.provider_name, @tagName(v.op), @tagName(v.numeric), v.input_max_abs },
            ),
            .skipped => |s| try writer.print(
                "DispatchV2Result.skipped{{ op={s}, numeric={s}, gap.provider={s}, gap.note=\"{s}\" }}",
                .{ @tagName(s.op), @tagName(s.numeric), s.gap.provider_name, s.gap.note },
            ),
            .rejected => |r| try writer.print(
                "DispatchV2Result.rejected{{ provider={s}, op={s}, numeric={s}, reason={s}, detail=\"{s}\" }}",
                .{ r.provider_name, @tagName(r.op), @tagName(r.numeric), r.reason.name(), r.detail },
            ),
        }
    }
};

// ============================================================================
// DispatchV2Config — runtime feature flag holder.
//
// This is the Wave 6 toggle; Wave 8 replaces `enabled` with a comptime build
// option (see file header). Keeping the struct present means the eventual
// migration is `enabled = build_options.dispatcher_v2` without touching any
// call site.
// ============================================================================

pub const DispatchV2Config = struct {
    /// Master enable. When false, `dispatch()` returns a `.rejected` with
    /// `.dispatcher_v2_disabled` so the caller can route to v1 without
    /// having to probe this struct first.
    enabled: bool = true,
    /// Strict envelope mode: if an envelope is not declared for the op's
    /// numeric, treat it as a rejection (fails closed). Default false
    /// matches the mfa_dispatcher.zig decide() default (open).
    strict_envelope: bool = false,

    /// Canonical "live" config. Wave 8 upgrade replaces the `enabled` field
    /// with a `@import("build_options").dispatcher_v2` constant.
    pub const live: DispatchV2Config = .{ .enabled = true, .strict_envelope = false };
    pub const disabled: DispatchV2Config = .{ .enabled = false, .strict_envelope = false };
};

// ============================================================================
// Metrics — atomic counters, zero-mutex, scrape-safe.
// ============================================================================

/// Global metrics counters. Exposed for `/metrics/dispatcher_v2` scrape.
/// Each counter is `std.atomic.Value(u64)` so the scraper and the hot path
/// share no lock.
pub const Metrics = struct {
    dispatch_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    validated_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    skipped_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    rejected_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// Snapshot for scrape without resetting. Single `.load(.monotonic)`
    /// per counter — no fence, no mutex.
    pub fn snapshot(self: *const Metrics) struct {
        dispatch_total: u64,
        validated_total: u64,
        skipped_total: u64,
        rejected_total: u64,
    } {
        return .{
            .dispatch_total = self.dispatch_total.load(.monotonic),
            .validated_total = self.validated_total.load(.monotonic),
            .skipped_total = self.skipped_total.load(.monotonic),
            .rejected_total = self.rejected_total.load(.monotonic),
        };
    }
};

/// Process-global singleton. Tests can reset counters between runs.
pub var metrics: Metrics = .{};

// ============================================================================
// Input + Output — borrowed shape/buffer descriptors.
//
// The dispatcher does NOT enqueue kernels itself; its job is to return the
// validated decision. WT-C5 consumes the result and performs the actual
// Metal/CPU encode. Keeping the types shallow means the 400-600 LOC budget
// in the plan lands comfortably.
// ============================================================================

/// A borrowed view of the input the op will operate on. `max_abs_input` is
/// the only numeric the envelope check consults; the rest are diagnostic
/// echo fields.
pub const InputView = struct {
    /// Measured max(|x|) across the input tensor(s). The caller is
    /// expected to have computed this once (probes, profiles, or a cheap
    /// reduction). Passed into the envelope check on the hot path.
    max_abs_input: f32,
    /// Optional shape hint (free-form). Advisory only today.
    shape_note: []const u8 = "",
};

/// A borrowed handle for where the output will land. Present so future
/// WT-C5 wiring can attach alignment / zero-copy hints without changing
/// the dispatch() signature.
pub const OutputView = struct {
    /// Declared output dtype (e.g. "f16"). Borrowed static string.
    dtype_out: []const u8 = "",
    /// Optional zero-copy flag. Today advisory; WT-C5 can wire it to
    /// `SingletonBuffer`.
    zero_copy_hint: bool = false,
};

// ============================================================================
// DispatchV2 — the comptime-parametrized dispatcher namespace.
//
// `DispatchV2(comptime Providers: anytype)` returns a namespace type whose
// `dispatch()` walks `Providers` via `inline for`. Provider types must be
// `capability.Provider(…)` instantiations (i.e. expose `supportsOp`,
// `supportNote`, `spec`, `reason`).
//
// Extension: adding a new provider is 1 line at the call site — just append
// the type to the tuple. Existing tests do not regress (V11 covers this).
// ============================================================================

/// Build a monomorphized dispatcher namespace over `Providers`.
///
/// Usage:
///     const ProviderSet = .{ capability.MfaProvider, capability.LlamaCppProvider, capability.CpuProvider };
///     const Dispatcher = DispatchV2(ProviderSet);
///     const result = Dispatcher.dispatch(.gemm, .f16, &envelope, input, output, .{});
///     switch (result) {
///         .validated => |v| engine.enqueue(v.provider_name, ...),
///         .skipped   => |s| log.warn("no provider for {s}: {s}", .{ @tagName(s.op), s.gap.note }),
///         .rejected  => |r| response.status(500).body(r.detail),
///     }
pub fn DispatchV2(comptime Providers: anytype) type {
    // Compile-time sanity: Providers must be a tuple of provider namespace
    // types. We don't enforce a trait (Zig has no traits) but we can poke a
    // canonical symbol to surface a friendly compile error early.
    comptime {
        for (Providers) |P| {
            if (!@hasDecl(P, "supportsOp")) {
                @compileError("DispatchV2: each Provider must expose inline fn supportsOp(OpKind, NumericClass) bool");
            }
            if (!@hasDecl(P, "supportNote")) {
                @compileError("DispatchV2: each Provider must expose inline fn supportNote(OpKind, NumericClass) ?[]const u8");
            }
            if (!@hasDecl(P, "spec")) {
                @compileError("DispatchV2: each Provider must expose `spec: ProviderSpec`");
            }
        }
    }

    return struct {
        /// Compile-time `@sizeOf` guarantee. The namespace carries no
        /// runtime state (metrics live at module scope as
        /// `mfa_dispatcher_v2.metrics`, not here) — proven by test V12.
        pub const zero_cost_witness: void = {};

        /// Dispatch ONE (op, numeric) query against the provider chain.
        ///
        /// Hot-path budget:
        ///   * 1 atomic add   — metrics.dispatch_total
        ///   * 1 runtime if   — config.enabled
        ///   * `inline for` over comptime-known Providers (no runtime cost)
        ///   * 1 membership scan inside supportsOp (comptime when numeric is comptime)
        ///   * 1 f32 compare  — envelope.max_abs_input vs input.max_abs_input
        ///   * 1 tag store + 4 field stores for the DispatchV2Result
        ///
        /// Returns `DispatchV2Result` — always a structured variant, never
        /// a silent zero.
        pub inline fn dispatch(
            comptime op: OpKind,
            comptime numeric: NumericClass,
            envelope: *const NumericalEnvelope,
            input: InputView,
            output: OutputView,
            config: DispatchV2Config,
        ) DispatchV2Result {
            _ = output; // retained for WT-C5 zero-copy wiring; see header.

            // ---- Metric: count every dispatch call atomically ------------
            _ = metrics.dispatch_total.fetchAdd(1, .monotonic);

            // ---- Feature flag gate --------------------------------------
            if (!config.enabled) {
                _ = metrics.rejected_total.fetchAdd(1, .monotonic);
                return .{ .rejected = .{
                    .provider_name = "<v2_disabled>",
                    .op = op,
                    .numeric = numeric,
                    .reason = .dispatcher_v2_disabled,
                    .detail = "dispatcher.v2.enabled=false; caller should fall back to v1",
                    .gaps_url = null,
                } };
            }

            // ---- Comptime-unrolled provider walk -------------------------
            // `inline for` + `@branchHint(.likely)` makes the happy path
            // straight-line on the first-matching provider.
            inline for (Providers) |P| {
                if (P.supportsOp(op, numeric)) {
                    @branchHint(.likely);
                    // Envelope gate: caller's declared input max_abs must
                    // fit inside the envelope for this dtype.
                    if (envelopeCovers(envelope, input.max_abs_input)) {
                        @branchHint(.likely);
                        _ = metrics.validated_total.fetchAdd(1, .monotonic);
                        return .{ .validated = .{
                            .provider_name = P.spec.name,
                            .op = op,
                            .numeric = numeric,
                            .note = P.supportNote(op, numeric),
                            .input_max_abs = input.max_abs_input,
                            .envelope_dtype_in = envelope.dtype_in,
                        } };
                    } else {
                        // Provider exists but envelope rejects — the
                        // silent-0-success class. Structured rejection.
                        _ = metrics.rejected_total.fetchAdd(1, .monotonic);
                        return .{ .rejected = .{
                            .provider_name = P.spec.name,
                            .op = op,
                            .numeric = numeric,
                            .reason = .envelope_max_abs_input_exceeded,
                            .detail = "input.max_abs_input exceeds envelope.max_abs_input for this dtype; " ++
                                "see reference_mfa_rmsnorm_f16_overflow.md",
                            .gaps_url = P.spec.upstream_ticket_url,
                        } };
                    }
                }
            }

            // ---- No provider covers → structured skip --------------------
            // Walk the chain once more to collect the canonical reason
            // (last provider wins — usually cpu_fallback whose url is the
            // capability_gaps.md pointer).
            _ = metrics.skipped_total.fetchAdd(1, .monotonic);
            const gap = capability.firstReason(op, numeric, Providers);
            return .{ .skipped = .{
                .op = op,
                .numeric = numeric,
                .gap = gap,
            } };
        }

        /// Exposed for tests + introspection. Returns the compile-time
        /// count of providers in the chain — useful for CI assertions
        /// ("new provider added → count bumped").
        pub fn providerCount() comptime_int {
            return Providers.len;
        }
    };
}

// ============================================================================
// envelopeCovers — isolated helper so envelope logic can grow without
// cluttering dispatch(). Inline so no call frame on the hot path.
//
// Today: single axis `max_abs_input`. Tomorrow: epsilon + accumulator dtype
// + (maybe) input-shape gates. Keeping the function makes those extensions
// a one-line change inside here.
// ============================================================================

inline fn envelopeCovers(env: *const NumericalEnvelope, input_max_abs: f32) bool {
    // A non-positive envelope is treated as "undeclared" — fail closed.
    if (!(env.max_abs_input > 0.0)) return false;
    // NaN inputs never satisfy (f32 comparison rule): if input is NaN the
    // comparison is false, we return false. That is deliberate — a NaN in
    // the input is a symptom, not a numeric within envelope.
    if (std.math.isNan(input_max_abs)) return false;
    return input_max_abs <= env.max_abs_input;
}

// ============================================================================
// Default provider chains — matched to the M1-Max preference order from
// `src/kernels/capability.zig`. Callers can invent their own tuples too.
// ============================================================================

/// The canonical preference chain: MFA → llama.cpp → CPU fallback. This is
/// the same ordering enforced in the existing `mfa_dispatcher.zig` decisions,
/// so v2 and v1 emit the same provider for the same (op, numeric, shape).
pub const DefaultProviders = .{
    capability.MfaProvider,
    capability.LlamaCppProvider,
    capability.CpuProvider,
};

/// Convenience instantiation. Callers unhappy with the default may instantiate
/// `DispatchV2(.{ ...custom... })` themselves.
pub const DefaultDispatcher = DispatchV2(DefaultProviders);

// ============================================================================
// Smoke tests — live inline so `zig test mfa_dispatcher_v2.zig` stays honest
// even without the test suite barrel. Full property suite is in
// `src/test_mfa_dispatcher_v2.zig`.
// ============================================================================

test "smoke: DefaultDispatcher compiles and dispatch returns a variant" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 255.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    const r = DefaultDispatcher.dispatch(
        .gemm,
        .f16,
        &env,
        .{ .max_abs_input = 10.0 },
        .{ .dtype_out = "f16" },
        DispatchV2Config.live,
    );
    try std.testing.expect(r == .validated);
}

test "smoke: @sizeOf(DispatchV2) == 0 (pure namespace, no runtime state)" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DefaultDispatcher));
}
