// validator_zc_gated.zig — NumericalEnvelope-gated wrapper over
// ValidatorZC's cb_eval (Phase 2 of mfa_rmsnorm_wiring_research_2026_04_19.md).
//
// Why this file exists (separate from validator_zc.zig)
// ======================================================
// `feedback_parallel_agents_same_file_rule` and the author's own comment
// at the top of `validator_zc.zig` make it risky to modify that file
// while other agents may be working on it. The gate functionality
// belongs to the WIRING concern (serve decode lane), not the zero-copy
// mechanics, so it naturally lives alongside:
//
//   validator_zc.zig           — the cb_eval hijack mechanics (tensor
//                                 wrapping, MFA encode, cross-queue wait)
//   validator_zc_envelope.zig  — the pure envelope function + constants
//   validator_zc_gated.zig     — the wired-together wrapper that
//                                 serve.zig registers as cb_eval (THIS
//                                 FILE)
//
// Design (Candidate C of the research doc)
// =========================================
// The wrapper owns an `EnvelopeConfig` + counters + the underlying
// `ValidatorZC`. Its `cbEvalGated` function has the signature llama.cpp
// expects. On each `ask=false` observation it:
//
//   1. Filters to `GGML_OP_RMS_NORM` with f32 src (the same gate
//      `validator_zc.zig` already applies); non-match → return true and
//      do nothing (ggml trusts us but we didn't mutate).
//   2. Reads an 8-point strided |max| on the f32 input slice via
//      `envelope_mod.estimateMaxAbsF32`.
//   3. Checks `coversInputF32(&cfg, max_abs)`. Reject → increment
//      `rejected_envelope` counter, return true (ggml output stands).
//   4. Admit → delegate to `ValidatorZC.tryRmsNormSubstitute`. On success
//      increment `validated_envelope`; on fallback increment
//      `fallbacks_from_gate`.
//
// The underlying `ValidatorZC.tryRmsNormSubstitute` is unmodified — the
// wrapper is a pure composition over it. That keeps the zero-copy
// mechanics file stable under parallel edits.
//
// Zero-cost contract
// ==================
// Hot path (per RMSNorm dispatch, flag ON):
//   * 2 tensor-field loads + 2 tag compares  (filter gate)
//   * 8 f32 loads + 7 fmax                    (envelope estimate)
//   * 2 f32 compares + 1 NaN check            (coversInputF32)
//   * 1 non-atomic counter += 1               (validated OR rejected)
//   * If admitted: validator_zc delegation (unchanged cost)
//
// Flag OFF hot path: `cb_eval` is null on the llama_context; the fn is
// never invoked. Zero runtime cost.
//
// Counters use plain `u64` additions because cb_eval is invoked from a
// single thread inside `llama_decode`'s scheduler — no concurrency across
// the ValidatorZCGated instance. For scrape-time read from a metrics
// handler, callers must either snapshot after decode completes or
// upgrade to `std.atomic.Value(u64)` in a follow-up. For today's serve
// lane this is acceptable because `/metrics/*` is already called
// per-request, not per-tensor.
//
// References
// ==========
//   - docs/mfa_rmsnorm_wiring_research_2026_04_19.md §4.3, §5
//   - src/engine/validator_zc.zig                     (unchanged)
//   - src/engine/validator_zc_envelope.zig            (pure helper)
//   - reference_mfa_rmsnorm_f16_overflow.md           (the bug the gate closes)

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

const validator_zc = @import("validator_zc.zig");
const envelope_mod = @import("validator_zc_envelope.zig");

pub const EnvelopeConfig = envelope_mod.EnvelopeConfig;
pub const default_unpatched_envelope = envelope_mod.default_unpatched_envelope;
pub const default_patched_envelope = envelope_mod.default_patched_envelope;

// ============================================================================
// ValidatorZCGated — owns the envelope + counters + underlying ValidatorZC.
//
// Lifetime contract: caller allocates this on the heap (so the pointer
// stays stable across llama_decode calls), registers `&cbEvalGated` as
// `llama_context_params.cb_eval` with `@ptrCast(self)` as user_data, and
// calls `deinit()` + destroy on shutdown.
// ============================================================================

pub const ValidatorZCGated = struct {
    /// Envelope config. Mutable post-init so tests can sweep different
    /// configs cheaply.
    cfg: EnvelopeConfig = default_unpatched_envelope,

    /// The underlying zero-copy validator. Owned by this struct —
    /// `deinit` tears it down.
    inner: validator_zc.ValidatorZC,

    // Counters — non-atomic, single-threaded cb_eval contract (§zero-cost
    // notes above). Read via `snapshot()` after decode.

    /// Total tensors observed by the callback (after ask=false).
    observed: u64 = 0,
    /// Tensors whose op/dtype matched the RMSNorm filter.
    matched: u64 = 0,
    /// Tensors the envelope rejected (|input_max_abs| > cfg.max_abs_input,
    /// or NaN, or cfg.max_abs_input ≤ 0). ggml output stands.
    rejected_envelope: u64 = 0,
    /// Tensors the envelope admitted AND ValidatorZC.tryRmsNormSubstitute
    /// returned true (the substitute fired).
    validated_envelope: u64 = 0,
    /// Tensors the envelope admitted but the substitute fell back
    /// (pool-wrap alignment / shape / scratch-size issue). ggml output
    /// stands.
    fallbacks_from_gate: u64 = 0,

    pub fn init(a: std.mem.Allocator, cfg: EnvelopeConfig, max_scratch_bytes: u64) !ValidatorZCGated {
        const inner = try validator_zc.ValidatorZC.init(a, max_scratch_bytes);
        return .{
            .cfg = cfg,
            .inner = inner,
        };
    }

    pub fn deinit(self: *ValidatorZCGated) void {
        self.inner.deinit();
    }

    /// Snapshot of counters. Cheap struct copy; safe to call from metric
    /// handlers between decode calls.
    pub const Snapshot = struct {
        observed: u64,
        matched: u64,
        rejected_envelope: u64,
        validated_envelope: u64,
        fallbacks_from_gate: u64,
        pool_wrap_cache_entries: u32,
    };

    pub fn snapshot(self: *const ValidatorZCGated) Snapshot {
        return .{
            .observed = self.observed,
            .matched = self.matched,
            .rejected_envelope = self.rejected_envelope,
            .validated_envelope = self.validated_envelope,
            .fallbacks_from_gate = self.fallbacks_from_gate,
            .pool_wrap_cache_entries = self.inner.pool_wrap.count(),
        };
    }

    /// Admit/reject gate. Pure, no side effects. Exposed for test/introspection.
    pub inline fn admits(self: *const ValidatorZCGated, input_max_abs: f32) bool {
        return envelope_mod.coversInputF32(&self.cfg, input_max_abs);
    }
};

// ============================================================================
// cb_eval callback — the llama.cpp-facing entry point.
//
// Signature MUST match ggml_backend_sched_eval_callback:
//   bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor *t,
//                                             bool ask,
//                                             void *user_data);
// ============================================================================

pub fn cbEvalGated(t: [*c]c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const self = @as(*ValidatorZCGated, @ptrCast(@alignCast(user_data orelse return false)));
    if (t == null) return false;
    const tensor: *c.ggml_tensor = t;

    // Filter: only RMS_NORM on f32 is eligible for the substitute today.
    // Every other op passes through with ggml's native implementation.
    if (tensor.op != c.GGML_OP_RMS_NORM) return false;

    if (ask) return true;
    self.observed += 1;

    // From here we know ask=false AND op=RMS_NORM. Pre-flight the
    // dtype/shape checks cheaply so the envelope reduction only runs
    // when the substitute CAN fire.
    if (tensor.type != c.GGML_TYPE_F32) {
        // Non-f32 RMSNorm: not in our substitute surface. Return true so
        // ggml's own output stands (we didn't mutate). Counter does not
        // increment matched because this isn't a target tensor class.
        return true;
    }
    if (tensor.src[0] == null) return true;
    const input_tensor = tensor.src[0];
    if (input_tensor.*.type != c.GGML_TYPE_F32) return true;
    if (input_tensor.*.data == null) return true;

    const hidden_dim = tensor.ne[0];
    const n_tokens = tensor.ne[1];
    if (hidden_dim <= 0 or n_tokens <= 0) return true;
    if (tensor.ne[2] != 1 or tensor.ne[3] != 1) return true;

    self.matched += 1;

    // Envelope gate — read the f32 input via unified memory and stride-sample.
    const nelems_u: usize = @intCast(@as(i64, hidden_dim) * @as(i64, n_tokens));
    const data_ptr = @as([*]const f32, @ptrCast(@alignCast(input_tensor.*.data)));
    const slice = data_ptr[0..nelems_u];
    const input_max_abs = envelope_mod.estimateMaxAbsF32(slice, self.cfg.stride_samples);

    if (!envelope_mod.coversInputF32(&self.cfg, input_max_abs)) {
        self.rejected_envelope += 1;
        // Leave tensor.data untouched so ggml's native output stands.
        return true;
    }

    // Envelope admits. Delegate to the underlying zero-copy substitute.
    if (self.inner.tryRmsNormSubstitute(tensor)) {
        self.validated_envelope += 1;
    } else {
        self.fallbacks_from_gate += 1;
    }
    return true;
}

// ============================================================================
// Report printer — mirrors ValidatorZC.printReport, for shutdown banner.
// ============================================================================

pub fn printReport(self: *const ValidatorZCGated, writer: anytype) !void {
    const s = self.snapshot();
    try writer.print("\n=== ValidatorZCGated Report (envelope.max_abs={d}) ===\n", .{self.cfg.max_abs_input});
    try writer.print("observed={d} matched={d} validated={d} rejected_envelope={d} fallbacks_from_gate={d} pool_cache={d}\n", .{
        s.observed,
        s.matched,
        s.validated_envelope,
        s.rejected_envelope,
        s.fallbacks_from_gate,
        s.pool_wrap_cache_entries,
    });
    try writer.print("inner: substitutions={d} wraps_attempted={d} wraps_failed_alignment={d} fallbacks={d}\n", .{
        self.inner.substitutions,
        self.inner.wraps_attempted,
        self.inner.wraps_failed_alignment,
        self.inner.fallbacks,
    });
    if (s.validated_envelope > 0 and s.rejected_envelope == 0) {
        try writer.print("✅ MFA RMSNorm substitute fired for {d} tensors with envelope intact\n", .{s.validated_envelope});
    } else if (s.rejected_envelope > 0) {
        try writer.print("⚠️  {d} tensors rejected by envelope (|x|>{d}) — widen envelope or patch MFA\n", .{
            s.rejected_envelope, self.cfg.max_abs_input,
        });
    } else if (s.matched > 0) {
        try writer.print("(envelope admitted all {d} matched but substitute did not fire — check pool alignment)\n", .{s.matched});
    } else {
        try writer.print("(no RMSNorm tensors observed; flag ON but no decode happened)\n", .{});
    }
}

// ============================================================================
// Compile + signature tests
// ============================================================================

test "cbEvalGated signature matches ggml_backend_sched_eval_callback" {
    const sig: *const fn ([*c]c.ggml_tensor, bool, ?*anyopaque) callconv(.c) bool = &cbEvalGated;
    _ = sig;
}

test "ValidatorZCGated.snapshot works on zero-init struct" {
    // We can't `init()` without a Metal device; instead poke the snapshot
    // path on a manually-constructed instance. This covers the Plain-Old-Data
    // parts of the API without requiring a GPU in the test sandbox.
    const Dummy = extern struct { _: u8 = 0 };
    const dummy_inner: validator_zc.ValidatorZC = std.mem.zeroes(validator_zc.ValidatorZC);
    const g: ValidatorZCGated = .{
        .cfg = default_unpatched_envelope,
        .inner = dummy_inner,
        .observed = 7,
        .matched = 5,
        .rejected_envelope = 2,
        .validated_envelope = 3,
        .fallbacks_from_gate = 0,
    };
    const s = g.snapshot();
    try std.testing.expectEqual(@as(u64, 7), s.observed);
    try std.testing.expectEqual(@as(u64, 5), s.matched);
    try std.testing.expectEqual(@as(u64, 2), s.rejected_envelope);
    try std.testing.expectEqual(@as(u64, 3), s.validated_envelope);
    try std.testing.expectEqual(@as(u32, 0), s.pool_wrap_cache_entries);
    _ = Dummy{};
}

test "ValidatorZCGated.admits honors envelope" {
    const dummy_inner: validator_zc.ValidatorZC = std.mem.zeroes(validator_zc.ValidatorZC);
    var g: ValidatorZCGated = .{
        .cfg = default_unpatched_envelope,
        .inner = dummy_inner,
    };
    try std.testing.expect(g.admits(100.0));
    try std.testing.expect(g.admits(255.0));
    try std.testing.expect(!g.admits(256.0));
    try std.testing.expect(!g.admits(1.0e9));
    try std.testing.expect(!g.admits(std.math.nan(f32)));
    try std.testing.expect(!g.admits(std.math.inf(f32)));

    g.cfg = default_patched_envelope;
    try std.testing.expect(g.admits(1.0e6));
    try std.testing.expect(!g.admits(1.0e10));
}

test "ValidatorZCGated cfg tunable post-init" {
    const dummy_inner: validator_zc.ValidatorZC = std.mem.zeroes(validator_zc.ValidatorZC);
    var g: ValidatorZCGated = .{
        .cfg = default_unpatched_envelope,
        .inner = dummy_inner,
    };
    try std.testing.expectEqual(@as(f32, 255.0), g.cfg.max_abs_input);
    g.cfg.max_abs_input = 500.0;
    try std.testing.expect(g.admits(400.0));
    try std.testing.expect(!g.admits(600.0));
}
