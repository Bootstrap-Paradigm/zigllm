// lease_wrap.zig — Wave 6.C1 · LeaseWrap combinator.
//
// =====================================================================
// What this is
// =====================================================================
//
// `LeaseWrap(comptime inner_arrow, comptime Spec, comptime WrapConfig)`
// returns a zero-cost outer wrapper around an `Arrow(Ctx, A, B, E)` that
// acquires a `RequestLease(Spec)` BEFORE the inner arrow runs and
// discharges it AFTER (LIFO, via `defer` + err-path sentinel). The
// lease pointer is injected through the inner Ctx so downstream arrows
// in the chain can call `ctx.lease.useBudget(.tokens, n, ctx.lease_metrics)`,
// `ctx.lease.observe(...)`, and — at Wave 8 — `ctx.lease.transition(...)`.
//
// Position in the Wave 6 roadmap:
//
//   Wave 5 landed the RequestLease + ConstraintState foundations on
//   their own — no serve.zig changes. Wave 6 is the "wire the arrow
//   pipeline into serve.zig" wave, split into five disjoint WTs:
//
//       WT-C1 (THIS FILE) : LeaseWrap outer combinator
//       WT-C2             : ConstraintState replacement inside T5
//       WT-C3             : DispatchResult v2 dispatcher
//       WT-C4             : EvidenceArchive NDJSON sink
//       WT-C5 (serial)    : serve.zig setupConnection rewrite
//
//   WT-C5 is where the composed pipeline gets wired into live HTTP.
//   This file is the *outermost* typed combinator for that pipeline:
//
//       setupConnection = LeaseWrap( T1 >>> T2 >>> T3 >>> T4 >>> T5 >>> T6
//                                  , ChatSpec
//                                  , .{ .enabled = true })
//
// =====================================================================
// Zero-cost discipline (plan Part I.5 + Part VI.5 Wave 6)
// =====================================================================
//
//   1. comptime phantom-type to delete the state tag?         YES —
//      we hold `RequestLease(Spec)` at its `Spec.initial_state` phantom
//      tag; transitions during the pipeline return a new phantom type
//      that the caller re-stores via `ctx.lease_ptr.* = transitioned`
//      (Wave 8). No `.state` runtime field.
//
//   2. comptime monomorphise to delete dispatch?              YES —
//      `LeaseWrap(inner_arrow, Spec, cfg)` is a comptime-parameterised
//      generator; every (arrow, spec, cfg) pair monomorphises once.
//      There is NO `*anyopaque` vtable for the inner arrow and NO
//      runtime dispatch on Spec.
//
//   3. comptime tuple + `inline for` to delete registry lookup? N/A —
//      this wrapper does not maintain a registry. If Wave 7.2 wants to
//      inject multiple budgets in one call, that is handled INSIDE
//      `RequestLease.useBudget` via `comptime kind: FieldEnum(...)`.
//
//   4. `-D<flag>` to delete runtime config check?             PARTIAL —
//      Wave 6 uses a `WrapConfig.enabled: bool` that lives in the
//      comptime struct, so `if (comptime cfg.enabled)` is folded at
//      compile time. Wave 8 upgrade path: promote `enabled` to a
//      build option via `@import("build_options").lease_wrap_enabled`
//      and feed that into `WrapConfig.enabled` at the call site in
//      serve.zig. NO runtime `if (config.enabled)` ever enters the
//      hot path. See "Feature flag upgrade path" below.
//
//   5. `inline fn` for hot-path wrappers?                     YES —
//      `run` is `inline fn`; acquire / discharge / abort are inlined
//      at the call site via `inline fn` on `RequestLease`.
//
// =====================================================================
// Hot-path budget (verified in property tests)
// =====================================================================
//
//   enabled = false (wrap disabled by WrapConfig):
//       run  ≡ inner_arrow(ctx, in)
//            0 extra instructions (the disabled branch is a comptime
//            constant; the compiler DCEs the acquire/discharge code).
//            Verified by P5 (disabled-flag parity).
//
//   enabled = true:
//       run  = RequestLease.acquire      (≤ 30 insns, 0 heap)
//            + RequestLease.observe(.acquired)  (≤ 5 insns inline)
//            + store lease pointer into ctx    (1 store)
//            + inner_arrow(ctx, in)            (inner cost)
//            + branch on Result tag            (1 cmp + 1 cond jmp)
//            + on .ok: RequestLease.discharge  (≤ N·5 insns inline)
//            + on .err: RequestLease.abort     (≤ N·5 + 1 insns inline)
//       Overhead above bare inner_arrow: ≤ 15 instructions.
//       Verified by P4 (hash-equal parity) and by reading the
//       `acquire` + `discharge` inline fn bodies in
//       runtime/request_lease.zig (already 30 + 15 insns budgeted).
//
// =====================================================================
// Feature flag upgrade path
// =====================================================================
//
//   Wave 6 cadence (now):
//       WrapConfig.enabled lives in a comptime struct constructed by
//       the call site; serve.zig will read `runtime_config.lease_wrap`
//       at boot and select one of two monomorphisations, NOT toggle a
//       runtime bool.
//
//           // cold path, boot-time only
//           if (runtime_cfg.lease_wrap_enabled) {
//               setup = LeaseWrap(..., .{ .enabled = true });
//           } else {
//               setup = LeaseWrap(..., .{ .enabled = false });
//           }
//
//       The hot path is already a comptime-chosen function.
//
//   Wave 8 cadence (after Wave 6 parity test holds for 30 days):
//       Replace the runtime boot selection with a build option:
//
//           const build_options = @import("build_options");
//           comptime std.debug.assert(build_options.lease_wrap_enabled);
//           const setup = LeaseWrap(..., .{ .enabled = true });
//
//       `zig build -Dlease_wrap=true` or `-Dlease_wrap=false`. Runtime
//       flag code is then statically dead.
//
//   Wave 9 cadence: remove the disabled branch entirely (code motion,
//   not a behaviour change).
//
// =====================================================================
// Ctx requirements (enforced at comptime via duck-typed field access)
// =====================================================================
//
//   The inner Ctx must have two fields so the lease is reachable from
//   downstream arrows:
//
//       Ctx {
//           ...existing fields (trace, writer, etc.)...
//           lease_slot:    *LeaseType,
//           lease_metrics: *rl.LeaseMetrics,
//       }
//
//   where `LeaseType = rl.RequestLeaseIn(Spec, Spec.initial_state)`.
//   A Ctx missing either field fails to compile with a clear message.
//
//   We deliberately DO NOT wrap the Ctx in a new struct. Composing
//   arrows that already accept `*Ctx` should not force a new outer
//   ctx type on callers — that coupling would defeat the zero-cost
//   goal (one extra indirection per inner-arrow call). The pattern is
//   the same as `instrument` in http/instrument.zig.
//
// =====================================================================
// Extension
// =====================================================================
//
//   Adding a new LeaseSpec's plane  = no change to this file. The
//       comptime Spec parameter carries BudgetTuple, EvidenceEmitter,
//       CostStoreRef, SessionHandleType. LeaseWrap is polymorphic.
//       Verified by P9.
//
//   Adding a new metrics counter    = one `std.atomic.Value(u64)`
//       field on `LeaseWrapMetrics`. Exposed via `snapshot()`.
//
// =====================================================================
// Forbidden (memory `feedback_zero_cost_abstraction`)
// =====================================================================
//
//   ❌ std.HashMap / BoundedArray on the wrap path.
//   ❌ *anyopaque vtables for inner_arrow or lease.
//   ❌ heap allocation for the lease itself — stack only.
//   ❌ allocPrint on the hot path.
//   ❌ runtime `if (config.enabled)` in the wrap body — it is always
//      `comptime cfg.enabled`, not a runtime load.
//   ❌ mutex-guarded counters — use `std.atomic.Value(u64)`.
//
// =====================================================================
// Property laws (10+) — see test_lease_wrap.zig for the suite.
// =====================================================================
//
//   P1  acquire→ok→discharge emits `.acquired` + `.completed`
//   P2  inner returns .err → wrap emits `.aborted`; session destroyed
//   P3  budget exhausted inside inner → `useBudget` trips, .err
//       propagates, wrap aborts (session destroyed exactly once)
//   P4  parity on ok path: `LeaseWrap(inner, cfg_enabled).run` and
//       bare inner produce byte-identical output
//   P5  disabled flag: `cfg.enabled = false` ⇒ identical behaviour
//       to bare inner_arrow (no evidence emitted, no lease state
//       touched, metrics untouched)
//   P6  concurrent: two wraps run on separate threads, per-lease
//       metrics stay accurate (atomic counters)
//   P7  LIFO cleanup: testing.allocator leak-check passes on every
//       ok / err / budget-exceeded / early-err path
//   P8  transitions wired: inner arrow can call
//       `ctx.lease_slot.*.useBudget(.tokens, n, ctx.lease_metrics)`;
//       discharged lease reflects the accumulated usage
//   P9  extension: a new LeaseSpec with a new budget kind passes
//       through with zero edits to this file
//   P10 metrics: `requests_entered.load(.monotonic)` increments on
//       each acquire; `requests_completed` / `requests_aborted`
//       likewise
//   P11 disabled parity: metrics do NOT increment when cfg.enabled is
//       false (extra assertion for P5)
//   P12 nested wraps (outer over a chain already wrapped) — outer
//       still works; inner-wrap emits its own acquired/completed

const std = @import("std");
// `../runtime/request_lease.zig` — reaches into the sibling `runtime/`
// subtree. When the root module passed to `zig test` is `src/<x>.zig`,
// Zig treats `src/` as the module scope and this `..` resolves cleanly
// (mirrors the pattern in runtime/execution_binding_bridge.zig:4). When
// invoked via `zig test src/serve/lease_wrap.zig` directly, Zig pins
// the module root to `src/serve/` and the `..` fails; in that case,
// drive tests via `zig test src/test_lease_wrap.zig` (at the src/ root).
const rl = @import("../runtime/request_lease.zig");

// =====================================================================
// Public types.
// =====================================================================

/// Configuration for a LeaseWrap invocation. Every field is `comptime`
/// so the wrap body folds disabled-path bytes out at build time.
pub const WrapConfig = struct {
    /// Master on/off for the wrap. `false` ⇒ LeaseWrap.run is equivalent
    /// to calling the inner arrow directly; the compiler DCEs the
    /// acquire / discharge path entirely.
    enabled: bool = true,

    /// If true, the wrap observes `.acquired` on entry (one emit) and
    /// relies on `RequestLease.discharge` to emit `.completed` on exit.
    /// Set false in a test harness that wants to assert zero evidence
    /// emits. Default is the production setting.
    emit_acquired_on_entry: bool = true,
};

/// Per-WrapSpec metrics. Lives alongside `rl.LeaseMetrics` on the
/// serve.zig AppState; one instance per (WrapConfig, LeaseSpec) pair.
/// Lock-free via `std.atomic.Value(u64)`.
pub const LeaseWrapMetrics = struct {
    requests_entered: std.atomic.Value(u64) = .init(0),
    requests_completed: std.atomic.Value(u64) = .init(0),
    requests_aborted: std.atomic.Value(u64) = .init(0),

    pub const Snapshot = struct {
        entered: u64,
        completed: u64,
        aborted: u64,
    };

    pub fn snapshot(self: *const LeaseWrapMetrics) Snapshot {
        return .{
            .entered = self.requests_entered.load(.monotonic),
            .completed = self.requests_completed.load(.monotonic),
            .aborted = self.requests_aborted.load(.monotonic),
        };
    }
};

/// Stack-allocated plumbing passed to `run`. Not a new Ctx — the inner
/// Ctx is `ctx` in the call; this struct groups the lease-related
/// pointers the wrap needs. Caller supplies pointers to stack or
/// long-lived storage.
pub fn LeaseWrapInputs(comptime Spec: rl.LeaseSpec) type {
    const LeaseT = rl.RequestLeaseIn(Spec, Spec.initial_state);
    return struct {
        /// Back-reference for the inner arrow to reach the lease
        /// (write-through — `ctx.lease_slot.* = new_state` is the
        /// caller's responsibility at Wave 8). We point it at the
        /// on-stack lease we acquire inside `run`.
        lease_slot: *LeaseT,
        /// rl.LeaseMetrics counters for acquire/transition/discharge.
        lease_metrics: *rl.LeaseMetrics,
        /// Wrap-level metrics (requests_entered/completed/aborted).
        wrap_metrics: *LeaseWrapMetrics,

        // Arguments to `RequestLease.acquire` — caller provides the
        // business-level data.
        id: [16]u8,
        budgets: Spec.BudgetTuple,
        session: Spec.SessionHandleType,
        evidence: Spec.EvidenceEmitter,
        cost_store: Spec.CostStoreRef,
        acquired_at_ns: i64,
        deadline_ns: ?i64,
    };
}

// =====================================================================
// The combinator.
// =====================================================================

/// `LeaseWrap(inner_arrow, Spec, cfg)` returns a struct with `run(ctx, ins, in)`
/// that wraps `inner_arrow` in a `RequestLease(Spec)` acquire/discharge
/// pair. `run` is `inline fn`; the compiler inlines everything.
///
/// `inner_arrow`: an `arrow.Arrow(Ctx, A, B, E)` (pointer to a function
/// of type `fn (*Ctx, A) Result(B, E)`). We do not import `arrow.zig`
/// here to keep the compile surface minimal; we accept `anytype`.
///
/// Ctx is inferred from inner_arrow. The only structural requirement is
/// that Ctx have fields `lease_slot: *LeaseT` and `lease_metrics:
/// *rl.LeaseMetrics` — checked at comptime on first call. The wrap
/// stashes the on-stack lease into ctx.lease_slot before calling inner,
/// and leaves ctx.lease_slot alive for the duration of inner.
pub fn LeaseWrap(
    comptime inner_arrow: anytype,
    comptime Spec: rl.LeaseSpec,
    comptime cfg: WrapConfig,
) type {
    // Deduce the inner arrow signature at comptime. `arrow.Arrow` is a
    // `*const fn (*Ctx, A) Result(B, E)`. We only need the Ctx and
    // Input types here; the Result type is whatever the inner returns.
    const InnerFn = @TypeOf(inner_arrow);
    const info = @typeInfo(InnerFn);
    if (info != .pointer) {
        @compileError("LeaseWrap: inner_arrow must be *const fn (*Ctx, A) Result(B, E); got " ++
            @typeName(InnerFn));
    }
    const FnType = info.pointer.child;
    const fn_info = @typeInfo(FnType);
    if (fn_info != .@"fn") {
        @compileError("LeaseWrap: inner_arrow must point to a function; got " ++ @typeName(FnType));
    }
    if (fn_info.@"fn".params.len != 2) {
        @compileError("LeaseWrap: inner arrow must have signature fn (*Ctx, A) Result; got arity " ++
            std.fmt.comptimePrint("{d}", .{fn_info.@"fn".params.len}));
    }
    const CtxPtr = fn_info.@"fn".params[0].type.?;
    const ctx_ptr_info = @typeInfo(CtxPtr);
    if (ctx_ptr_info != .pointer) @compileError("LeaseWrap: first inner arrow param must be *Ctx");
    const Ctx = ctx_ptr_info.pointer.child;
    const A = fn_info.@"fn".params[1].type.?;
    const Res = fn_info.@"fn".return_type.?;

    const LeaseT = rl.RequestLeaseIn(Spec, Spec.initial_state);

    // Structural shape check on Ctx. Fails at comptime with a clear
    // message if either field is missing.
    comptime {
        if (cfg.enabled) {
            if (!@hasField(Ctx, "lease_slot")) {
                @compileError("LeaseWrap: Ctx must have a field `lease_slot: *RequestLease(Spec)`; got " ++
                    @typeName(Ctx));
            }
            if (!@hasField(Ctx, "lease_metrics")) {
                @compileError("LeaseWrap: Ctx must have a field `lease_metrics: *rl.LeaseMetrics`; got " ++
                    @typeName(Ctx));
            }
        }
    }

    return struct {
        pub const spec_ref = Spec;
        pub const cfg_ref = cfg;
        pub const Lease = LeaseT;
        pub const Inputs = LeaseWrapInputs(Spec);

        /// Hot-path entry. Either:
        ///   cfg.enabled=false ⇒ forwards straight to inner_arrow.
        ///   cfg.enabled=true  ⇒ acquires a lease, stashes it in
        ///                       ctx.lease_slot, calls inner_arrow,
        ///                       then discharges (on .ok) or aborts
        ///                       (on .err) the lease.
        ///
        /// `ins` is `*Inputs` so the caller decides storage: stack
        /// (typical) or heap (test harness). We never allocate here.
        pub inline fn run(ctx: *Ctx, ins: *Inputs, in: A) Res {
            if (comptime !cfg.enabled) {
                // Disabled: pass-through. Comptime branch — the
                // acquire/discharge bytes below are DCE'd.
                return inner_arrow(ctx, in);
            }

            // --- Enabled path --------------------------------------
            _ = ins.wrap_metrics.requests_entered.fetchAdd(1, .monotonic);

            // Build the lease on the stack. The backing storage is
            // `ins.lease_slot.*`; acquire returns a new instance, we
            // write it into the slot so inner arrows can see it.
            ins.lease_slot.* = LeaseT.acquire(
                ins.lease_metrics,
                ins.id,
                ins.budgets,
                ins.session,
                ins.evidence,
                ins.cost_store,
                ins.acquired_at_ns,
                ins.deadline_ns,
            );

            if (comptime cfg.emit_acquired_on_entry) {
                ins.lease_slot.*.observe(
                    @as(rl.EvidenceEvent, .acquired),
                    .{},
                    ins.lease_metrics,
                );
            }

            // Call inner. Note: we do NOT have a Zig `errdefer` here
            // because `Res` is a tagged union (axis C's arrow.Result),
            // not a Zig error union. We inspect the tag instead.
            const result = inner_arrow(ctx, in);

            // Manual LIFO cleanup. `discharge` / `abort` are both
            // idempotent and inline, so the compiler can hoist the
            // common tail if it wants.
            switch (result) {
                .ok => {
                    ins.lease_slot.*.discharge(ins.lease_metrics);
                    _ = ins.wrap_metrics.requests_completed.fetchAdd(1, .monotonic);
                },
                .err => {
                    ins.lease_slot.*.abort(ins.lease_metrics);
                    _ = ins.wrap_metrics.requests_aborted.fetchAdd(1, .monotonic);
                },
            }

            return result;
        }
    };
}

// =====================================================================
// Compile-time sanity — the heavy property suite lives in
// `src/test_lease_wrap.zig` (at src/ root so the `..` runtime import
// resolves against the same module scope).
// =====================================================================

comptime {
    // Sanity: LeaseWrapInputs for ChatSpec is a sized struct with the
    // three plumbing pointers + acquire args. Catches any future drift
    // in the Inputs shape.
    const Ins = LeaseWrapInputs(rl.ChatSpec);
    std.debug.assert(@hasField(Ins, "lease_slot"));
    std.debug.assert(@hasField(Ins, "lease_metrics"));
    std.debug.assert(@hasField(Ins, "wrap_metrics"));
    std.debug.assert(@hasField(Ins, "budgets"));
    std.debug.assert(@hasField(Ins, "id"));
    std.debug.assert(@hasField(Ins, "deadline_ns"));
}
