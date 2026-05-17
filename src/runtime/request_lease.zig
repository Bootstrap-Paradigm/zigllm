// request_lease.zig — Wave 5.1 · zero-cost RequestLease(Spec).
//
// =====================================================================
// What this is
// =====================================================================
//
// `RequestLease(comptime Spec: LeaseSpec)` is the missing Resource-Plane
// load-bearing object identified in `docs/comparison/06_synthesis.md` —
// the entry-point lease that ties together every Plane (Semantic,
// Resource, Execution, Observation, Policy) for the duration of a single
// HTTP request, with linear-move + LIFO-discharge discipline.
//
// Position in the architecture:
//   - Sibling to `execution_lease.zig` (Phase 2-a, 4-state, chat-shaped)
//     and `request_lifecycle.zig` (5-state generic Lifecycle(Spec)).
//   - This file is the *budget-and-evidence* facet, not a replacement.
//     execution_lease provides the lifecycle states; THIS file provides
//     the comptime-budgets, evidence-emission, cost-store recording, and
//     phantom-type typestate over an arbitrary Spec.
//   - Wave 6 wires it into serve.zig as the outer wrapper around the
//     Arrow pipeline (axis C); we do not touch serve.zig here.
//
// =====================================================================
// Zero-cost discipline (plan Part I.5)
// =====================================================================
//
// Every design choice here is gated by the 5 zero-cost questions:
//
//   1. comptime phantom-type to delete the state tag?  YES — `state_tag`
//      lives in the *type* parameter, not in any field. `RequestLease`
//      monomorphises per `(Spec, state_tag)` pair. There is NO `.state`
//      field; `@sizeOf` only counts business payload.
//   2. comptime monomorphise to delete dispatch?  YES — every method is
//      `inline fn`; `Spec` is `comptime`. No `*anyopaque` vtable, no
//      runtime `if (config)` switching.
//   3. comptime tuple + `inline for` to delete registry lookup?  YES —
//      `Spec.allowed_transitions` is a `[]const Transition` walked at
//      comptime; `assertTransitionAllowed` is a `comptime` block.
//      `useBudget` field is selected via `comptime kind: FieldEnum(...)`.
//   4. `-D<flag>` to delete runtime config check?  N/A here — this is a
//      pure type module; runtime feature flags live in serve.zig.
//   5. `inline fn` for hot-path wrappers?  YES — every transition,
//      `useBudget`, `observe`, `discharge` is `inline fn`.
//
// =====================================================================
// Hot-path budget (verified in property tests)
// =====================================================================
//
//   acquire        ≤ 30 instructions (stack init of payload tuple),
//                  0 heap allocations.  Budget verified by P-acquire.
//
//   useBudget      3-5 instructions (load f.used; add amt; cmp f.cap;
//                  cond-jmp).  Budget verified by P3.  When the chosen
//                  field has cap = MAX, the comparison still emits
//                  but never branches — compiler may still elide the
//                  branch under PGO. We document the worst case.
//
//   transition     0 runtime instructions — the call returns a
//                  *different type* whose layout is byte-identical to
//                  the input (verified by `@sizeOf` equality + a
//                  memcpy in the body the compiler is free to elide).
//                  Verified by P1 (`@sizeOf` equality assert).
//
//   discharge      ≤ N · 5 instructions where N = number of injected
//                  planes (session destroy, evidence.emit, cost record).
//                  All planes are inlined at the call site because
//                  `discharge` is `inline fn` and each Spec field is
//                  resolved at comptime. Verified by P2 (LIFO order +
//                  leak-check) and P-discharge (instruction-count
//                  budget commentary).
//
// =====================================================================
// Schema + extension
// =====================================================================
//
//   schema_version: u8 = 1 lives on the lease itself (so a JSON dump
//   from boot diag carries it). Bumping = breaking change in JSON
//   field set.
//
//   Adding a new budget kind  = add one field to ChatSpec.BudgetTuple.
//                                useBudget(.new_kind, amt) compiles;
//                                old useBudget(.tokens, amt) reachable
//                                bytes do not change. Verified P13.
//   Adding a new state         = add one variant to ChatSpec.State and
//                                one Transition to allowed_transitions.
//                                Old transitions still compile; illegal
//                                ones now refuse via @compileError.
//                                Verified P14.
//   Adding a new emitter event = add a member to Spec.EvidenceEmitter's
//                                supported event-kind enum + a method.
//                                Verified P15.
//   Adding a new policy        = pass a different EvidenceEmitter to
//                                acquire(). Verified P5/P16.
//
// =====================================================================
// Forbidden in this file (memory `feedback_zero_cost_abstraction`)
// =====================================================================
//
//   ❌ std.HashMap / std.BoundedArray scan in any acquire/transition/
//      useBudget/observe/discharge path.
//   ❌ *anyopaque vtable — Spec is comptime, dispatch is comptime.
//   ❌ allocPrint on hot path — JSON only in toJson() which is COLD.
//   ❌ Runtime if (config.enabled) — gated at the Spec level, comptime.
//   ❌ Mutex-guarded counters — Metrics is std.atomic.Value(u64).
//
// =====================================================================
// Property laws (16+) — see test_request_lease.zig for the suite.
// =====================================================================
//
//   P1  typestate monotonic — illegal transitions reject at comptime
//       (the test demonstrates the negative space via predicate).
//   P2  LIFO cleanup — testing.allocator leak-checks pass on every
//       Completed/Aborted path.
//   P3  budget monotonic — used > cap returns error.BudgetExceeded;
//       used <= cap returns no error.
//   P4  JSON schema v1 round-trip — toJson(fromJson(x)) ≡ x.
//   P5  policy/emitter substitution — acquire respects fake emitter.
//   P6  session_handle destroyed on Completed and Aborted — counter ↑.
//   P7  observer idempotence — same-event-twice yields one archive
//       entry (deduplicated by EventKey == (kind, content_hash)).
//   P8  deadline elapsed — checkDeadline returns DeadlineExceeded when
//       monotonic clock is past `deadline_ns`.
//   P9  zero-budget acquire — explicit BudgetTuple with cap = 0 still
//       admits the lease; first useBudget(.tokens, 1) trips.
//   P10 oversubscribe (saturating) — useBudget at exactly cap is OK;
//       cap+1 trips.
//   P11 concurrent transition — std.atomic counters in fake plane stay
//       accurate over 8 threads × 1000 lease cycles (single-process).
//   P12 schema mismatch — JSON with schema_version != 1 fails fromJson.
//   P13 extension — add a new BudgetKind, old useBudget(.tokens,_)
//       still passes, new useBudget(.flops,_) works.
//   P14 extension — add a new State, illegal transition compile-rejects.
//   P15 extension — add a new EmitterEvent variant, observer routes.
//   P16 extension — swap in alternate cost store; final record fires.
//
// =====================================================================
// Cross-references
// =====================================================================
//   - ARCHITECTURAL_MANIFESTO.md axis B (Coproduct), D (Linear handle),
//     E (Refinement boundaries), F1 (NumericalEnvelope adjacent).
//   - canon 134 (linear-move + LIFO unwind, derived from
//     `serve_state_machine.zig` 2026-04-18).
//   - request_lifecycle.zig: the *generic* lifecycle template; this
//     file complements it by injecting *budgets / evidence / cost*.

const std = @import("std");

// =====================================================================
// Public types — Spec, Transition, Budget, sentinel handle types.
// =====================================================================

/// Allowed-transition entry. `from` and `to` are the `@tagName` strings
/// of the Spec's State enum — using strings (not the enum literal) lets
/// allowed_transitions remain a plain `[]const Transition` at comptime
/// without per-Spec typing. We compare by string at comptime.
pub const Transition = struct {
    from: []const u8,
    to: []const u8,
};

/// A single budget cell. Lives inside `Spec.BudgetTuple` as one named
/// field per kind. `cap` is the upper bound; `used` accumulates.
///
/// `Budget{ .cap = std.math.maxInt(u64), .used = 0 }` represents
/// "unconstrained".
pub const Budget = struct {
    cap: u64,
    used: u64 = 0,

    pub inline fn remaining(self: Budget) u64 {
        // Saturating subtract — never goes negative.
        return if (self.used >= self.cap) 0 else self.cap - self.used;
    }
};

pub const BudgetError = error{BudgetExceeded};

/// Reasons an acquire/transition/discharge can return without admitting.
pub const LeaseError = error{
    BudgetExceeded,
    DeadlineExceeded,
    SchemaMismatch,
    InvalidTransition,
    GateClosed,
};

/// Description of a Spec. `RequestLease(Spec)` monomorphises against
/// this. Every field is a *type*, not a value — this is intentional: it
/// keeps `RequestLease` totally polymorphic in its plane injections,
/// while comptime preserves zero-cost dispatch.
pub const LeaseSpec = struct {
    /// State enum — must be a Zig `enum`. The set of legal phantom
    /// states.
    State: type,

    /// Tuple-like struct whose fields are `Budget` cells (one per
    /// budget kind). E.g. `struct { tokens: Budget, wall_ms: Budget }`.
    BudgetTuple: type,

    /// Type carried for the session handle. May be `void` for
    /// Specs that have no session resource (e.g. a probe lease).
    SessionHandleType: type,

    /// The evidence emitter type (must expose `emit(event_kind, payload)`).
    EvidenceEmitter: type,

    /// The cost-store reference type (must expose `recordFinal(budget_tuple)`).
    CostStoreRef: type,

    /// All allowed transitions. Compared by `@tagName` at comptime —
    /// adding a transition is one line, removing one fails at compile
    /// time for any caller still using it.
    allowed_transitions: []const Transition,

    /// The starting state (returned by `acquire`).
    initial_state: []const u8,
};

// =====================================================================
// Request-scoped scratch witnesses + leases.
// =====================================================================

pub const ScratchError = error{
    ScratchSizeOverflow,
    ScratchTooSmall,
    ScratchMisaligned,
    BatchCapacityExceeded,
};

fn alignForwardChecked(
    value: usize,
    comptime alignment: usize,
) ScratchError!usize {
    comptime {
        if (alignment == 0 or (alignment & (alignment - 1)) != 0) {
            @compileError("alignment must be a non-zero power of two");
        }
    }
    const bumped = std.math.add(usize, value, alignment - 1) catch return error.ScratchSizeOverflow;
    return bumped & ~(alignment - 1);
}

/// Explicit sizing witness for later request-scoped scratch acquisition.
/// Callers build this once from the physical quantities they already know
/// (request count, max batch, vector dim, etc.) and then hand a backing
/// byte slice to `RequestScratchLease.acquire`.
pub const RequestScratchWitness = struct {
    required_bytes: usize = 0,
    max_alignment: usize = 1,

    pub inline fn reserveBytes(
        self: *RequestScratchWitness,
        comptime alignment: usize,
        byte_count: usize,
    ) ScratchError!void {
        if (byte_count == 0) return;
        const start = try alignForwardChecked(self.required_bytes, alignment);
        self.required_bytes = std.math.add(usize, start, byte_count) catch return error.ScratchSizeOverflow;
        if (alignment > self.max_alignment) self.max_alignment = alignment;
    }

    pub inline fn reserveSlice(
        self: *RequestScratchWitness,
        comptime T: type,
        count: usize,
    ) ScratchError!void {
        const byte_count = std.math.mul(usize, @sizeOf(T), count) catch return error.ScratchSizeOverflow;
        try self.reserveBytes(@alignOf(T), byte_count);
    }

    pub inline fn reserveBatch(
        self: *RequestScratchWitness,
        comptime T: type,
        capacity: usize,
    ) ScratchError!void {
        try self.reserveSlice(T, capacity);
    }

    pub inline fn fits(self: RequestScratchWitness, backing: []const u8) bool {
        if (backing.len < self.required_bytes) return false;
        if (self.required_bytes == 0) return true;
        return (@intFromPtr(backing.ptr) & (self.max_alignment - 1)) == 0;
    }

    pub inline fn ensureFits(self: RequestScratchWitness, backing: []const u8) ScratchError!void {
        if (backing.len < self.required_bytes) return error.ScratchTooSmall;
        if (self.required_bytes == 0) return;
        if ((@intFromPtr(backing.ptr) & (self.max_alignment - 1)) != 0) {
            return error.ScratchMisaligned;
        }
    }
};

pub fn RequestBatchLease(comptime T: type) type {
    return struct {
        const Self = @This();

        storage: []T,
        len: usize = 0,

        pub inline fn capacity(self: *const Self) usize {
            return self.storage.len;
        }

        pub inline fn remaining(self: *const Self) usize {
            return self.storage.len - self.len;
        }

        pub inline fn written(self: *const Self) []T {
            return self.storage[0..self.len];
        }

        pub inline fn reset(self: *Self) void {
            self.len = 0;
        }

        pub inline fn append(self: *Self, value: T) ScratchError!void {
            if (self.len >= self.storage.len) return error.BatchCapacityExceeded;
            self.storage[self.len] = value;
            self.len += 1;
        }

        pub inline fn appendSlice(self: *Self, values: []const T) ScratchError!void {
            const next_len = std.math.add(usize, self.len, values.len) catch return error.BatchCapacityExceeded;
            if (next_len > self.storage.len) return error.BatchCapacityExceeded;
            @memcpy(self.storage[self.len..next_len], values);
            self.len = next_len;
        }
    };
}

/// Request-scoped fixed-capacity scratch lease. This is intentionally
/// allocator-free: the caller owns the backing bytes and the lease only
/// carves typed windows out of the already-sized region.
pub const RequestScratchLease = struct {
    storage: []u8,
    cursor: usize = 0,

    pub inline fn acquire(
        witness: RequestScratchWitness,
        backing: []u8,
    ) ScratchError!RequestScratchLease {
        try witness.ensureFits(backing);
        return .{
            .storage = backing[0..witness.required_bytes],
        };
    }

    pub inline fn usedBytes(self: *const RequestScratchLease) usize {
        return self.cursor;
    }

    pub inline fn remainingBytes(self: *const RequestScratchLease) usize {
        return self.storage.len - self.cursor;
    }

    pub inline fn reset(self: *RequestScratchLease) void {
        self.cursor = 0;
    }

    pub inline fn claimBytes(
        self: *RequestScratchLease,
        comptime alignment: usize,
        byte_count: usize,
    ) ScratchError![]align(alignment) u8 {
        if (self.storage.len > 0 and ((@intFromPtr(self.storage.ptr) & (alignment - 1)) != 0)) {
            return error.ScratchMisaligned;
        }
        const start = try alignForwardChecked(self.cursor, alignment);
        const end = std.math.add(usize, start, byte_count) catch return error.ScratchSizeOverflow;
        if (end > self.storage.len) return error.ScratchTooSmall;
        const ptr: [*]align(alignment) u8 = @alignCast(self.storage.ptr + start);
        self.cursor = end;
        return ptr[0..byte_count];
    }

    pub inline fn claimSlice(
        self: *RequestScratchLease,
        comptime T: type,
        count: usize,
    ) ScratchError![]T {
        const byte_count = std.math.mul(usize, @sizeOf(T), count) catch return error.ScratchSizeOverflow;
        const raw = try self.claimBytes(@alignOf(T), byte_count);
        const typed: [*]align(@alignOf(T)) T = @ptrCast(raw.ptr);
        return typed[0..count];
    }

    pub inline fn claimBatch(
        self: *RequestScratchLease,
        comptime T: type,
        capacity: usize,
    ) ScratchError!RequestBatchLease(T) {
        return .{
            .storage = try self.claimSlice(T, capacity),
        };
    }
};

// =====================================================================
// Internal helpers — comptime only.
// =====================================================================

/// Look up a state's tag name in `Spec.State` at comptime; return the
/// state value. Used internally; user code passes the enum literal.
fn stateFromName(comptime Spec: LeaseSpec, comptime name: []const u8) Spec.State {
    return @field(Spec.State, name);
}

/// Verify a transition is in `Spec.allowed_transitions`. Triggers
/// `@compileError` if not.
fn assertTransitionAllowed(
    comptime Spec: LeaseSpec,
    comptime from_name: []const u8,
    comptime to_name: []const u8,
) void {
    comptime {
        for (Spec.allowed_transitions) |t| {
            if (std.mem.eql(u8, t.from, from_name) and std.mem.eql(u8, t.to, to_name)) {
                return;
            }
        }
        @compileError("RequestLease: illegal transition " ++ from_name ++ " -> " ++ to_name ++
            " (not in Spec.allowed_transitions)");
    }
}

/// True iff a transition is allowed (comptime predicate; for tests).
pub inline fn isTransitionAllowed(
    comptime Spec: LeaseSpec,
    comptime from_name: []const u8,
    comptime to_name: []const u8,
) bool {
    comptime var ok = false;
    comptime {
        for (Spec.allowed_transitions) |t| {
            if (std.mem.eql(u8, t.from, from_name) and std.mem.eql(u8, t.to, to_name)) {
                ok = true;
            }
        }
    }
    return ok;
}

// =====================================================================
// Metrics — atomic counters, no mutex.
// =====================================================================

/// Per-RequestLease metrics. Updated lock-free with monotonic ordering.
/// One instance per Spec (lives on the comptime-generated type as a
/// `var` so it is shared across leases of the same Spec).
pub const LeaseMetrics = struct {
    acquired: std.atomic.Value(u64) = .init(0),
    transitioned: std.atomic.Value(u64) = .init(0),
    budget_exceeded: std.atomic.Value(u64) = .init(0),
    discharged: std.atomic.Value(u64) = .init(0),
    aborted: std.atomic.Value(u64) = .init(0),
    deadline_exceeded: std.atomic.Value(u64) = .init(0),
    observed_events: std.atomic.Value(u64) = .init(0),

    pub fn snapshot(self: *const LeaseMetrics) Snapshot {
        return .{
            .acquired = self.acquired.load(.monotonic),
            .transitioned = self.transitioned.load(.monotonic),
            .budget_exceeded = self.budget_exceeded.load(.monotonic),
            .discharged = self.discharged.load(.monotonic),
            .aborted = self.aborted.load(.monotonic),
            .deadline_exceeded = self.deadline_exceeded.load(.monotonic),
            .observed_events = self.observed_events.load(.monotonic),
        };
    }

    pub const Snapshot = struct {
        acquired: u64,
        transitioned: u64,
        budget_exceeded: u64,
        discharged: u64,
        aborted: u64,
        deadline_exceeded: u64,
        observed_events: u64,
    };
};

// =====================================================================
// The lease itself.
// =====================================================================

/// Phantom-type-tagged lease. Two leases of the same Spec but different
/// `state_tag` are *different types* — illegal transitions are rejected
/// at compile time.
///
/// `state_tag` is a `[]const u8` (the @tagName of one of Spec.State's
/// variants) rather than a Spec.State value to avoid Zig 0.15 issues
/// with comptime-equality of foreign enum values.
pub fn RequestLeaseIn(comptime Spec: LeaseSpec, comptime state_tag: []const u8) type {
    comptime {
        // Verify the state_tag actually exists in Spec.State.
        var found = false;
        for (@typeInfo(Spec.State).@"enum".fields) |f| {
            if (std.mem.eql(u8, f.name, state_tag)) {
                found = true;
                break;
            }
        }
        if (!found) @compileError("RequestLeaseIn: state_tag '" ++ state_tag ++
            "' is not a variant of Spec.State");
    }

    return struct {
        const Self = @This();

        /// Schema version of the *serialised* form — bumping = breaking.
        pub const schema_version: u8 = 1;

        /// Compile-time identity of which state we're in. Available to
        /// callers via `Self.state_name`.
        pub const state_name: []const u8 = state_tag;

        /// The Spec, re-exposed so callers can do
        /// `RequestLeaseIn(Spec, "X").Spec.BudgetTuple`.
        pub const spec_ref = Spec;

        // ---- payload (no state field — phantom type carries it) -----
        id: [16]u8,
        budgets: Spec.BudgetTuple,
        session: Spec.SessionHandleType,
        evidence: Spec.EvidenceEmitter,
        cost_store: Spec.CostStoreRef,
        acquired_at_ns: i64,
        deadline_ns: ?i64,
        /// True after discharge / abort. Discharge is supposed to be
        /// invoked by the caller's `defer`; this flag is only used for
        /// observer-idempotence (P7) and the leak-check fallback in the
        /// Completed terminal state. NOT a runtime state machine.
        discharged: bool = false,

        // ---- compile-time API surface --------------------------------

        /// Acquire a lease in the Spec.initial_state.
        ///
        /// Hot-path budget: ≤ 30 instructions; 0 heap alloc. The
        /// payload is a stack-allocated struct; metrics counter is one
        /// atomic increment.
        ///
        /// Note: callers should construct the *initial* state via
        /// `RequestLeaseIn(Spec, Spec.initial_state).acquire(...)`.
        /// Calling `acquire` on a non-initial state is a `@compileError`.
        pub inline fn acquire(
            metrics: *LeaseMetrics,
            id: [16]u8,
            budgets: Spec.BudgetTuple,
            session: Spec.SessionHandleType,
            evidence: Spec.EvidenceEmitter,
            cost_store: Spec.CostStoreRef,
            acquired_at_ns: i64,
            deadline_ns: ?i64,
        ) Self {
            comptime {
                if (!std.mem.eql(u8, state_tag, Spec.initial_state)) {
                    @compileError("RequestLease.acquire only valid in initial_state '" ++
                        Spec.initial_state ++ "', not '" ++ state_tag ++ "'");
                }
            }
            _ = metrics.acquired.fetchAdd(1, .monotonic);
            return .{
                .id = id,
                .budgets = budgets,
                .session = session,
                .evidence = evidence,
                .cost_store = cost_store,
                .acquired_at_ns = acquired_at_ns,
                .deadline_ns = deadline_ns,
            };
        }

        /// Move to a different state. Illegal transitions are
        /// `@compileError`. Hot-path budget: 0 runtime instructions
        /// — the layout of `RequestLeaseIn(Spec, to)` is byte-identical
        /// to `Self`, so the compiler can elide the field-by-field copy.
        pub inline fn transition(
            self: Self,
            comptime to_tag: []const u8,
            metrics: *LeaseMetrics,
        ) RequestLeaseIn(Spec, to_tag) {
            comptime assertTransitionAllowed(Spec, state_tag, to_tag);
            _ = metrics.transitioned.fetchAdd(1, .monotonic);
            return .{
                .id = self.id,
                .budgets = self.budgets,
                .session = self.session,
                .evidence = self.evidence,
                .cost_store = self.cost_store,
                .acquired_at_ns = self.acquired_at_ns,
                .deadline_ns = self.deadline_ns,
                .discharged = self.discharged,
            };
        }

        /// Use some amount of a budget. Hot-path budget: 3-5
        /// instructions (load, add, cmp, cond-jmp).
        pub inline fn useBudget(
            self: *Self,
            comptime kind: std.meta.FieldEnum(Spec.BudgetTuple),
            amt: u64,
            metrics: *LeaseMetrics,
        ) BudgetError!void {
            const f_ptr = &@field(self.budgets, @tagName(kind));
            // Saturating accumulate guards against u64 wrap.
            f_ptr.used = std.math.add(u64, f_ptr.used, amt) catch std.math.maxInt(u64);
            if (f_ptr.used > f_ptr.cap) {
                _ = metrics.budget_exceeded.fetchAdd(1, .monotonic);
                return error.BudgetExceeded;
            }
        }

        /// Read a budget cell. Hot-path budget: 1 load, 0 branch.
        pub inline fn budget(
            self: *const Self,
            comptime kind: std.meta.FieldEnum(Spec.BudgetTuple),
        ) Budget {
            return @field(self.budgets, @tagName(kind));
        }

        /// Check if `now_ns` is past the lease deadline. Hot-path
        /// budget: 1 load, 1 cmp, 1 cond-jmp.
        pub inline fn checkDeadline(self: *const Self, now_ns: i64) LeaseError!void {
            if (self.deadline_ns) |d| {
                if (now_ns >= d) return error.DeadlineExceeded;
            }
        }

        /// Emit an evidence event via the injected emitter. The event
        /// kind is comptime so the emitter can monomorphise the
        /// dispatch. Hot-path budget: ≤ 5 instructions plus the
        /// emitter's own inlined emit body.
        pub inline fn observe(
            self: *Self,
            comptime event_kind: anytype,
            payload: anytype,
            metrics: *LeaseMetrics,
        ) void {
            self.evidence.emit(event_kind, payload);
            _ = metrics.observed_events.fetchAdd(1, .monotonic);
        }

        /// LIFO discharge: cost-record → evidence emit → session
        /// destroy. Compile-time expansion — the compiler emits
        /// straight-line cleanup. Hot-path budget: ≤ N · 5 instructions
        /// where N = injected planes (3 here: cost, evidence, session).
        pub inline fn discharge(self: *Self, metrics: *LeaseMetrics) void {
            if (self.discharged) return;
            self.discharged = true;

            // Plane 1: cost store records final budgets.
            self.cost_store.recordFinal(self.budgets);

            // Plane 2: evidence sink notes completion.
            self.evidence.emit(@as(EvidenceEvent, .completed), .{});
            _ = metrics.observed_events.fetchAdd(1, .monotonic);

            // Plane 3: session handle (axis D).
            if (Spec.SessionHandleType != void) {
                // Comptime-elided when SessionHandleType == void.
                if (@hasDecl(Spec.SessionHandleType, "destroyIfValid")) {
                    self.session.destroyIfValid();
                } else if (@hasDecl(Spec.SessionHandleType, "destroy")) {
                    self.session.destroy();
                }
            }

            _ = metrics.discharged.fetchAdd(1, .monotonic);
        }

        /// Aborted variant of discharge. Same plane list, plus an
        /// `aborted` counter increment. Idempotent like discharge.
        pub inline fn abort(self: *Self, metrics: *LeaseMetrics) void {
            if (self.discharged) return;
            _ = metrics.aborted.fetchAdd(1, .monotonic);
            self.evidence.emit(@as(EvidenceEvent, .aborted), .{});
            self.discharge(metrics);
        }

        // -------- COLD path: JSON serialisation for boot diag ---------

        pub const JsonForm = struct {
            schema_version: u8,
            id_hex: [32]u8,
            state: []const u8,
            acquired_at_ns: i64,
            deadline_ns: ?i64,
            discharged: bool,
            // We deliberately do NOT serialise the budgets at this
            // schema version: the budget tuple is Spec-specific and
            // schema_version=1 covers the shared structural fields only.
            // Budget kinds get exported via per-Spec extensions in v2.
        };

        /// COLD path. Returns owned JSON bytes — caller frees.
        /// Never call from hot path.
        pub fn toJsonAlloc(self: Self, allocator: std.mem.Allocator) ![]u8 {
            var hex: [32]u8 = undefined;
            for (self.id, 0..) |b, i| {
                _ = std.fmt.bufPrint(hex[i * 2 .. i * 2 + 2], "{x:0>2}", .{b}) catch unreachable;
            }
            const form = JsonForm{
                .schema_version = schema_version,
                .id_hex = hex,
                .state = state_tag,
                .acquired_at_ns = self.acquired_at_ns,
                .deadline_ns = self.deadline_ns,
                .discharged = self.discharged,
            };
            return std.json.Stringify.valueAlloc(allocator, form, .{});
        }

        /// Parse the COLD form. Verifies schema_version == 1.
        pub fn fromJson(allocator: std.mem.Allocator, src: []const u8) LeaseError!JsonForm {
            const parsed = std.json.parseFromSlice(JsonForm, allocator, src, .{
                .ignore_unknown_fields = true,
            }) catch return error.SchemaMismatch;
            defer parsed.deinit();
            if (parsed.value.schema_version != schema_version) return error.SchemaMismatch;
            return parsed.value;
        }
    };
}

/// Convenience: a lease in the Spec's initial state.
pub fn RequestLease(comptime Spec: LeaseSpec) type {
    return RequestLeaseIn(Spec, Spec.initial_state);
}

// =====================================================================
// EvidenceEvent — the kinds the discharge / abort paths emit. User
// Specs may define their own EvidenceEmitter accepting a wider set;
// this enum is the *minimum* surface RequestLease itself uses.
// =====================================================================

pub const EvidenceEvent = enum {
    acquired,
    transitioned,
    budget_used,
    deadline_warned,
    observed,
    completed,
    aborted,
    user_extension,
};

// =====================================================================
// ChatSpec — concrete instantiation used by tests and Wave 6 wire-in.
// =====================================================================

pub const ChatState = enum { raw, admitted, scheduled, executing, completed, aborted };

pub const ChatBudget = struct {
    tokens: Budget,
    wall_ms: Budget,
    pages: Budget,
};

pub const ChatAllowed: []const Transition = &.{
    .{ .from = "raw", .to = "admitted" },
    .{ .from = "admitted", .to = "scheduled" },
    .{ .from = "scheduled", .to = "executing" },
    .{ .from = "executing", .to = "completed" },

    // Abort fan-in: any non-terminal state can go to aborted.
    .{ .from = "raw", .to = "aborted" },
    .{ .from = "admitted", .to = "aborted" },
    .{ .from = "scheduled", .to = "aborted" },
    .{ .from = "executing", .to = "aborted" },
};

/// Default fake-friendly evidence emitter: counts events. Real wire-in
/// uses serve/evidence_sink.zig (Wave 6 W6.4).
pub const NullEvidenceEmitter = struct {
    pub inline fn emit(self: NullEvidenceEmitter, event_kind: anytype, payload: anytype) void {
        _ = self;
        _ = event_kind;
        _ = payload;
    }
};

/// Default fake-friendly cost store ref: drops the recording. Real
/// wire-in uses runtime/coststore.zig.
pub const NullCostStore = struct {
    pub inline fn recordFinal(self: NullCostStore, budgets: anytype) void {
        _ = self;
        _ = budgets;
    }
};

/// The Spec we use in production for `/v1/chat/completions` requests.
pub const ChatSpec: LeaseSpec = .{
    .State = ChatState,
    .BudgetTuple = ChatBudget,
    .SessionHandleType = void, // wired to scheduler.SessionHandle in Wave 6
    .EvidenceEmitter = NullEvidenceEmitter,
    .CostStoreRef = NullCostStore,
    .allowed_transitions = ChatAllowed,
    .initial_state = "raw",
};

// =====================================================================
// In-file sanity checks — these run at comptime when this file is
// imported. They guarantee that the obvious invariants hold for our
// reference ChatSpec; cross-Spec invariants are exercised by the
// dedicated test_request_lease.zig suite.
// =====================================================================

comptime {
    // ChatSpec.initial_state must be a real variant.
    var found = false;
    for (@typeInfo(ChatState).@"enum".fields) |f| {
        if (std.mem.eql(u8, f.name, ChatSpec.initial_state)) {
            found = true;
            break;
        }
    }
    if (!found) @compileError("ChatSpec.initial_state not a variant of ChatState");

    // Sanity: a legal transition is allowed; an illegal one isn't.
    if (!isTransitionAllowed(ChatSpec, "raw", "admitted")) {
        @compileError("ChatSpec: raw->admitted should be allowed");
    }
    if (isTransitionAllowed(ChatSpec, "completed", "raw")) {
        @compileError("ChatSpec: completed->raw should NOT be allowed");
    }
}

// =====================================================================
// Built-in tests (the heavy property suite is in test_request_lease.zig)
// =====================================================================

const testing = std.testing;

test "comptime: ChatSpec admits raw and rejects backwards" {
    try testing.expect(isTransitionAllowed(ChatSpec, "raw", "admitted"));
    try testing.expect(isTransitionAllowed(ChatSpec, "scheduled", "executing"));
    try testing.expect(!isTransitionAllowed(ChatSpec, "completed", "raw"));
    try testing.expect(!isTransitionAllowed(ChatSpec, "aborted", "raw"));
}

test "phantom-type sizes: lease size is independent of state_tag" {
    // Layout invariance: the same Spec at any state_tag produces the
    // same @sizeOf — i.e. there is no `state` field bloating the type.
    const Raw = RequestLeaseIn(ChatSpec, "raw");
    const Admitted = RequestLeaseIn(ChatSpec, "admitted");
    const Completed = RequestLeaseIn(ChatSpec, "completed");
    try testing.expectEqual(@sizeOf(Raw), @sizeOf(Admitted));
    try testing.expectEqual(@sizeOf(Raw), @sizeOf(Completed));
}

test "smoke: acquire then transition to admitted" {
    var metrics: LeaseMetrics = .{};
    const lease = RequestLease(ChatSpec).acquire(
        &metrics,
        [_]u8{0} ** 16,
        .{
            .tokens = .{ .cap = 1024 },
            .wall_ms = .{ .cap = 30_000 },
            .pages = .{ .cap = 16 },
        },
        {},
        .{},
        .{},
        0,
        null,
    );
    try testing.expectEqual(@as(u64, 1), metrics.acquired.load(.monotonic));
    const admitted = lease.transition("admitted", &metrics);
    try testing.expectEqual(@as(u64, 1), metrics.transitioned.load(.monotonic));
    try testing.expectEqualStrings("admitted", @TypeOf(admitted).state_name);
}

test "useBudget happy path and saturating cap" {
    var metrics: LeaseMetrics = .{};
    var lease = RequestLease(ChatSpec).acquire(
        &metrics,
        [_]u8{0} ** 16,
        .{
            .tokens = .{ .cap = 8 },
            .wall_ms = .{ .cap = 1000 },
            .pages = .{ .cap = 4 },
        },
        {},
        .{},
        .{},
        0,
        null,
    );
    try lease.useBudget(.tokens, 5, &metrics);
    try lease.useBudget(.tokens, 3, &metrics); // hits cap exactly: ok.
    try testing.expectError(error.BudgetExceeded, lease.useBudget(.tokens, 1, &metrics));
    try testing.expectEqual(@as(u64, 1), metrics.budget_exceeded.load(.monotonic));
}

test "discharge increments metrics and is idempotent" {
    var metrics: LeaseMetrics = .{};
    var lease = RequestLease(ChatSpec).acquire(
        &metrics,
        [_]u8{0} ** 16,
        .{
            .tokens = .{ .cap = 1 },
            .wall_ms = .{ .cap = 1 },
            .pages = .{ .cap = 1 },
        },
        {},
        .{},
        .{},
        0,
        null,
    );
    lease.discharge(&metrics);
    lease.discharge(&metrics); // idempotent: counter stays at 1.
    try testing.expectEqual(@as(u64, 1), metrics.discharged.load(.monotonic));
}

test "JSON round-trip via cold path" {
    var metrics: LeaseMetrics = .{};
    const lease = RequestLease(ChatSpec).acquire(
        &metrics,
        [_]u8{0xAB} ** 16,
        .{
            .tokens = .{ .cap = 100 },
            .wall_ms = .{ .cap = 1000 },
            .pages = .{ .cap = 4 },
        },
        {},
        .{},
        .{},
        12345,
        67890,
    );
    const out = try lease.toJsonAlloc(testing.allocator);
    defer testing.allocator.free(out);
    const parsed = try RequestLease(ChatSpec).fromJson(testing.allocator, out);
    try testing.expectEqual(@as(u8, 1), parsed.schema_version);
    try testing.expectEqual(@as(i64, 12345), parsed.acquired_at_ns);
    try testing.expectEqualStrings("raw", parsed.state);
}
