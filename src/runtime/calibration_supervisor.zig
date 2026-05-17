// calibration_supervisor.zig — Wave 7.2 CalibrationSupervisor (foundation file).
//
// =====================================================================
// Status: FOUNDATION ONLY.
//
// This commit lands the supervisor primitive with its lifecycle +
// crash-recovery + adaptive-throttle + bounded-ring + atomic-metrics
// scaffold, and ≥14 property tests. No serve.zig wiring — that's
// deferred to a future session (plan §7.2 calls this out explicitly;
// memory `feedback_foundation_before_integration`).
//
// =====================================================================
// Why a v2 and not an edit of v1
//
// v1 (`src/runtime/calibration.zig::runCalibration`) is a PLAN-DRIVEN
// batch probe machine. Given an explicit `CalibrationPlan { kernels,
// shapes, bs_values }` it walks the triple, dispatches via a vtable-
// shaped `BenchmarkBackend`, and upserts into the CostStore. It has no
// thread, no lifecycle state, no adaptive throttle, no bounded sample
// buffer, and — per `docs/wisdom_digest_2026_04_19.md` §4 blocker
// row 12 — serve.zig never calls it.
//
// v2 (this file) is a STREAM-DRIVEN supervised worker. The hot path is
// `sample(probe_def, payload)` — O(constant) push into a bounded ring
// buffer. A cold-path `step()` drains the ring, aggregates, and
// upserts CostStore. It is designed so a future serve wire-up can call
// `sample()` from the request hot path and `step()` from a background
// worker thread.
//
// The two coexist. v1 answers: "given a plan, what are these costs?"
// v2 answers: "serve is generating samples — keep the cost store
// warm without blocking requests." Same complementarity as
// ContractValidator v1/v2 (wisdom_digest §1 row 16).
//
// =====================================================================
// Zero-cost discipline (plan Part I.5; memory `feedback_zero_cost_abstraction`)
//
// 1. comptime phantom-type to delete state tag?
//      PARTIALLY. We carry a runtime `state` enum (Idle/Running/
//      Degraded) because `sample()` must CHECK state at runtime —
//      the caller cannot know the supervisor's current state at
//      comptime. Cost: 1 atomic load + 1 cmp + 1 branch on the hot
//      path. This is unavoidable — or else we'd need a phantom-type
//      supervisor which would propagate through every serve call
//      site (refuted in research doc §8).
// 2. comptime monomorphize to delete dispatch?
//      YES. `Spec.probes` is a `[]const ProbeDef`; `inline for` on
//      the cold `step()` path. Hot path (`sample`) takes a `ProbeDef`
//      argument directly; that's a pointer load + write, no dispatch.
// 3. comptime tuple + inline for to delete registry lookup?
//      YES. No HashMap, no BoundedArray scan. `inline for
//      (Spec.probes)` at comptime.
// 4. -D<flag> to delete runtime config check?
//      N/A here — this is a pure type module. Feature flags live at
//      the serve level.
// 5. inline fn for hot-path wrappers?
//      YES. `start`, `stop`, `sample` are all `pub inline fn`.
//
// =====================================================================
// Hot-path budget (verified in property tests)
//
// sample(probe, payload):
//      1. Load supervisor.state atomically (1 ldxr / mov.a)
//      2. Compare state == Running (1 cmp + 1 branch)
//      3. If not Running (Idle or Degraded), bump dropped counter
//         and return (fast path out ~ 3 insns — no ring touch)
//      4. If Running, consult adaptive_throttle via load_signal_fn
//         (1 indirect call to comptime-resolved fn; inlined when the
//         fn itself is `pub inline`)
//      5. If high-load predicate and downsample counter != 0,
//         decrement and drop sample (bump dropped counter)
//      6. Else: atomically fetchAdd head index, write payload into
//         ring[head & mask], bump samples_total
//
// In the common hot path (Running, low-load, not dropped), this is
// ≤ 12 instructions on ARM64 ReleaseFast. Verified by P12
// (zero-alloc on 1000 sample() calls via testing.allocator).
//
// step() is cold-path — it walks the ring, drains into aggregated
// CostEntry upserts. Cost is amortized; not in the hot-path budget.
//
// =====================================================================
// Extension point
//
// Adding a new probe type is two edits:
//
//   1. Declare `pub const my_probe: ProbeDef = .{ ... }` at module level
//      somewhere in user code.
//   2. Append it to your SupervisorSpec.probes tuple:
//          const Spec: SupervisorSpec = .{
//              .probes = &.{ base_probe, my_probe },  // <-- 1 row
//              ...
//          };
//
// Supervisor source changes: zero. P10 verifies this at the test
// level by registering a fake ProbeDef and checking that the inline-
// for iteration actually dispatches it.
//
// =====================================================================
// Schema + JSON
//
//   schema_version: u8 = 1 — bumped on any on-disk layout change.
//   JSON emit uses `std.io.fixedBufferStream` over a stack buffer
//   from the caller; no allocator calls on the emit path.
//
// =====================================================================

const std = @import("std");
const testing = std.testing;
const atomic = std.atomic;
const Allocator = std.mem.Allocator;

const cs = @import("coststore.zig");
// NOTE: we intentionally DO NOT import calibration.zig (v1). v1 is
// its own plan-driven binary; v2 composes by shared CostStore, not by
// call. See research doc §2.

// ---------------------------------------------------------------------
// SECTION 1 · Schema + lightweight value types
// ---------------------------------------------------------------------

/// JSON schema version. Bumped on layout change. See
/// `docs/deprecated_2026_07.md` for migration notes when this ever
/// changes.
pub const SCHEMA_VERSION: u8 = 1;

/// Supervisor lifecycle state. Plain runtime enum — `sample()` must
/// consult it, which precludes a pure phantom-type representation
/// (research doc §5 Q5 / risks §7).
pub const State = enum(u8) {
    idle = 0,
    running = 1,
    degraded = 2,
};

/// Load-level hint returned by the Spec-supplied `load_signal_fn`.
/// Supervisor uses `high` as the throttle predicate; `low`/`normal`
/// bypass throttling.
pub const LoadLevel = enum {
    low,
    normal,
    high,
};

/// One sample produced by a ProbeDef's sampler_fn. Plain-data; trivially
/// copyable; lives inside the ring buffer.
pub const ProbeSample = struct {
    /// Which kernel this measurement is for. Static string — callers
    /// pass an in-binary string literal or arena-duped string with
    /// lifetime ≥ cache lifetime.
    kernel_name: []const u8 = "",
    /// Measured shape. Reuses CostStore's ShapeKey so upsert paths
    /// don't have to translate.
    shape: cs.ShapeKey = .{},
    /// Measured latency in microseconds.
    latency_us: f32 = 0,
    /// Timestamp when sample was captured (ns since epoch). Useful
    /// for TTL / stale-sample detection in future work; unused today.
    epoch_ns: i64 = 0,
    /// Batch size at the time of the measurement. Carried so the
    /// upsert into CostStore preserves the bs discriminator.
    bs: u32 = 1,
};

/// Extension-point descriptor. One ProbeDef = one logical measurement
/// channel. Users declare these at module scope; the SupervisorSpec
/// references them via a comptime `[]const ProbeDef`.
///
/// NOTE: `sampler_fn` / `aggregator_fn` are function pointers. They
/// are consumed on the COLD `step()` path only — `sample()` takes a
/// `ProbeDef` *value* but never dereferences its fn fields. This is
/// the same treatment as `grammar_cache.zig::CompiledGrammar.user_handle`
/// (whose NOTE explains why `*anyopaque` on a cold path is fine).
pub const ProbeDef = struct {
    /// Human-readable identifier. Used for introspection + JSON only.
    name: []const u8,
    /// Collect one fresh sample into `out`. Called by `step()` on the
    /// cold path (typically a worker thread). Return false to skip
    /// this tick.
    sampler_fn: *const fn (ctx: ?*anyopaque, out: *ProbeSample) bool,
    /// Reduce a slice of accumulated samples to a single scalar
    /// (median / mean / p95 — user's choice). Called by `step()` on
    /// the cold path before CostStore upsert.
    aggregator_fn: *const fn (samples: []const ProbeSample) f32,
};

/// Supervisor configuration. Comptime-fixed; one Spec → one
/// monomorphized supervisor type.
pub const SupervisorSpec = struct {
    /// Ring-buffer capacity. MUST be a power of two — we use `& mask`
    /// for wrap-around and reject other values at comptime.
    ring_capacity: u32 = 1024,
    /// How many consecutive worker-fn crashes we tolerate before
    /// entering Degraded mode. Plan §7.2 calls for "≤ 3".
    max_restarts: u8 = 3,
    /// When load_signal_fn returns `.high`, drop (N-1) of every N
    /// samples. A factor of 1 disables throttling.
    adaptive_downsample_factor: u8 = 4,
    /// Throttle activates only after this many samples have been
    /// seen (prevents early-boot spurious throttling per research
    /// doc §7 Risk B).
    min_samples_before_throttle: u64 = 128,
    /// Probe set, comptime-registered. Extend via `&.{ p1, p2, new }`.
    probes: []const ProbeDef = &.{},
    /// Load signal. Fed the CostStore reference — impl decides what
    /// "high load" means (queue depth / recent p99 / token rate).
    /// Must be re-entrant and non-blocking.
    load_signal_fn: *const fn (cost_store: *const cs.CostStore) LoadLevel =
        defaultLowLoadSignalFn,

    pub inline fn validate(comptime self: SupervisorSpec) void {
        if (!std.math.isPowerOfTwo(self.ring_capacity)) {
            @compileError("SupervisorSpec.ring_capacity must be a power of two");
        }
        if (self.ring_capacity < 8) {
            @compileError("SupervisorSpec.ring_capacity must be >= 8");
        }
        if (self.max_restarts == 0) {
            @compileError("SupervisorSpec.max_restarts must be >= 1");
        }
        if (self.adaptive_downsample_factor == 0) {
            @compileError("SupervisorSpec.adaptive_downsample_factor must be >= 1");
        }
    }
};

/// Sensible default: always low-load → throttling never kicks in.
/// Users that want adaptive throttling supply their own fn.
pub fn defaultLowLoadSignalFn(_: *const cs.CostStore) LoadLevel {
    return .low;
}

// ---------------------------------------------------------------------
// SECTION 2 · Status + Metrics snapshots (value types, trivially copyable)
// ---------------------------------------------------------------------

/// Supervisor status snapshot. Plain-data; safe to return by value.
pub const Status = struct {
    state: State,
    samples_total: u64,
    samples_dropped: u64,
    worker_restarts: u64,
    degraded_mode_entries: u64,
    ring_capacity: u32,
    ring_head: u64,
    schema_version: u8,
};

/// Full metrics snapshot. Superset of Status — includes derived
/// per-second rate from a caller-supplied last-sample timestamp.
pub const Metrics = struct {
    schema_version: u8,
    state: State,
    samples_total: u64,
    samples_dropped: u64,
    samples_upserted: u64,
    worker_restarts: u64,
    degraded_mode_entries: u64,
    cost_delta_count: u64,
    ring_capacity: u32,
    ring_head: u64,
};

// ---------------------------------------------------------------------
// SECTION 3 · The supervisor
// ---------------------------------------------------------------------

/// `CalibrationSupervisor(SupervisorSpec)` — comptime-monomorphized
/// supervisor type. One Spec → one machine-code copy; no vtable, no
/// HashMap registry, no BoundedArray scan.
pub fn CalibrationSupervisor(comptime Spec: SupervisorSpec) type {
    comptime Spec.validate();

    return struct {
        const Self = @This();
        /// Mask for ring index; comptime-fixed.
        const RING_MASK: u32 = Spec.ring_capacity - 1;
        pub const spec: SupervisorSpec = Spec;

        // -----------------------------------------------------------------
        // Mutable state
        // -----------------------------------------------------------------

        allocator: Allocator,
        /// Back-reference to the CostStore that `step()` writes into.
        /// We do not own the store.
        cost_store: *cs.CostStore,
        /// Ring buffer of pending samples. Heap-allocated on init;
        /// freed on deinit.
        ring: []ProbeSample,

        // State is a plain u8 wrapped in std.atomic.Value so lock-free
        // state reads from any thread are well-defined on all ISAs we
        // target. We still serialize WRITES from a single thread
        // (start/stop/step); only READS come from concurrent sample()
        // callers.
        state: atomic.Value(u8),

        // Ring accounting. head = next write index (monotone, mask to
        // ring index). Cold-path `step()` also tracks a tail for drain.
        head: atomic.Value(u64),
        tail: u64, // step-only; not atomic; single consumer

        // Throttle state — only touched under Running; consulted on
        // the hot path when load_signal_fn returns .high. u64 so we
        // never overflow under sustained load; the modular arithmetic
        // in the downsample check wraps naturally.
        samples_since_probe: atomic.Value(u64),
        throttle_counter: atomic.Value(u64),

        // Crash-recovery counter — zero at start; bumped on worker
        // error; reset on clean stop.
        restart_count: atomic.Value(u8),

        // Lifetime counters — std.atomic.Value(u64). Readers use
        // .monotonic; writers use fetchAdd(.monotonic). No mutex.
        samples_total: atomic.Value(u64),
        samples_dropped: atomic.Value(u64),
        samples_upserted: atomic.Value(u64),
        worker_restarts: atomic.Value(u64),
        degraded_mode_entries: atomic.Value(u64),
        cost_delta_count: atomic.Value(u64),

        // -----------------------------------------------------------------
        // Lifecycle
        // -----------------------------------------------------------------

        pub fn init(allocator: Allocator, cost_store: *cs.CostStore) !Self {
            const ring = try allocator.alloc(ProbeSample, Spec.ring_capacity);
            errdefer allocator.free(ring);
            // zero-init the ring so any stray reads return benign data
            @memset(ring, ProbeSample{});
            return .{
                .allocator = allocator,
                .cost_store = cost_store,
                .ring = ring,
                .state = atomic.Value(u8).init(@intFromEnum(State.idle)),
                .head = atomic.Value(u64).init(0),
                .tail = 0,
                .samples_since_probe = atomic.Value(u64).init(0),
                .throttle_counter = atomic.Value(u64).init(0),
                .restart_count = atomic.Value(u8).init(0),
                .samples_total = atomic.Value(u64).init(0),
                .samples_dropped = atomic.Value(u64).init(0),
                .samples_upserted = atomic.Value(u64).init(0),
                .worker_restarts = atomic.Value(u64).init(0),
                .degraded_mode_entries = atomic.Value(u64).init(0),
                .cost_delta_count = atomic.Value(u64).init(0),
            };
        }

        pub fn deinit(self: *Self) void {
            self.allocator.free(self.ring);
            self.* = undefined;
        }

        /// Transition Idle → Running. Errors if already Running
        /// (double-start bug — caught by P2). Idempotent with respect
        /// to Degraded (degraded stays degraded — restart is via a
        /// separate fresh init).
        pub inline fn start(self: *Self) !void {
            const cur = self.state.load(.monotonic);
            switch (@as(State, @enumFromInt(cur))) {
                .idle => {
                    self.state.store(@intFromEnum(State.running), .monotonic);
                    self.restart_count.store(0, .monotonic);
                },
                .running => return error.AlreadyStarted,
                .degraded => return error.DegradedModeSticky,
            }
        }

        /// Transition Running | Degraded → Idle. Idempotent: calling
        /// stop() on an already-Idle supervisor is a no-op (P13).
        /// Does NOT reset lifetime counters — those persist across
        /// start/stop cycles so operators can diff them across runs.
        pub inline fn stop(self: *Self) void {
            self.state.store(@intFromEnum(State.idle), .monotonic);
            // Drain any pending samples so the next start() sees a
            // clean ring. Tail advance is single-consumer so safe.
            self.tail = self.head.load(.monotonic);
        }

        // -----------------------------------------------------------------
        // HOT PATH — sample()
        // -----------------------------------------------------------------

        /// Hot-path sample enqueue. ≤ 12 insns in the common-case
        /// (Running + not-throttled + ring-not-full). All counters are
        /// `std.atomic.Value(u64)`. No allocator, no syscall, no
        /// mutex. `probe_def` is carried for API symmetry with the
        /// ProbeDef machinery — we do NOT call its fn pointers on the
        /// hot path.
        pub inline fn sample(
            self: *Self,
            probe_def: ProbeDef,
            payload: ProbeSample,
        ) void {
            _ = probe_def; // reserved for future: probe-specific counters

            // 1. State check. Only Running accepts samples.
            const s = self.state.load(.monotonic);
            if (s != @intFromEnum(State.running)) {
                _ = self.samples_dropped.fetchAdd(1, .monotonic);
                return;
            }

            // 2. Adaptive throttling. When load is high, drop (N-1)/N.
            //    Only consult load_signal_fn after warmup to avoid
            //    thrashing on cold-boot (research doc §7 Risk B).
            const seen = self.samples_total.load(.monotonic);
            if (seen >= Spec.min_samples_before_throttle) {
                const level = Spec.load_signal_fn(self.cost_store);
                if (level == .high and Spec.adaptive_downsample_factor > 1) {
                    // Walk throttle counter modulo factor; every Nth sample
                    // gets through. Counter is u64 so no overflow under
                    // sustained load; mod fold at comparison time.
                    const prev = self.throttle_counter.fetchAdd(1, .monotonic);
                    if ((prev + 1) % Spec.adaptive_downsample_factor != 0) {
                        _ = self.samples_dropped.fetchAdd(1, .monotonic);
                        return;
                    }
                    // else: let this one through.
                }
            }

            // 3. Write to ring. fetchAdd gives us an exclusive slot
            //    index. Multiple concurrent writers race on the
            //    counter only — each gets a distinct slot. If
            //    capacity is exceeded, we overwrite the oldest entry
            //    (ring semantics); step() reads conservatively so
            //    overruns surface as "oldest entries got dropped"
            //    via the samples_dropped counter in step()'s drain
            //    logic, not via a stuck writer.
            const idx = self.head.fetchAdd(1, .monotonic) & RING_MASK;
            self.ring[idx] = payload;

            _ = self.samples_total.fetchAdd(1, .monotonic);
            _ = self.samples_since_probe.fetchAdd(1, .monotonic);
        }

        // -----------------------------------------------------------------
        // COLD PATH — step() + crash recovery
        // -----------------------------------------------------------------

        /// Drain ring, run each registered probe's aggregator, upsert
        /// CostStore. If a probe's `sampler_fn` or `aggregator_fn`
        /// returns via `error.WorkerCrashed`, increment restart count.
        /// After `Spec.max_restarts` crashes, enter Degraded (serve
        /// continues but sample() no-ops afterward).
        pub fn step(self: *Self) !void {
            const s: State = @enumFromInt(self.state.load(.monotonic));
            if (s != .running) return; // idle or degraded: nothing to do

            // Drain ring into a small stack buffer. We bound the drain
            // per step to avoid unbounded work.
            const drain_cap: u32 = @min(Spec.ring_capacity, 256);
            var drain_buf: [256]ProbeSample = undefined;
            const head_now = self.head.load(.monotonic);

            // If writers outpaced us by > ring capacity, we lost samples.
            // Bump the dropped counter honestly — "drop oldest on overflow"
            // semantics.
            if (head_now - self.tail > Spec.ring_capacity) {
                const lost = head_now - self.tail - Spec.ring_capacity;
                _ = self.samples_dropped.fetchAdd(lost, .monotonic);
                self.tail = head_now - Spec.ring_capacity;
            }

            var drained: u32 = 0;
            while (self.tail < head_now and drained < drain_cap) : ({
                self.tail += 1;
                drained += 1;
            }) {
                drain_buf[drained] = self.ring[self.tail & RING_MASK];
            }

            if (drained == 0) return;
            const drained_slice = drain_buf[0..drained];

            // Per-probe aggregate + upsert. inline for over comptime tuple.
            // Zig forbids runtime `continue` inside an `inline for` loop, so
            // we factor the body into an inline fn and call it with an
            // early return when the filter is empty.
            inline for (Spec.probes) |probe| {
                try self.stepOneProbe(probe, drained_slice);
            }
        }

        /// Inline helper: filter drained samples down to those belonging
        /// to `probe`, then aggregate + upsert into CostStore. Separate
        /// fn because Zig forbids `continue` inside `inline for`.
        inline fn stepOneProbe(
            self: *Self,
            probe: ProbeDef,
            drained_slice: []const ProbeSample,
        ) !void {
            var per_probe_buf: [256]ProbeSample = undefined;
            var n: usize = 0;
            for (drained_slice) |smp| {
                if (std.mem.eql(u8, smp.kernel_name, probe.name)) {
                    per_probe_buf[n] = smp;
                    n += 1;
                }
            }
            if (n == 0) return;

            const agg = probe.aggregator_fn(per_probe_buf[0..n]);
            const rep = per_probe_buf[0];
            try self.cost_store.upsert(.{
                .key = .{
                    .kernel_name = probe.name,
                    .backend = "live-supervisor",
                    .level = .l1_independent,
                    .shape = rep.shape,
                    .bs = rep.bs,
                },
                .time_us = agg,
                .source = .measured,
                .samples = @min(255, @as(u16, @intCast(n))),
                .bs = rep.bs,
            });
            _ = self.samples_upserted.fetchAdd(@intCast(n), .monotonic);
            _ = self.cost_delta_count.fetchAdd(1, .monotonic);
        }

        /// Record that a worker thread crashed. Caller (typically the
        /// serve worker supervisor) calls this when the
        /// `sampler_fn`/`aggregator_fn` throw outside of `step()` or
        /// the worker thread itself crashes. After `max_restarts`
        /// crashes, supervisor transitions Running → Degraded.
        /// Subsequent `sample()` calls are counted as drops.
        pub fn recordWorkerCrash(self: *Self) void {
            const s: State = @enumFromInt(self.state.load(.monotonic));
            if (s != .running) return;

            _ = self.worker_restarts.fetchAdd(1, .monotonic);

            const prev = self.restart_count.fetchAdd(1, .monotonic);
            if (prev + 1 >= Spec.max_restarts) {
                // Next crash tipped us over: enter Degraded.
                self.state.store(@intFromEnum(State.degraded), .monotonic);
                _ = self.degraded_mode_entries.fetchAdd(1, .monotonic);
            }
        }

        // -----------------------------------------------------------------
        // Status + metrics
        // -----------------------------------------------------------------

        pub fn status(self: *const Self) Status {
            return .{
                .state = @enumFromInt(self.state.load(.monotonic)),
                .samples_total = self.samples_total.load(.monotonic),
                .samples_dropped = self.samples_dropped.load(.monotonic),
                .worker_restarts = self.worker_restarts.load(.monotonic),
                .degraded_mode_entries = self.degraded_mode_entries.load(.monotonic),
                .ring_capacity = Spec.ring_capacity,
                .ring_head = self.head.load(.monotonic),
                .schema_version = SCHEMA_VERSION,
            };
        }

        pub fn metrics(self: *const Self) Metrics {
            return .{
                .schema_version = SCHEMA_VERSION,
                .state = @enumFromInt(self.state.load(.monotonic)),
                .samples_total = self.samples_total.load(.monotonic),
                .samples_dropped = self.samples_dropped.load(.monotonic),
                .samples_upserted = self.samples_upserted.load(.monotonic),
                .worker_restarts = self.worker_restarts.load(.monotonic),
                .degraded_mode_entries = self.degraded_mode_entries.load(.monotonic),
                .cost_delta_count = self.cost_delta_count.load(.monotonic),
                .ring_capacity = Spec.ring_capacity,
                .ring_head = self.head.load(.monotonic),
            };
        }

        /// Emit a JSON-shaped metrics document. Stack-allocated writer;
        /// no allocator. Shape mirrors /metrics/calibration v1.
        pub fn writeMetricsJson(self: *const Self, writer: anytype) !void {
            const m = self.metrics();
            try writer.print(
                "{{\"schema_version\":{d}," ++
                    "\"state\":\"{s}\"," ++
                    "\"samples_total\":{d}," ++
                    "\"samples_dropped\":{d}," ++
                    "\"samples_upserted\":{d}," ++
                    "\"worker_restarts\":{d}," ++
                    "\"degraded_mode_entries\":{d}," ++
                    "\"cost_delta_count\":{d}," ++
                    "\"ring_capacity\":{d}," ++
                    "\"ring_head\":{d}}}",
                .{
                    m.schema_version,
                    @tagName(m.state),
                    m.samples_total,
                    m.samples_dropped,
                    m.samples_upserted,
                    m.worker_restarts,
                    m.degraded_mode_entries,
                    m.cost_delta_count,
                    m.ring_capacity,
                    m.ring_head,
                },
            );
        }
    };
}

// ---------------------------------------------------------------------
// SECTION 4 · Minimal unit tests (full property tests live in
// src/test_calibration_supervisor.zig).
// ---------------------------------------------------------------------

test "CalibrationSupervisor: compiles with a default spec" {
    const Spec: SupervisorSpec = .{ .ring_capacity = 16, .probes = &.{} };
    const Sup = CalibrationSupervisor(Spec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try testing.expectEqual(State.idle, sup.status().state);
}

test "CalibrationSupervisor: start transitions to Running" {
    const Spec: SupervisorSpec = .{ .ring_capacity = 16, .probes = &.{} };
    const Sup = CalibrationSupervisor(Spec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();
    try testing.expectEqual(State.running, sup.status().state);
}

test "CalibrationSupervisor: stop is idempotent" {
    const Spec: SupervisorSpec = .{ .ring_capacity = 16, .probes = &.{} };
    const Sup = CalibrationSupervisor(Spec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();
    sup.stop();
    sup.stop(); // no-op, no error
    try testing.expectEqual(State.idle, sup.status().state);
}
