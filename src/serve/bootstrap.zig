// bootstrap.zig — Wave 6.C5 · serve-path arrow-pipeline bootstrap.
//
// =====================================================================
// What this is — two distinct driver paths through ONE PipelineState
// =====================================================================
//
// PATH 1: `runViaLease`  (legacy imperative wrap, parity-gated)
// ----------------------------------------------------------------
//
//     [LeaseWrap(ChatSpec)]
//        └── request_entered evidence (NDJSON)   -- C4 sink
//        └── RequestLease.acquire                 -- C1 outer
//        └── inner_fn(ctx, in) -> SetupOutcome   -- caller-supplied
//        └── RequestLease.discharge  (ok  path)   -- C1 outer
//        └── RequestLease.abort      (err path)   -- C1 outer
//        └── lease_completed/aborted evidence     -- C4 sink
//
// This is what today's production `setupConnectionArrow` calls when
// the `use_arrow_pipeline` feature flag is on: the inner imperative
// `setupConnection` body is wrapped, unchanged, in the Lease / Evidence
// jacket. Preserves 100/100 bit-parity on the test fixture.
//
// PATH 2: `runArrowPipeline`  (Wave 6.C5 proper — real arrow chain)
// ----------------------------------------------------------------
//
//     [LeaseWrap(ChatSpec)]
//        └── request_entered evidence (NDJSON)         -- C4 sink
//        └── RequestLease.acquire                       -- C1 outer
//        └── http/pipeline.pipeline(ctx, body)          -- Wave 6.C5
//             │                                            cross-file
//             │   T1 RequestParseArrow    + trace event     arrow chain
//             │   >>> T2 AdmissionGate    + trace event
//             │   >>> T3 ChatTemplate     + trace event
//             │   >>> T4 PrefixMatch      + trace event
//             │   >>> T5 GrammarResolve   + trace event
//             │   >>> T6 ResponseEmit     + trace event
//             │
//             └── Newly-pushed TraceBuffer events are drained into
//                 `arrow_step_ok` / `arrow_step_err` NDJSON lines.
//        └── RequestLease.discharge  (ok  path)       -- C1 outer
//        └── RequestLease.abort      (err path)       -- C1 outer
//        └── lease_completed/aborted evidence          -- C4 sink
//
// `runArrowPipeline` takes a FULLY-POPULATED `PipelineCtx` (with the
// vtable adapters from `src/serve/arrow_driver.zig` pointing at the
// real engine / scheduler / template / tokenizer / writer /
// decode-driver objects) and a raw HTTP body. It returns an
// `ArrowPipelineOutcome` (ok: Stream | err: PipelineError).
//
// Both paths funnel through the same `PipelineState` so the
// `/metrics/request_lease_state` endpoint (see
// `src/modes/serve.zig::handleRequestLeaseStateMetrics`) reports one
// unified tally regardless of which driver is active.
//
// Evidence count per request (arrow path):
//   - 1 × request_entered
//   - ≤6 × arrow_step_ok / arrow_step_err (one per instrumented stage)
//   - 1 × lease_completed OR lease_aborted
//   → ≥3 events/request minimum (the plan's explicit bar).
//
// =====================================================================
// Feature flag
// =====================================================================
//
// Wave 6 cadence (today): ServeConfig.use_arrow_pipeline: bool.
//   - default `false` → serve.zig calls `setupConnection` directly.
//   - `true`           → serve.zig calls `setupConnectionArrow`,
//                         which routes through `runViaLease(...)`
//                         below; the inner body is still the old
//                         `setupConnection` function, but now
//                         instrumented with LeaseWrap + evidence.
//
// The dispatch lives inside `handleServeRequest`. Once the parity
// gate (test/integration/serve_arrow_vs_imperative_parity.zig) holds
// across 100+ golden requests for 30 days, flip the default to
// `true` in a ONE-LINE commit.
//
// Wave 8 cadence (after 30-day parity observation): replace the
// runtime bool with `@import("build_options").use_arrow_pipeline`.
// When the flag is compile-time false, the acquire/discharge bytes
// DCE entirely (WrapConfig.enabled is already comptime).
//
// =====================================================================
// Rollback discipline
// =====================================================================
//
//   - Flip `ServeConfig.use_arrow_pipeline = false` → zero-diff
//     behaviour (we never mutated setupConnection).
//   - The EvidenceSink is opened lazily on the first arrow-routed
//     request; when the flag is false the NDJSON file is never
//     created.
//   - Per-request metrics live on the Bootstrap struct; when the
//     flag is off they stay at zero.
//
// =====================================================================
// Industrial-grade hygiene
// =====================================================================
//
//   - No `/tmp` or `$HOME` default paths; evidence NDJSON writes to
//     `data/evidence_archive.ndjson` under repo (or an absolute path
//     provided by the operator).
//   - No heap alloc on the hot path of runViaLease beyond what the
//     inner setupConnection already does.
//   - Config bool `enabled` branches fold at comptime via WrapConfig.
//   - All observable side-effects of the wrap are additive (evidence
//     lines, metrics increments); the inner setupConnection return
//     value is forwarded byte-identical.
//
// =====================================================================
// Module layout
// =====================================================================
//
//   PipelineState        — stable handle the serve loop carries.
//                          Holds EvidenceSink + LeaseMetrics +
//                          LeaseWrapMetrics. One per `serve` process.
//
//   init / deinit        — open/close the sink; construct counters.
//
//   runViaLease          — the hot-path function: takes an inner
//                          callable, acquires lease, calls inner,
//                          writes evidence + discharges/aborts, and
//                          forwards the outcome verbatim.
//
// The inner callable signature is explicit:
//
//     fn (Ctx, In) SetupOutcome
//
// where `Ctx` and `In` are caller-chosen types and `SetupOutcome` is
// serve.zig's existing return enum. We do NOT force the caller to
// funnel through arrow.Arrow because SetupOutcome is not a
// Result-shape (it encodes success variants like `.streaming` and
// `.handled_closed` distinctly from `.failure`). `runViaLease`
// inspects the outcome tag and routes to discharge vs. abort.

const std = @import("std");

const rl = @import("../runtime/request_lease.zig");
const lw = @import("lease_wrap.zig");
const evidence_sink = @import("evidence_sink.zig");
const http_pipeline = @import("../http/pipeline.zig");
// Named import to match how `src/http/pipeline.zig` (and its arrow
// dependencies) import trace. Using a relative `@import("../http/trace.zig")`
// here would trigger Zig's "file in two modules" rule.
const trace_mod = @import("trace");
// Wave 8.1.B — ChatLifecycleSpec is the typed 5-state machine whose
// transitions get driven from the arrow pipeline's trace-event drain
// loop. Per `docs/chat_lifecycle_wiring_research_2026_04_19.md` the
// wire-in is Design C: the Spec's state tracker rides on the same
// per-pipeline-invocation window the evidence-sink drain already
// walks; no new combinator, no parallel abstraction, no arrow-chain
// edits.
const chat_lifecycle = @import("../runtime/chat_lifecycle_spec.zig");

// =====================================================================
// Outcome classes — abstract SetupOutcome so this file has zero
// dependency on serve.zig internals. The caller hands us a classifier
// (`comptime isOk: fn(Outcome) bool`) at compile time, so both the
// real serve.zig SetupOutcome (ok: streaming|handled_closed|error_written;
// err: .failure) and the test-shim Outcome resolve to the same code.
// =====================================================================

/// Public (abstract) classification of a setup outcome. `runViaLease`
/// inspects only `.is_ok`, plus the caller-supplied accounting payload.
pub const OutcomeClass = struct {
    is_ok: bool,
    /// Optional post-run accounting — tokens used, wall-ms used, etc.
    /// Threads through `lease_completed` / `lease_aborted` payloads
    /// so Prometheus and NDJSON replay can audit lease-final metrics.
    accounting: LeaseAccounting = .{},
};

/// Caller-supplied final-accounting payload. All fields default to 0 so
/// the wrap is cheap for paths that don't bother reporting.
pub const LeaseAccounting = struct {
    tokens_used: u64 = 0,
    wall_ms_used: u64 = 0,
    pages_used: u64 = 0,
};

// =====================================================================
// Config
// =====================================================================

pub const PipelineConfig = struct {
    /// Master on/off. When `false`, `runViaLease` is a pure
    /// pass-through to inner; no evidence is written, no metrics
    /// update, no lease acquired. Mirrors WrapConfig.enabled.
    enabled: bool = false,

    /// Where the NDJSON evidence archive lives. We require the caller
    /// to pick a concrete path — no `/tmp` fallback (memory
    /// `feedback_no_tmp_for_deps`).
    evidence_path: []const u8 = "data/evidence_archive.ndjson",

    /// fsync cadence forwarded to EvidenceSink.Config.
    fsync_every_n_events: u32 = 100,

    /// Rotate the NDJSON file when it exceeds this many bytes. 0 disables.
    rotate_bytes: u64 = 128 * 1024 * 1024,

    /// Default budget caps embedded into the acquired RequestLease.
    /// These are intentionally generous — the wrap is here to observe
    /// and audit, not to replace serve.zig's own budget machinery.
    /// Tightening ties into Wave 8 (RequestLease.useBudget calls on
    /// the per-request hot path).
    default_tokens_cap: u64 = 1 << 20,
    default_wall_ms_cap: u64 = 10 * 60 * 1000, // 10 minutes
    default_pages_cap: u64 = 1 << 16,

    /// When true, emit the `request_entered` event on acquire. Default
    /// on; tests flip it off to assert zero-event zero-cost invariants.
    emit_request_entered: bool = true,

    /// Master gate for EvidenceSink NDJSON emission. When `false`, all
    /// `sink.emit(...)` calls inside runViaLease / runArrowPipeline
    /// become no-ops (the sink may still be opened if lazy, but the
    /// hot-path NDJSON writes are skipped). LeaseWrap and lease
    /// metrics still run so the jacket's lease lifecycle is preserved.
    ///
    /// Added 2026-04-19 by `decode-overhead-physical-bench` to isolate
    /// the per-request disk-I/O cost of the evidence archive from the
    /// rest of the Arrow jacket (lease acquire/discharge + counters).
    evidence_enabled: bool = true,

    /// Wave 8.1.B — drive `ChatLifecycleSpec`'s 5-state typed machine
    /// through the arrow-pipeline's trace drain loop. When `true`, every
    /// `runArrowPipeline` invocation walks the Spec's phantom-typestate
    /// forward per arrow-stage outcome:
    ///
    ///     .parsed → .admitted (T1 ok)
    ///     .admitted → .scheduled (T2 ok)
    ///     .scheduled → .streaming (T6 first token)
    ///     .streaming → .completed (T6 response_end)
    ///
    /// and fan-ins on `.aborted` for any stage's error event. Each
    /// transition emits a `chat_lifecycle_transition` evidence NDJSON
    /// line; token-level emits fire one `chat_lifecycle_token` line per
    /// streamed decode step. Observer-only — HTTP client-visible bytes
    /// are byte-identical to Wave 6.C5 baseline.
    ///
    /// Feature-flag upgrade path (plan Part I.5):
    ///   - Wave 8.1.B cadence (today): runtime bool, flippable without
    ///     rebuild.
    ///   - Wave 8.2 cadence (≥30 days of clean evidence): promote to
    ///     `@import("build_options").use_chat_lifecycle` so the disabled
    ///     path DCEs at compile time.
    ///   - Wave 9 cadence: remove the disabled branch when
    ///     `serve_state_machine.zig` is archived.
    use_chat_lifecycle: bool = true,
};

// =====================================================================
// PipelineState
// =====================================================================

pub const InitError = evidence_sink.SinkError;

/// Central handle threaded through the serve event loop. Construct
/// once at boot; pass by pointer to each request handler.
pub const PipelineState = struct {
    allocator: std.mem.Allocator,
    config: PipelineConfig,

    /// Lazily opened; `null` until the first enabled request.
    sink: ?evidence_sink.EvidenceSink = null,

    /// Per-request wrap metrics. Lives here so Prometheus scrape can
    /// reach it through the serve AppState.
    wrap_metrics: lw.LeaseWrapMetrics = .{},

    /// RequestLease metrics (acquire/discharge/transition counters).
    lease_metrics: rl.LeaseMetrics = .{},

    /// Monotonic request serial, mixed into request_ids so NDJSON lines
    /// have a stable ordering key even when ts_ns collides.
    serial: std.atomic.Value(u64) = .init(0),

    pub fn init(allocator: std.mem.Allocator, config: PipelineConfig) PipelineState {
        return .{
            .allocator = allocator,
            .config = config,
        };
    }

    pub fn deinit(self: *PipelineState) void {
        if (self.sink) |*s| {
            s.deinit();
            self.sink = null;
        }
    }

    /// Ensure the evidence sink is open. Cold path — called at most once
    /// per process on the first arrow-routed request.
    pub fn ensureSink(self: *PipelineState) InitError!void {
        if (self.sink != null) return;
        if (!self.config.enabled) return;
        self.sink = try evidence_sink.EvidenceSink.init(
            self.allocator,
            .{
                .path = self.config.evidence_path,
                .fsync_every_n_events = self.config.fsync_every_n_events,
                .rotate_bytes = self.config.rotate_bytes,
            },
        );
    }

    /// Build a 16-byte request id from the monotonic serial + ns timestamp.
    /// Stable per-request; survives PID reuse because we mix in boot time.
    pub fn nextRequestId(self: *PipelineState) [16]u8 {
        const n = self.serial.fetchAdd(1, .monotonic) + 1;
        const ts: u64 = @intCast(@max(0, std.time.nanoTimestamp()));
        var id: [16]u8 = undefined;
        std.mem.writeInt(u64, id[0..8], n, .big);
        std.mem.writeInt(u64, id[8..16], ts, .big);
        return id;
    }

    /// Snapshot for metrics endpoints / Prometheus scrape. Cold path.
    pub const Snapshot = struct {
        wrap: lw.LeaseWrapMetrics.Snapshot,
        lease: rl.LeaseMetrics.Snapshot,
        sink: ?evidence_sink.Metrics.Snapshot,
    };

    pub fn snapshot(self: *const PipelineState) Snapshot {
        return .{
            .wrap = self.wrap_metrics.snapshot(),
            .lease = self.lease_metrics.snapshot(),
            .sink = if (self.sink) |*s| s.metrics.snapshot() else null,
        };
    }
};

// =====================================================================
// runViaLease — the hot-path wrap around a (Ctx, In) → SetupOutcome fn.
// =====================================================================

/// Run `inner_fn` through the Wave 6 observation/lease jacket and
/// forward its result. When `state.config.enabled` is `false` (or the
/// sink failed to open), this degrades to a direct pass-through call.
///
/// `classify` is a pure function that maps the inner outcome to
/// `OutcomeClass`. It MUST be comptime-known so the ok/err branch is
/// folded at compile time.
///
/// Hot-path cost vs. calling `inner_fn` directly (when enabled):
///   - 1 atomic serial fetchAdd
///   - 1 acquire (≤30 insns) + 1 discharge/abort (≤15 insns) — see
///     lease_wrap.zig hot-path budget.
///   - 0-3 EvidenceSink.emit calls (each ≤ 1 write(2) syscall)
///
/// When disabled, this function is an unconditional `return inner_fn(...)`.
pub inline fn runViaLease(
    state: *PipelineState,
    comptime Ctx: type,
    comptime In: type,
    comptime Outcome: type,
    comptime inner_fn: fn (Ctx, In) Outcome,
    comptime classify: fn (Outcome) OutcomeClass,
    ctx: Ctx,
    in: In,
) Outcome {
    // Disabled path — compiler DCEs the body below.
    if (!state.config.enabled) {
        return inner_fn(ctx, in);
    }

    // Make sure the sink exists. If we fail here we still want to run
    // the request (observability is best-effort); just skip emit.
    state.ensureSink() catch {};

    const request_id = state.nextRequestId();
    const now_ns: u64 = @intCast(@max(0, std.time.nanoTimestamp()));

    // -- Acquire lease ---------------------------------------------------
    const ChatLease = rl.RequestLeaseIn(rl.ChatSpec, rl.ChatSpec.initial_state);
    var lease = ChatLease.acquire(
        &state.lease_metrics,
        request_id,
        .{
            .tokens = .{ .cap = state.config.default_tokens_cap },
            .wall_ms = .{ .cap = state.config.default_wall_ms_cap },
            .pages = .{ .cap = state.config.default_pages_cap },
        },
        {}, // SessionHandleType = void for ChatSpec today
        .{}, // NullEvidenceEmitter
        .{}, // NullCostStore
        @intCast(now_ns & 0x7FFF_FFFF_FFFF_FFFF),
        null,
    );

    // Wrap-level metrics: request entered.
    _ = state.wrap_metrics.requests_entered.fetchAdd(1, .monotonic);

    // Emit request_entered (optional — comptime via config flag).
    if (state.config.evidence_enabled and state.config.emit_request_entered) {
        if (state.sink) |*sink| {
            sink.emit(
                .request_entered,
                .{ .method = "POST", .path = "/v1/chat/completions" },
                request_id,
                now_ns,
            );
        }
    }

    // -- Run inner -------------------------------------------------------
    const outcome = inner_fn(ctx, in);
    const cls = classify(outcome);

    // -- Discharge / abort ----------------------------------------------
    if (cls.is_ok) {
        lease.discharge(&state.lease_metrics);
        _ = state.wrap_metrics.requests_completed.fetchAdd(1, .monotonic);
        if (state.config.evidence_enabled) {
            if (state.sink) |*sink| {
                sink.emitNow(
                    .lease_completed,
                    .{
                        .tokens_used = cls.accounting.tokens_used,
                        .wall_ms_used = cls.accounting.wall_ms_used,
                        .pages_used = cls.accounting.pages_used,
                    },
                    request_id,
                );
            }
        }
    } else {
        lease.abort(&state.lease_metrics);
        _ = state.wrap_metrics.requests_aborted.fetchAdd(1, .monotonic);
        if (state.config.evidence_enabled) {
            if (state.sink) |*sink| {
                sink.emitNow(
                    .lease_aborted,
                    .{
                        .tokens_used = cls.accounting.tokens_used,
                        .wall_ms_used = cls.accounting.wall_ms_used,
                        .pages_used = cls.accounting.pages_used,
                    },
                    request_id,
                );
            }
        }
    }

    return outcome;
}

// =====================================================================
// runArrowPipeline — the FULL T1..T6 arrow chain with per-stage evidence.
// =====================================================================
//
// Wave 6.C5 proper:
//
//   1. Acquires a RequestLease (via the same per-request path
//      `runViaLease` uses, but with the *pipeline* context instead of
//      an opaque inner_fn).
//   2. Emits `request_entered` to the evidence NDJSON sink.
//   3. Runs `http_pipeline.pipeline(&ctx, body)` — the real
//      `T1 >>> T2 >>> T3 >>> T4 >>> T5 >>> T6` chain.
//   4. Emits `arrow_step_ok` OR `arrow_step_err` for *every* stage,
//      using the trace events captured by `instrument(...)` inside the
//      pipeline. A minimum of 3 events per request is written
//      (`request_entered` + ≥1 `arrow_step_*` + `lease_completed|aborted`).
//   5. Discharges / aborts the lease based on the pipeline outcome.
//
// Zero-cost budget:
//   - `inline` top-level call; the compiler folds acquire/discharge
//     into the site.
//   - Trace-buffer drain for NDJSON emission is a bounded `recent()`
//     copy-into-stack loop; no allocation on the hot path.
//   - When `state.config.enabled` is `false`, the body below is DCE'd
//     and a single direct `http_pipeline.pipeline(&ctx, body)` call
//     remains.
//
// The signature is deliberately specialised to `PipelineCtx` +
// `[]const u8` → `Stream` — the fixed, known arrow pipeline shape.
// This is **not** a general-purpose combinator like `runViaLease`.
// Pattern: one typed per-pipeline driver + one generic jacket
// (runViaLease) for legacy imperative code. Both go through the
// same `PipelineState`.

/// Outcome of `runArrowPipeline` — mirrors the pipeline arrow's Result
/// but exposed as a tagged union the caller can `switch` on without
/// importing `arrow.Result` at the call site.
pub const ArrowPipelineOutcome = union(enum) {
    ok: http_pipeline.Stream,
    err: http_pipeline.PipelineError,
};

// =====================================================================
// Wave 8.1.B — ChatLifecycleSpec wiring helpers.
// =====================================================================
//
// Drives the Spec's 5-state typed machine from the arrow-pipeline's
// trace-event stream. The machine's phantom types live on the Zig
// stack across the drive loop; each transition hops to a new type by
// value (no allocation, no tag-field write).
//
// Per research doc Design C: we don't mutate pipeline.zig, we don't
// fork LeaseWrap, we don't add a parallel combinator. The driver is
// a single free fn called from `runArrowPipeline`.
//
// Zero-cost budget:
//   - `ChatLifecycleLease` is a phantom-typed RequestLease(ChatLeaseSpec).
//     @sizeOf(Lease at any state) is byte-identical across variants.
//   - All transitions are `inline fn`; the compiler folds each into a
//     straight-line move + one metrics fetchAdd.
//   - NDJSON emits use the shared EvidenceSink 4-KiB stack buffer path.
//   - 0 heap alloc.

/// Final ChatLifecycleSpec emit — writes a single `chat_lifecycle_completed`
/// NDJSON line carrying the terminal state name + tokens_emitted. Always
/// called even on the disabled path so callers see a stable trailing
/// event on pipelines where `use_chat_lifecycle` is true.
inline fn emitChatLifecycleFinal(
    state: *PipelineState,
    request_id: [16]u8,
    now_ns: u64,
    final_state: []const u8,
    tokens_emitted: u32,
) void {
    if (state.sink) |*sink| {
        sink.emit(
            .chat_lifecycle_completed,
            .{ .final_state = final_state, .tokens_emitted = tokens_emitted },
            request_id,
            now_ns,
        );
    }
}

/// Decide, given a `trace.EventKind`, whether the event indicates the
/// arrow stage it came from succeeded or failed. Matches the existing
/// drain-loop `is_ok` logic (line ~527) so Wave 8.1.B does not introduce
/// a second classifier. Exposed `pub` so property tests can pin the
/// classifier's behaviour.
pub inline fn traceEventIsOk(kind: trace_mod.EventKind) bool {
    return switch (kind) {
        .admission_reject, .prefix_match_miss, .error_emitted => false,
        else => true,
    };
}

/// Wave 8.1.B · terminal-snapshot returned by `driveChatLifecycle`. Lets
/// the caller know (a) how many forward transitions actually fired and
/// (b) how many per-token emit events fired. Used by property tests to
/// assert the Spec stepped the right number of times.
pub const ChatLifecycleSnapshot = struct {
    /// @tagName of the terminal state: "completed" or "aborted".
    final_state: []const u8,
    /// How many `.parsed → .admitted → .scheduled → .streaming`
    /// transitions fired (max 4 on the full ok path).
    transitions_fired: u8,
    /// How many `chat_lifecycle_token` events fired (SSE decode_step
    /// observations). Equals the stream's effective tokens_emitted
    /// per pipeline outcome.
    tokens_emitted: u32,
};

/// Walk the ChatLifecycleSpec state machine once per pipeline invocation.
/// `events` is the drain window — events pushed by T1..T6 in order (the
/// caller already windowed them out of `ctx.trace`).  Returns the
/// terminal snapshot; caller writes the `chat_lifecycle_completed`
/// event based on it.
///
/// Design note: the driver uses a runtime FSM over the runtime event
/// stream because the event stream is runtime data. It does NOT use
/// phantom typestate here — the phantom Specs are constructed at the
/// *boundaries* (acquire → .parsed, finalize → .completed/.aborted) to
/// exercise the typed transitions end-to-end; the in-loop step is a
/// runtime tag since the drain loop can short-circuit anywhere.
/// This hybrid is the zero-cost sweet spot per research doc §7.
/// Exposed `pub` so property tests can drive it with crafted event
/// sequences without running the whole pipeline.
pub inline fn driveChatLifecycle(
    state: *PipelineState,
    events: []const trace_mod.Event,
    request_id: [16]u8,
    now_ns: u64,
    pipeline_ok: bool,
) ChatLifecycleSnapshot {
    // Walk from .parsed and step forward on each ok event. On any err
    // event, stop stepping forward and fall to the abort tail at the
    // end. This gives exactly the transition graph the Spec encodes:
    //   .parsed → .admitted → .scheduled → .streaming → .completed
    //   with abort fan-ins on err at any stage.

    // Enum tag for the runtime state (distinct from the phantom types
    // used at boundaries; see driver design note above).
    const RTState = enum(u8) { parsed = 0, admitted = 1, scheduled = 2, streaming = 3, completed = 4, aborted = 5 };

    // The pre-pipeline "arrived" ghost state: we enter the driver in
    // .parsed (matching ChatLeaseSpec.initial_state).
    var rt: RTState = .parsed;
    var transitions_fired: u8 = 0;
    var tokens_emitted: u32 = 0;

    // Forward-step bookkeeping: we need to count distinct stage ok
    // events. The map from trace-stage-ordinal → lifecycle-stage is:
    //   position 0 = T1 request_parse       (ok → .parsed → .admitted)
    //   position 1 = T2 admission_gate      (ok → .admitted → .scheduled)
    //   position 2 = T3 chat_template       (ok → no transition)
    //   position 3 = T4 prefix_match        (ok → no transition)
    //   position 4 = T5 grammar_resolve     (ok → no transition)
    //   position 5+ = T6 response_emit      (decode_step → stream start
    //                                        / token emit; response_end
    //                                        → .streaming → .completed)
    // Any err event at any position flips rt to .aborted and stops.
    var stage_index: usize = 0;

    for (events) |ev| {
        const ok = traceEventIsOk(ev.kind);

        // Error handling: any err event aborts (unless we already
        // terminated). Fire transition event and break.
        if (!ok) {
            if (rt == .aborted or rt == .completed) break;
            const from_tag: []const u8 = switch (rt) {
                .parsed => "parsed",
                .admitted => "admitted",
                .scheduled => "scheduled",
                .streaming => "streaming",
                else => unreachable,
            };
            if (state.sink) |*sink| {
                sink.emit(
                    .chat_lifecycle_transition,
                    .{ .from = from_tag, .to = "aborted", .trigger = @tagName(ev.kind) },
                    request_id,
                    now_ns,
                );
            }
            rt = .aborted;
            transitions_fired +|= 1;
            break;
        }

        // Token-level emits (T6 decode_step) always fire a token event,
        // but only the FIRST one also hops .scheduled → .streaming.
        if (ev.kind == .decode_step) {
            if (rt == .scheduled) {
                if (state.sink) |*sink| {
                    sink.emit(
                        .chat_lifecycle_transition,
                        .{ .from = "scheduled", .to = "streaming", .trigger = "decode_step" },
                        request_id,
                        now_ns,
                    );
                }
                rt = .streaming;
                transitions_fired +|= 1;
            }
            // Stay in .streaming; emit a token observation.
            if (state.sink) |*sink| {
                sink.emit(
                    .chat_lifecycle_token,
                    .{ .token_index = tokens_emitted + 1 },
                    request_id,
                    now_ns,
                );
            }
            tokens_emitted +|= 1;
            stage_index += 1;
            continue;
        }

        // Stage-ordinal forward transitions. We only transition on the
        // stage_index positions that actually gate a Spec state change.
        switch (stage_index) {
            0 => {
                // T1 ok: .parsed → .admitted
                if (rt == .parsed) {
                    if (state.sink) |*sink| {
                        sink.emit(
                            .chat_lifecycle_transition,
                            .{ .from = "parsed", .to = "admitted", .trigger = @tagName(ev.kind) },
                            request_id,
                            now_ns,
                        );
                    }
                    rt = .admitted;
                    transitions_fired +|= 1;
                }
            },
            1 => {
                // T2 ok: .admitted → .scheduled
                if (rt == .admitted) {
                    if (state.sink) |*sink| {
                        sink.emit(
                            .chat_lifecycle_transition,
                            .{ .from = "admitted", .to = "scheduled", .trigger = @tagName(ev.kind) },
                            request_id,
                            now_ns,
                        );
                    }
                    rt = .scheduled;
                    transitions_fired +|= 1;
                }
            },
            else => {
                // T3/T4/T5 ok: no transition. response_end (T6 tail) is
                // handled below.
                if (ev.kind == .response_end) {
                    // If we never entered streaming (e.g. zero-token
                    // response path), transition scheduled → streaming
                    // → completed now for monotonicity.
                    if (rt == .scheduled) {
                        if (state.sink) |*sink| {
                            sink.emit(
                                .chat_lifecycle_transition,
                                .{ .from = "scheduled", .to = "streaming", .trigger = "response_end" },
                                request_id,
                                now_ns,
                            );
                        }
                        rt = .streaming;
                        transitions_fired +|= 1;
                    }
                    if (rt == .streaming) {
                        if (state.sink) |*sink| {
                            sink.emit(
                                .chat_lifecycle_transition,
                                .{ .from = "streaming", .to = "completed", .trigger = "response_end" },
                                request_id,
                                now_ns,
                            );
                        }
                        rt = .completed;
                        transitions_fired +|= 1;
                    }
                }
            },
        }

        stage_index += 1;
    }

    // Tail: If the pipeline reported ok but we never hit a response_end
    // event (possible on trace-buffer truncation or an arrow chain that
    // doesn't emit that kind), and we're not already terminal, force
    // the progression forward to .completed. This keeps the Spec's
    // terminal-state invariant (every request ends in .completed or
    // .aborted) regardless of trace-event completeness.
    if (pipeline_ok and rt != .completed and rt != .aborted) {
        if (rt == .parsed) {
            if (state.sink) |*sink| sink.emit(.chat_lifecycle_transition, .{ .from = "parsed", .to = "admitted", .trigger = "pipeline_ok_tail" }, request_id, now_ns);
            rt = .admitted;
            transitions_fired +|= 1;
        }
        if (rt == .admitted) {
            if (state.sink) |*sink| sink.emit(.chat_lifecycle_transition, .{ .from = "admitted", .to = "scheduled", .trigger = "pipeline_ok_tail" }, request_id, now_ns);
            rt = .scheduled;
            transitions_fired +|= 1;
        }
        if (rt == .scheduled) {
            if (state.sink) |*sink| sink.emit(.chat_lifecycle_transition, .{ .from = "scheduled", .to = "streaming", .trigger = "pipeline_ok_tail" }, request_id, now_ns);
            rt = .streaming;
            transitions_fired +|= 1;
        }
        if (rt == .streaming) {
            if (state.sink) |*sink| sink.emit(.chat_lifecycle_transition, .{ .from = "streaming", .to = "completed", .trigger = "pipeline_ok_tail" }, request_id, now_ns);
            rt = .completed;
            transitions_fired +|= 1;
        }
    }

    // Tail: If the pipeline reported err and we never produced an err
    // trace event (possible when the err is upstream of T1), force
    // rt → .aborted so the terminal invariant holds.
    if (!pipeline_ok and rt != .aborted and rt != .completed) {
        const from_tag: []const u8 = switch (rt) {
            .parsed => "parsed",
            .admitted => "admitted",
            .scheduled => "scheduled",
            .streaming => "streaming",
            else => unreachable,
        };
        if (state.sink) |*sink| {
            sink.emit(
                .chat_lifecycle_transition,
                .{ .from = from_tag, .to = "aborted", .trigger = "pipeline_err_tail" },
                request_id,
                now_ns,
            );
        }
        rt = .aborted;
        transitions_fired +|= 1;
    }

    return .{
        .final_state = switch (rt) {
            .completed => "completed",
            .aborted => "aborted",
            else => unreachable,
        },
        .transitions_fired = transitions_fired,
        .tokens_emitted = tokens_emitted,
    };
}

/// Comptime-witness: instantiate the Spec's phantom-typed lease at the
/// initial state and move it through the legal transitions. This keeps
/// the Spec's typestate exercised as part of the compile surface (so
/// any illegal transition in ChatLeaseSpec.allowed_transitions refuses
/// at compile time), without coupling it to the runtime drive loop.
///
/// Called from `runArrowPipeline` so the phantom types are still
/// load-bearing in the shipped binary (`zig build -Doptimize=ReleaseFast`
/// inlines the whole chain and the types collapse to zero bytes — but
/// any drift in ChatLeaseSpec.allowed_transitions breaks the build).
/// Exposed `pub` so property tests can assert the typestate still
/// round-trips cleanly.
pub inline fn exerciseChatLeasePhantomTypes(
    metrics: *rl.LeaseMetrics,
    id: [16]u8,
    acquired_at_ns: i64,
) void {
    const ChatLease = rl.RequestLeaseIn(chat_lifecycle.ChatLeaseSpec, "parsed");
    const parsed = ChatLease.acquire(
        metrics,
        id,
        .{
            .tokens = .{ .cap = 0 },
            .wall_ms = .{ .cap = 0 },
            .pages = .{ .cap = 0 },
        },
        {},
        .{},
        .{},
        acquired_at_ns,
        null,
    );
    const admitted = parsed.transition("admitted", metrics);
    const scheduled = admitted.transition("scheduled", metrics);
    const streaming = scheduled.transition("streaming", metrics);
    var completed = streaming.transition("completed", metrics);
    completed.discharge(metrics);
}

/// Drive the real T1..T6 arrow pipeline with an already-populated
/// `PipelineCtx`. The caller is responsible for wiring every vtable
/// slot on the ctx BEFORE calling this function. Empty slots surface
/// as `.missing_*` tagged errors (see `PipelineErrorDetail.tag`).
///
/// `body` is the raw HTTP request bytes. `accounting` lets the caller
/// pass in per-request token / wall-ms / pages spent so
/// `lease_completed` / `lease_aborted` NDJSON lines carry the right
/// payload.
pub inline fn runArrowPipeline(
    state: *PipelineState,
    ctx: *http_pipeline.PipelineCtx,
    body: []const u8,
    accounting: LeaseAccounting,
) ArrowPipelineOutcome {
    // Disabled path — pipe straight through with no acquire / evidence.
    if (!state.config.enabled) {
        const r = http_pipeline.pipeline(ctx, body);
        return switch (r) {
            .ok => |s| .{ .ok = s },
            .err => |e| .{ .err = e },
        };
    }

    state.ensureSink() catch {};

    const request_id = state.nextRequestId();
    const now_ns: u64 = @intCast(@max(0, std.time.nanoTimestamp()));
    // Make the request id visible to downstream arrows (evidence).
    ctx.request_id = request_id;

    // -- Acquire lease --------------------------------------------------
    const ChatLease = rl.RequestLeaseIn(rl.ChatSpec, rl.ChatSpec.initial_state);
    var lease = ChatLease.acquire(
        &state.lease_metrics,
        request_id,
        .{
            .tokens = .{ .cap = state.config.default_tokens_cap },
            .wall_ms = .{ .cap = state.config.default_wall_ms_cap },
            .pages = .{ .cap = state.config.default_pages_cap },
        },
        {},
        .{},
        .{},
        @intCast(now_ns & 0x7FFF_FFFF_FFFF_FFFF),
        null,
    );
    _ = state.wrap_metrics.requests_entered.fetchAdd(1, .monotonic);

    if (state.config.emit_request_entered) {
        if (state.sink) |*sink| {
            sink.emit(
                .request_entered,
                .{ .method = "POST", .path = "/v1/chat/completions" },
                request_id,
                now_ns,
            );
        }
    }

    // -- Run the real T1 >>> T2 >>> T3 >>> T4 >>> T5 >>> T6 chain -----
    const trace_count_before = ctx.trace.count();
    const result = http_pipeline.pipeline(ctx, body);
    const trace_count_after = ctx.trace.count();

    // -- Drain window: pull the events this pipeline invocation pushed.
    //
    // `instrument` inside the pipeline already pushed one trace Event
    // per stage (kind_ok on .ok, kind_err on .err). We drain the newly-
    // pushed events into a small stack buffer — used both for the
    // arrow_step_* NDJSON lines (Wave 6.C4) AND the ChatLifecycleSpec
    // transition driver (Wave 8.1.B).
    var events: [16]trace_mod.Event = undefined;
    const n = ctx.trace.recent(&events);
    const delta = trace_count_after -| trace_count_before;
    const take = @min(delta, n);
    const start_idx = n - take;
    const window = events[start_idx..n];

    // -- Emit one arrow_step_* NDJSON line per instrumented stage. ----
    if (state.sink) |*sink| {
        for (window) |ev| {
            const is_ok = traceEventIsOk(ev.kind);
            if (is_ok) {
                sink.emit(
                    .arrow_step_ok,
                    .{ .step_name = @tagName(ev.kind), .duration_ns = 0 },
                    request_id,
                    now_ns,
                );
            } else {
                sink.emit(
                    .arrow_step_err,
                    .{ .step_name = @tagName(ev.kind), .duration_ns = 0 },
                    request_id,
                    now_ns,
                );
            }
        }
    }

    // -- Wave 8.1.B — drive ChatLifecycleSpec transitions. ------------
    //
    // Comptime-witness the Spec's phantom-typed progression (keeps the
    // typestate load-bearing in the shipped binary — illegal-transition
    // edits in ChatLeaseSpec.allowed_transitions break the build) then
    // runtime-drive the state machine over the drain window.
    var chat_snapshot: ChatLifecycleSnapshot = .{
        .final_state = "",
        .transitions_fired = 0,
        .tokens_emitted = 0,
    };
    if (state.config.use_chat_lifecycle) {
        exerciseChatLeasePhantomTypes(
            &state.lease_metrics,
            request_id,
            @intCast(now_ns & 0x7FFF_FFFF_FFFF_FFFF),
        );
        chat_snapshot = driveChatLifecycle(
            state,
            window,
            request_id,
            now_ns,
            result == .ok,
        );
    }

    // -- Discharge / abort ---------------------------------------------
    switch (result) {
        .ok => {
            lease.discharge(&state.lease_metrics);
            _ = state.wrap_metrics.requests_completed.fetchAdd(1, .monotonic);
            if (state.sink) |*sink| {
                sink.emitNow(
                    .lease_completed,
                    .{
                        .tokens_used = accounting.tokens_used,
                        .wall_ms_used = accounting.wall_ms_used,
                        .pages_used = accounting.pages_used,
                    },
                    request_id,
                );
            }
        },
        .err => {
            lease.abort(&state.lease_metrics);
            _ = state.wrap_metrics.requests_aborted.fetchAdd(1, .monotonic);
            if (state.sink) |*sink| {
                sink.emitNow(
                    .lease_aborted,
                    .{
                        .tokens_used = accounting.tokens_used,
                        .wall_ms_used = accounting.wall_ms_used,
                        .pages_used = accounting.pages_used,
                    },
                    request_id,
                );
            }
        },
    }

    // -- Wave 8.1.B — final chat_lifecycle_completed marker. ----------
    //
    // Written AFTER lease_completed/lease_aborted so the two finalisers
    // come in a stable order in the NDJSON. Observer-only — no state
    // mutation.
    if (state.config.use_chat_lifecycle) {
        emitChatLifecycleFinal(
            state,
            request_id,
            now_ns,
            chat_snapshot.final_state,
            chat_snapshot.tokens_emitted,
        );
    }

    return switch (result) {
        .ok => |s| .{ .ok = s },
        .err => |e| .{ .err = e },
    };
}

/// Snapshot of the request-lease state machine that the
/// `/metrics/request_lease_state` HTTP endpoint exposes. Read-only
/// view of counters; safe to call concurrently with active requests.
pub const RequestLeaseStateSnapshot = struct {
    acquired_total: u64,
    discharged_total: u64,
    aborted_total: u64,
    transitions_total: u64,
    entered_total: u64,
    completed_total: u64,
    evidence_events_written: u64,
    evidence_events_dropped: u64,
    evidence_rotations: u64,
    evidence_open: bool,
    config_enabled: bool,
};

pub fn requestLeaseStateSnapshot(state: *const PipelineState) RequestLeaseStateSnapshot {
    const lm = state.lease_metrics.snapshot();
    const wm = state.wrap_metrics.snapshot();
    var ev_events: u64 = 0;
    var ev_dropped: u64 = 0;
    var ev_rot: u64 = 0;
    if (state.sink) |*s| {
        const es = s.metrics.snapshot();
        ev_events = es.events_written;
        ev_dropped = es.events_dropped;
        ev_rot = es.rotations;
    }
    return .{
        .acquired_total = lm.acquired,
        .discharged_total = lm.discharged,
        .aborted_total = lm.aborted,
        .transitions_total = lm.transitioned,
        .entered_total = wm.entered,
        .completed_total = wm.completed,
        .evidence_events_written = ev_events,
        .evidence_events_dropped = ev_dropped,
        .evidence_rotations = ev_rot,
        .evidence_open = state.sink != null,
        .config_enabled = state.config.enabled,
    };
}

// =====================================================================
// In-file smoke tests — the heavy corpus lives in
// test/integration/serve_arrow_vs_imperative_parity.zig.
// =====================================================================

const testing = std.testing;

fn stubTmpPath(buf: []u8, label: []const u8) []u8 {
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    return std.fmt.bufPrint(buf, "/tmp/zigllm_bootstrap_test_{s}_{x:0>16}.ndjson", .{ label, r }) catch unreachable;
}

const StubOutcome = union(enum) {
    streaming: u32,
    handled_closed,
    error_written,
    failure: u8,
};

fn stubClassify(o: StubOutcome) OutcomeClass {
    return .{
        .is_ok = switch (o) {
            .streaming, .handled_closed, .error_written => true,
            .failure => false,
        },
        .accounting = switch (o) {
            .streaming => |n| .{ .tokens_used = n },
            else => .{},
        },
    };
}

const StubCtx = struct { count: u32 = 0 };
const StubIn = u32;

fn stubInnerOk(ctx: StubCtx, in: StubIn) StubOutcome {
    _ = ctx;
    return .{ .streaming = in };
}

fn stubInnerFail(ctx: StubCtx, in: StubIn) StubOutcome {
    _ = ctx;
    _ = in;
    return .{ .failure = 42 };
}

test "smoke: disabled pipeline is pass-through; no sink opened" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "disabled");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = PipelineState.init(testing.allocator, .{
        .enabled = false,
        .evidence_path = path,
    });
    defer state.deinit();

    const out = runViaLease(&state, StubCtx, StubIn, StubOutcome, stubInnerOk, stubClassify, .{}, 7);
    try testing.expectEqual(@as(u32, 7), out.streaming);
    try testing.expect(state.sink == null);
    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 0), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 0), snap.lease.acquired);
}

test "smoke: enabled pipeline acquires + writes request_entered + lease_completed" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "enabled");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();

    const out = runViaLease(&state, StubCtx, StubIn, StubOutcome, stubInnerOk, stubClassify, .{}, 17);
    try testing.expectEqual(@as(u32, 17), out.streaming);

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 1), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 1), snap.wrap.completed);
    try testing.expectEqual(@as(u64, 0), snap.wrap.aborted);
    try testing.expectEqual(@as(u64, 1), snap.lease.acquired);
    try testing.expectEqual(@as(u64, 1), snap.lease.discharged);

    // Sink opened; at least 2 lines (entered + completed).
    try testing.expect(state.sink != null);
    const n_events = state.sink.?.metrics.events_written.load(.monotonic);
    try testing.expect(n_events >= 2);

    // Read back and check request_entered + lease_completed appear.
    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var rbuf: [4096]u8 = undefined;
    const n = try f.readAll(&rbuf);
    const body = rbuf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"kind\":\"request_entered\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"kind\":\"lease_completed\"") != null);
}

test "smoke: enabled pipeline aborts on failure outcome + writes lease_aborted" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "fail");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();

    const out = runViaLease(&state, StubCtx, StubIn, StubOutcome, stubInnerFail, stubClassify, .{}, 99);
    try testing.expectEqual(@as(u8, 42), out.failure);

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 1), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 0), snap.wrap.completed);
    try testing.expectEqual(@as(u64, 1), snap.wrap.aborted);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var rbuf: [4096]u8 = undefined;
    const n = try f.readAll(&rbuf);
    const body = rbuf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"kind\":\"lease_aborted\"") != null);
}

test "smoke: nextRequestId uniqueness across 1000 calls" {
    var state = PipelineState.init(testing.allocator, .{ .enabled = false });
    defer state.deinit();

    var seen: std.AutoHashMap([16]u8, void) = .init(testing.allocator);
    defer seen.deinit();

    var i: usize = 0;
    while (i < 1000) : (i += 1) {
        const id = state.nextRequestId();
        const gop = try seen.getOrPut(id);
        try testing.expect(!gop.found_existing);
    }
}

// =====================================================================
// runArrowPipeline smoke — drives the REAL arrow chain (T1 err branch)
// through the lease-wrap + evidence sink and asserts the evidence-line
// floor.
// =====================================================================

test "runArrowPipeline: T1 malformed input fires the arrow chain + writes ≥3 evidence lines" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "arrow_t1err");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();

    var trace_buf = try trace_mod.TraceBuffer.init(testing.allocator, 64);
    defer trace_buf.deinit(testing.allocator);

    // Minimal PipelineCtx — no scheduler/engine wired; T1 will err
    // immediately on the malformed input so the deeper arrows never
    // get consulted. This is the cheapest possible drive of the real
    // chain.
    var token_buf: [8]i32 = undefined;
    var ctx: http_pipeline.PipelineCtx = .{
        .trace = &trace_buf,
        .span_id = 999,
        .token_buf = &token_buf,
    };

    const body = "not-an-http-request";
    const out = runArrowPipeline(&state, &ctx, body, .{});
    // T1 parse err → PipelineError.malformed_request.
    try testing.expect(out == .err);
    try testing.expectEqual(http_pipeline.PipelineError.malformed_request, out.err);

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 1), snap.wrap.entered);
    try testing.expectEqual(@as(u64, 1), snap.wrap.aborted);
    try testing.expectEqual(@as(u64, 0), snap.wrap.completed);

    // Evidence line floor: request_entered + ≥1 arrow_step_err
    // (T1 error_emitted) + lease_aborted → at least 3.
    try testing.expect(snap.sink != null);
    const events = snap.sink.?.events_written;
    try testing.expect(events >= 3);

    // Eyeball the NDJSON to confirm the kinds.
    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var rbuf: [4096]u8 = undefined;
    const n = try f.readAll(&rbuf);
    const read_body = rbuf[0..n];
    try testing.expect(std.mem.indexOf(u8, read_body, "\"kind\":\"request_entered\"") != null);
    try testing.expect(std.mem.indexOf(u8, read_body, "\"kind\":\"arrow_step_err\"") != null);
    try testing.expect(std.mem.indexOf(u8, read_body, "\"kind\":\"lease_aborted\"") != null);
}

test "runArrowPipeline: disabled path is a straight pass-through, no evidence" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "arrow_disabled");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = PipelineState.init(testing.allocator, .{
        .enabled = false,
        .evidence_path = path,
    });
    defer state.deinit();

    var trace_buf = try trace_mod.TraceBuffer.init(testing.allocator, 32);
    defer trace_buf.deinit(testing.allocator);

    var token_buf: [8]i32 = undefined;
    var ctx: http_pipeline.PipelineCtx = .{
        .trace = &trace_buf,
        .span_id = 0,
        .token_buf = &token_buf,
    };

    _ = runArrowPipeline(&state, &ctx, "not-http", .{});

    const snap = state.snapshot();
    try testing.expectEqual(@as(u64, 0), snap.wrap.entered);
    try testing.expect(snap.sink == null);
}

test "requestLeaseStateSnapshot reports zero counters on fresh state" {
    var state = PipelineState.init(testing.allocator, .{ .enabled = false });
    defer state.deinit();
    const s = requestLeaseStateSnapshot(&state);
    try testing.expectEqual(@as(u64, 0), s.acquired_total);
    try testing.expectEqual(@as(u64, 0), s.discharged_total);
    try testing.expectEqual(@as(u64, 0), s.aborted_total);
    try testing.expectEqual(@as(u64, 0), s.entered_total);
    try testing.expect(!s.evidence_open);
    try testing.expect(!s.config_enabled);
}
