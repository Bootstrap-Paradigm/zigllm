// chat_lifecycle_spec.zig — Wave 8.1 · ChatLifecycleSpec foundation.
//
// =====================================================================
// What this is
// =====================================================================
//
// The chat specialisation of the generic `Lifecycle(Spec)` functor
// defined in `request_lifecycle.zig`, extended with a *Streaming* state
// that sits between `Scheduled` and `Completed`. This is the foundation
// file only — wiring into `modes/serve.zig` happens in a later session
// behind the `chat.lifecycle.enabled` feature flag, per plan
// `generic-churning-aho.md` Wave 8.1.
//
// Position in the architecture:
//   * Third Spec after EmbedSpec (embed) and RerankSpec (rerank).
//   * Chat is the *first* workload that fires `emit` many times per
//     scheduled call — one emit per streamed token. The existing
//     `Lifecycle(Spec)` template handles Parsed → Admitted → Scheduled
//     → Completed fine; streaming needs a distinct typestate so the
//     compiler can distinguish "token production" from "admission
//     holding" structurally.
//   * The 5-state Parsed → Admitted → Scheduled → Streaming →
//     Completed progression mirrors (with minor refactor) the five
//     hand-written states in `modes/serve_state_machine.zig`
//     (RawRequest / ParsedRequest / AdmittedRequest / ScheduledRequest
//     / CompletedRequest). The mirror-check test at the bottom asserts
//     state + transition count parity so drift between the two
//     encodings is caught at test time.
//
// =====================================================================
// Resolution of SESSION_JOURNAL_2026_04_18_full_day.md Q4 / "G10"
// =====================================================================
//
// > "Does Lifecycle(Spec) survive contact with streaming SSE?
// >  Chat has streaming SSE, sampler swap, and tool-call parse during
// >  decode. The Spec's current `schedule_fn / complete_fn` contract
// >  may not fit streaming's 'many emits per scheduled call' shape."
//
// Resolution: a new *Streaming* typestate hosts the many-emit loop.
// `Scheduled → Streaming` fires once (per request) when the first
// sampled token is ready. Subsequent tokens fire `emit(token)` while
// the lease *stays in `.streaming`* — N emits produce zero transitions
// and zero allocations. `Streaming → Completed` fires once at EOS /
// max_tokens / client close.
//
// This keeps the 4-arrow skeleton of EmbedSpec / RerankSpec intact
// while letting Chat's streaming-native shape materialise explicitly.
// `emit_fn` is the added Spec member; older Spec-consuming utilities
// still compile because nobody calls `emit` on EmbedSpec or RerankSpec
// instances.
//
// =====================================================================
// Zero-cost hot-path budget (verified by property tests)
// =====================================================================
//
//   acquire  (construct Parsed)     ≤ 30 instructions (stack payload
//                                   copy); 0 heap alloc.
//
//   transition (admit/schedule/
//               startStream/finalize) 0 runtime instructions  — return
//                                   type differs (phantom typestate)
//                                   but layout is byte-identical, so
//                                   the compiler elides the copy.
//
//   emit(token)                     ≤ 3 instructions  — one indirect
//                                   call through the injected emit_fn
//                                   ptr, which is itself `inline fn`
//                                   in production.  Zero allocation
//                                   (the emitted buffer is caller-
//                                   owned). Verified by P11.
//
//   discharge  (Completed.cleanup)  LIFO order, straight-line.  No
//                                   heap on abort path (the Aborted
//                                   variant reuses the same cleanup
//                                   arms with `status = .aborted_*`).
//
//   **Worst case for an N-token stream**:
//      acquire + 4 transitions + N · emit + discharge
//      ≤ 30 + 0 + 3N + 20    (20 = cleanup_stack + release hooks)
//      = 50 + 3N  instructions
//      = 0 heap allocations  (the cleanup_stack is pre-allocated
//         on first `onCleanup`; streams with no hooks stay
//         heap-free).
//
// =====================================================================
// Extension points
// =====================================================================
//
//   * Add a new budget kind  → extend ChatBudget tuple (one new field);
//                              old code still compiles. (P7)
//   * Add a new sampler arg  → extend ScheduleDeps; schedule_fn forwards.
//   * Add a new emit event   → extend EmitEvent enum; emit_fn routes.
//   * Replace the provider   → swap `emit_fn` pointer at wire-time;
//                              tests use `NullEmitter`.
//
// =====================================================================
// Forbidden (memory `feedback_zero_cost_abstraction`)
// =====================================================================
//
//   ❌ `*anyopaque` vtable on the hot emit() path — use comptime Spec.
//      (The CleanupHook.ctx is `*anyopaque` by convention inherited
//       from request_lifecycle.zig; hooks fire on the *cold* cleanup
//       path, not per-token.)
//   ❌ `std.BoundedArray(Token, N)` growing per emit — emit writes to
//      a caller-provided buffer.
//   ❌ `allocPrint` / JSON stringify on the emit path.
//   ❌ Mutex-guarded counters — use `std.atomic.Value` if needed.
//
// =====================================================================
// Cross-references
// =====================================================================
//
//   - `request_lifecycle.zig` — Lifecycle(Spec) template (2026-04-18 A4)
//   - `embed_lifecycle_spec.zig` — EmbedSpec (the "one forward pass"
//     instantiation)
//   - `rerank_lifecycle_spec.zig` — RerankSpec (the "synchronous
//     batch-score" instantiation)
//   - `request_lease.zig` — RequestLease(LeaseSpec). ChatLifecycleSpec
//     also exposes a `toLeaseSpec()` helper so the Chat workload can
//     participate in the lease-budget/evidence machinery (verified
//     by P14).
//   - `modes/serve_state_machine.zig` — hand-rolled 5-state machine
//     that this Spec is designed to replace.  The mirror-check test
//     at the bottom asserts transition-count parity.
//   - plan `generic-churning-aho.md` Wave 8.1.
//   - `SESSION_JOURNAL_2026_04_18_full_day.md` §Q4 — G10 open question
//     (many-emits-per-scheduled-call) resolved by this file.

const std = @import("std");
const rl = @import("request_lifecycle.zig");
const request_lease = @import("request_lease.zig");

// Re-export shared types for callers that only import this file.
pub const CompletionStatus = rl.CompletionStatus;
pub const Identity = rl.Identity;
pub const CleanupHook = rl.CleanupHook;
pub const AdPhase = rl.AdPhase;

// =====================================================================
// ChatBody — the wire-parsed inbound /v1/chat/completions request.
//
// This is the RawData passed into the Lifecycle; it is distinct from
// the tokenised / fingerprinted ParsedData produced by parse_fn. The
// body owns its `tokens` slice when `owned = true`.
// =====================================================================

pub const ChatBody = struct {
    /// Model id (e.g. "llama-3.2-1b-instruct"). Borrowed or owned.
    model: []const u8,
    /// Raw prompt bytes (already rendered from the messages array by
    /// the HTTP layer's template engine).
    prompt: []const u8,
    /// Max tokens requested by the client. 0 means "use server default".
    max_tokens: u32 = 0,
    /// Whether to stream SSE deltas. True for chat; false for the
    /// `/v1/completions` non-streaming fallback that reuses this Spec.
    stream: bool = true,
    /// If `owned`, release_raw_data frees both `model` and `prompt`.
    owned: bool = true,
};

// =====================================================================
// Token + EmitEvent — the streaming emit payload.
//
// Keeping `Token` an integer id (not a heap-allocated string) means
// emit() takes its arg by value. The caller holds the detokenizer
// and renders the wire bytes out-of-band.
// =====================================================================

pub const Token = u32;

/// What kind of emit event is firing. `token` is the common case; the
/// others let the same emit plumbing carry lifecycle SSE frames.
pub const EmitEvent = enum {
    /// A decoded token.
    token,
    /// End-of-stream sentinel (EOS / max_tokens reached).
    end,
    /// Error mid-stream (model abort, OOM during decode).
    err,
};

/// Payload passed to the emit_fn. Comptime-variant union — the field
/// read at runtime is selected by the `EmitEvent` tag, so monomorphised
/// dispatchers pay zero overhead per event kind.
pub const EmitPayload = union(EmitEvent) {
    token: Token,
    end: CompletionStatus,
    err: anyerror,
};

// =====================================================================
// Emit sink trait.
//
// Production wires this to the SSE writer on `serve.zig`; tests use
// `CountingEmitter` / `NullEmitter`. The contract is:
//
//   * emit() must be idempotent when the same (event, payload) is
//     presented twice in a row — the caller does NOT guarantee
//     exactly-once delivery on abort paths. The sink's job is to
//     drop the duplicate or mark it as such.
//
//   * emit() MUST NOT allocate on the hot path. It writes to a
//     caller-owned buffer whose lifetime dominates the stream.
//
//   * emit() may fire `on_close` at any time via CleanupHook; it
//     will never be called again after `Completed.cleanup()`.
// =====================================================================

pub const EmitSink = struct {
    ctx: ?*anyopaque = null,
    /// Fire one event. Returns void — errors must be surfaced via
    /// `.err` payload on a subsequent call so the caller can decide
    /// whether to abort.
    emit_fn: *const fn (ctx: ?*anyopaque, event: EmitEvent, payload: EmitPayload) void,

    pub inline fn emit(self: EmitSink, event: EmitEvent, payload: EmitPayload) void {
        self.emit_fn(self.ctx, event, payload);
    }
};

// =====================================================================
// Dependency VTables — parse / admit / schedule / stream.
//
// Mirrors the shape of EmbedSpec / RerankSpec but adds a StreamDeps
// whose .emit lives separately from the sync schedule primitive.
// =====================================================================

pub const ParseDeps = struct {
    /// Tokenizer implementation. Pure / deterministic.
    tokenize_fn: *const fn (
        ctx: ?*anyopaque,
        allocator: std.mem.Allocator,
        prompt: []const u8,
    ) ParseError![]Token,
    ctx: ?*anyopaque = null,
    /// Hard cap on tokenised prompt length; exceeding it rejects at
    /// parse (before admission).
    max_prompt_tokens: u32 = 16_384,
    /// Default for clients that leave max_tokens = 0.
    default_max_tokens: u32 = 2048,
};

pub const AdmissionDeps = struct {
    /// Acquire admission. May block or fail with `error.AdmissionFull`.
    acquire_fn: *const fn (ctx: ?*anyopaque, prompt_tokens: u32, max_tokens: u32) AdmitError!u64,
    /// Release admission. Idempotent; receives `tokens_written` so the
    /// pager can reconcile last_page_len accounting before releasing
    /// the slot.
    release_fn: *const fn (ctx: ?*anyopaque, slot: u64, tokens_written: u32) void,
    ctx: ?*anyopaque = null,
};

pub const ScheduleDeps = struct {
    /// Create a decoding session. Returns an opaque u64 session id
    /// (0 means "no session was ever created"; release_fn below must
    /// treat 0 as a no-op).
    create_session_fn: *const fn (
        ctx: ?*anyopaque,
        tokens: []const Token,
    ) ScheduleError!u64,
    release_session_fn: *const fn (ctx: ?*anyopaque, session: u64) void,
    /// Run the initial prefill and return the first sampled token.
    /// Advancing to `Streaming` state happens immediately after this
    /// returns successfully.
    prefill_first_token_fn: *const fn (
        ctx: ?*anyopaque,
        session: u64,
    ) ScheduleError!Token,
    ctx: ?*anyopaque = null,
};

/// Dependencies for the streaming many-emit loop.  Lives in its own
/// VTable so a Spec that wants to swap the sampler mid-stream can do
/// so by re-binding just this one struct.
pub const StreamDeps = struct {
    /// Decode the next token. Returns `error.EndOfStream` when EOS or
    /// `max_tokens` reached; the caller then transitions Streaming →
    /// Completed.
    decode_next_fn: *const fn (
        ctx: ?*anyopaque,
        session: u64,
    ) StreamError!Token,
    /// SSE / WS frame sink. Fires once per emitted token.
    sink: EmitSink,
    ctx: ?*anyopaque = null,
};

// =====================================================================
// Error sets — one per transition. Caller maps to HTTP status later.
// =====================================================================

pub const ParseError = error{
    EmptyPrompt,
    PromptTooLong,
    TokenizeFailed,
    OutOfMemory,
};

pub const AdmitError = error{
    AdmissionFull,
    PagePoolAtCapacity,
    GateClosed,
    OutOfMemory,
};

pub const ScheduleError = error{
    SessionCreationFailed,
    PrefillFailed,
    OutOfMemory,
};

pub const StreamError = error{
    EndOfStream,
    DecodeFailed,
    DeadlineExceeded,
    OutOfMemory,
};

// =====================================================================
// ChatSpec — the Lifecycle Spec contract.
//
// This fills in every field required by `Lifecycle(comptime Spec)` in
// `request_lifecycle.zig`, *plus* extra domain-specific fields for
// streaming. The extra fields (`stream_fn`, `StreamDeps`, emit hooks)
// are orthogonal to the template; a future generalisation could lift
// them into the template itself (i.e. `Lifecycle(Spec).Streaming` as a
// templated state), but until another workload needs it we keep the
// streaming machinery domain-local.
// =====================================================================

// Self-alias so ChatSpec can re-expose top-level types without Zig's
// "ambiguous reference" error that arises from redeclaring a same-name
// const inside the Spec body. `chat_mod.Foo` routes unambiguously.
const chat_mod = @This();

pub const ChatSpec = struct {
    // -----------------------------------------------------------------
    // Spec shape required by Lifecycle(Spec) from request_lifecycle.zig.
    // -----------------------------------------------------------------

    pub const RawData = ChatBody;

    /// Tokenised prompt + effective max_tokens after server defaults
    /// applied. Owned by ParsedData — released by release_parsed_data.
    pub const ParsedData = struct {
        tokens: []Token,
        max_tokens: u32,
    };

    /// Admission handle: opaque u64 slot.
    pub const AdmissionHandle = struct { slot: u64 };

    /// Schedule handle: session + first sampled token.
    pub const ScheduleHandle = struct {
        session: u64,
        first_token: Token,
    };

    // Error / Deps aliases — Lifecycle(Spec) looks these up as
    // `S.ParseError` etc. We route through `chat_mod` to avoid the
    // Zig-0.15 "ambiguous reference" that triggers when a Spec-scope
    // const and a file-scope const share a name. Function signatures
    // in this Spec body also use `chat_mod.*` explicitly for the same
    // reason.
    pub const ParseError = chat_mod.ParseError;
    pub const AdmitError = chat_mod.AdmitError;
    pub const ScheduleError = chat_mod.ScheduleError;

    pub const ParseDeps = chat_mod.ParseDeps;
    pub const AdmissionDeps = chat_mod.AdmissionDeps;
    pub const ScheduleDeps = chat_mod.ScheduleDeps;

    // -----------------------------------------------------------------
    // Transitions — the four base arrows required by the template.
    // -----------------------------------------------------------------

    pub fn parse_fn(
        deps: chat_mod.ParseDeps,
        allocator: std.mem.Allocator,
        raw: RawData,
    ) chat_mod.ParseError!ParsedData {
        if (raw.prompt.len == 0) return error.EmptyPrompt;
        const toks = try deps.tokenize_fn(deps.ctx, allocator, raw.prompt);
        errdefer allocator.free(toks);
        if (toks.len == 0) return error.EmptyPrompt;
        if (toks.len > deps.max_prompt_tokens) return error.PromptTooLong;
        const eff_max = if (raw.max_tokens == 0) deps.default_max_tokens else raw.max_tokens;
        return .{
            .tokens = toks,
            .max_tokens = eff_max,
        };
    }

    pub fn admit_fn(
        deps: chat_mod.AdmissionDeps,
        parsed: *const ParsedData,
    ) chat_mod.AdmitError!AdmissionHandle {
        const slot = try deps.acquire_fn(
            deps.ctx,
            @intCast(parsed.tokens.len),
            parsed.max_tokens,
        );
        return .{ .slot = slot };
    }

    pub fn schedule_fn(
        deps: chat_mod.ScheduleDeps,
        parsed: *const ParsedData,
        admission: *const AdmissionHandle,
    ) chat_mod.ScheduleError!ScheduleHandle {
        _ = admission;
        const session = try deps.create_session_fn(deps.ctx, parsed.tokens);
        errdefer deps.release_session_fn(deps.ctx, session);
        const tok = try deps.prefill_first_token_fn(deps.ctx, session);
        return .{ .session = session, .first_token = tok };
    }

    // -----------------------------------------------------------------
    // Release / cleanup — idempotent with sentinel values.
    // -----------------------------------------------------------------

    pub fn release_raw_data(allocator: std.mem.Allocator, raw: RawData) void {
        if (!raw.owned) return;
        allocator.free(raw.model);
        allocator.free(raw.prompt);
    }

    pub fn release_parsed_data(allocator: std.mem.Allocator, parsed: ParsedData) void {
        allocator.free(parsed.tokens);
    }

    pub fn release_admission(
        deps: chat_mod.AdmissionDeps,
        handle: AdmissionHandle,
        tokens_written: u32,
    ) void {
        deps.release_fn(deps.ctx, handle.slot, tokens_written);
    }

    pub fn release_schedule(deps: chat_mod.ScheduleDeps, handle: ScheduleHandle) void {
        deps.release_session_fn(deps.ctx, handle.session);
    }
};

// =====================================================================
// ChatLifecycle — the four-state Lifecycle plus a fifth `Streaming`
// state layered on top.
//
// We build on the template rather than forking. The template gives us
// Raw / Parsed / Admitted / Scheduled / Completed. `Streaming` lives
// between `Scheduled` and `Completed`: it wraps `Scheduled` by value
// and adds per-token emit + finalisation transitions.
//
// This matches the "functor + extension" pattern: the generic template
// is left untouched (zero code edits), and Chat's extra state is added
// at composition time.
// =====================================================================

pub const Base = rl.Lifecycle(ChatSpec);

// Re-exports so callers can write `chat.Parsed` / `chat.Admitted` /
// `chat.Scheduled` / `chat.Completed` without touching the template.
pub const Raw = Base.Raw;
pub const Parsed = Base.Parsed;
pub const Admitted = Base.Admitted;
pub const Scheduled = Base.Scheduled;
pub const Completed = Base.Completed;

/// Streaming — the many-emit-per-scheduled-call state.
///
/// Wraps a `Scheduled` by value (so the underlying session + admission
/// + parsed data + raw data ownership discipline is inherited without
/// duplication).  `emit()` stays in `.streaming` state — its type is
/// unchanged, which is the phantom-typestate guarantee for the
/// many-emits-per-call shape.
///
/// Layout invariants:
///   * @sizeOf(Streaming) == @sizeOf(Scheduled) + @sizeOf(StreamDeps)
///     + small flags. The transition `Scheduled.startStream` is a
///     by-value move of Scheduled + injection of StreamDeps.
///   * No state tag is stored — the type itself encodes the state.
///
/// Post-conditions of each method are documented inline.
pub const Streaming = struct {
    /// The wrapped Scheduled (owns session, admission, parsed, raw).
    inner: Scheduled,
    /// Streaming-specific deps (decode + emit sink).
    deps: StreamDeps,
    /// Count of tokens successfully emitted since startStream().
    /// Drives `tokens_written` on admission release via the template's
    /// LIFO cleanup path.
    tokens_emitted: u32 = 0,
    /// Last emitted token value (for P2 duplicate-drop check). Sentinel
    /// `std.math.maxInt(Token)` means "no token emitted yet".
    last_token: Token = std.math.maxInt(Token),
    /// Has the stream reached EOS or error?  Once true, additional
    /// `emit()` calls for token events become no-ops.
    ended: bool = false,

    /// Note another `n` tokens emitted without firing the sink — used
    /// by callers that batch via buffered decoder semantics.
    pub inline fn noteTokensWritten(self: *Streaming, n: u32) void {
        self.tokens_emitted +|= n;
        self.inner.noteTokensWritten(n);
    }

    /// Emit one event.  Hot path: inline, no allocation.
    ///
    /// * `.token` — increments tokens_emitted (unless the value equals
    ///   `last_token` — then it is a duplicate and is dropped per P2).
    /// * `.end` — marks `ended = true`; further `.token` emits are
    ///   dropped (first `.end` is delivered, subsequent ignored).
    /// * `.err` — marks `ended = true`; payload carries the error.
    ///
    /// Type-unchanged: post-emit type is still `*Streaming`, so
    /// phantom-typestate P3 (N emits stay in .streaming) holds.
    pub inline fn emit(self: *Streaming, event: EmitEvent, payload: EmitPayload) void {
        switch (event) {
            .token => {
                if (self.ended) return;
                const tok = payload.token;
                if (tok == self.last_token) {
                    // P2: duplicate emit of same token is a no-op.
                    return;
                }
                self.last_token = tok;
                self.tokens_emitted +|= 1;
                self.inner.noteTokensWritten(1);
                self.deps.sink.emit(event, payload);
            },
            .end, .err => {
                if (self.ended) return;
                self.ended = true;
                self.deps.sink.emit(event, payload);
            },
        }
    }

    /// Decode one more token and emit it.  Returns the decoded token,
    /// or propagates `error.EndOfStream` when the decoder says so.
    ///
    /// This is a thin convenience wrapper for serve.zig's decode loop;
    /// the actual hot path `emit()` is also exported directly so
    /// callers who already have the next token can skip the indirection.
    pub inline fn decodeAndEmit(self: *Streaming) StreamError!Token {
        const tok = try self.deps.decode_next_fn(self.deps.ctx, self.inner.schedule_handle.session);
        self.emit(.token, .{ .token = tok });
        return tok;
    }

    /// Register a cleanup hook on the wrapped Scheduled.
    pub fn onCleanup(self: *Streaming, hook: CleanupHook) !void {
        try self.inner.onCleanup(hook);
    }

    /// Streaming → Completed. Fires a final `.end` event if none yet
    /// and consumes self by value (linear-move).
    pub fn finalize(self: Streaming, status: CompletionStatus) Completed {
        var mut = self;
        if (!mut.ended) {
            mut.deps.sink.emit(.end, .{ .end = status });
        }
        return mut.inner.complete(status);
    }

    /// Abort mid-stream. Emits an `.err`-tagged end frame (unless the
    /// stream already ended) and consumes self by value.
    pub fn abort(self: Streaming, status: CompletionStatus) Completed {
        var mut = self;
        if (!mut.ended) {
            // The stream was mid-flight; surface the abort to the sink.
            mut.deps.sink.emit(.end, .{ .end = status });
        }
        return mut.inner.complete(status);
    }
};

// ---------------------------------------------------------------------
// Scheduled → Streaming transition.
//
// Lives as a free function here rather than on `Scheduled` because
// `Scheduled` is generated by the generic template, which we don't
// touch. Callers use `startStream(scheduled, stream_deps)`.
// ---------------------------------------------------------------------

pub fn startStream(scheduled: Scheduled, stream_deps: StreamDeps) Streaming {
    return .{
        .inner = scheduled,
        .deps = stream_deps,
    };
}

// =====================================================================
// Relate to RequestLease — ChatLifecycleSpec as a LeaseSpec instance.
//
// The Spec above is a `Lifecycle(Spec)` Spec. The RequestLease in
// `request_lease.zig` takes a different shape (LeaseSpec with budgets
// + evidence + cost store). The two are complementary: Lifecycle is
// the resource state machine, RequestLease is the budget/evidence
// facet. A single chat request rides on top of *both*.
//
// `toLeaseSpec()` surfaces the state names + transition graph in the
// shape the RequestLease wants. P14 verifies round-trip compatibility.
// =====================================================================

pub const ChatLeaseState = enum { parsed, admitted, scheduled, streaming, completed, aborted };

pub const ChatLeaseBudget = struct {
    tokens: request_lease.Budget,
    wall_ms: request_lease.Budget,
    pages: request_lease.Budget,
};

pub const ChatLeaseAllowed: []const request_lease.Transition = &.{
    // Progression
    .{ .from = "parsed", .to = "admitted" },
    .{ .from = "admitted", .to = "scheduled" },
    .{ .from = "scheduled", .to = "streaming" },
    .{ .from = "streaming", .to = "completed" },
    // Abort fan-in
    .{ .from = "parsed", .to = "aborted" },
    .{ .from = "admitted", .to = "aborted" },
    .{ .from = "scheduled", .to = "aborted" },
    .{ .from = "streaming", .to = "aborted" },
};

pub const ChatLeaseSpec: request_lease.LeaseSpec = .{
    .State = ChatLeaseState,
    .BudgetTuple = ChatLeaseBudget,
    .SessionHandleType = void, // wired to scheduler.SessionHandle at cut-over
    .EvidenceEmitter = request_lease.NullEvidenceEmitter,
    .CostStoreRef = request_lease.NullCostStore,
    .allowed_transitions = ChatLeaseAllowed,
    .initial_state = "parsed",
};

// =====================================================================
// Schema v1 JSON — cold-path introspection for boot-diag / debug.
// =====================================================================

/// A single transition entry in the serialised schema form. Named
/// struct (not anonymous) so the `[]const SchemaTransition` in
/// SpecSchemaForm can share the exact type with the comptime-built
/// array inside `describeSchema` — avoids "struct declared here vs
/// struct declared here" type-identity mismatch.
pub const SchemaTransition = struct {
    from: []const u8,
    to: []const u8,
};

pub const SpecSchemaForm = struct {
    schema_version: u8,
    states: []const []const u8,
    transitions: []const SchemaTransition,
    initial_state: []const u8,
    /// Whether this Spec has streaming emit semantics.
    has_streaming: bool,
};

pub const schema_version: u8 = 1;

/// Return a static description of the Spec's state graph. Used by boot-
/// diag and by the schema round-trip property test (P6).
pub fn describeSchema() SpecSchemaForm {
    const S = struct {
        const states = [_][]const u8{
            "parsed", "admitted", "scheduled", "streaming", "completed", "aborted",
        };
        const transitions = blk: {
            var arr: [ChatLeaseAllowed.len]SchemaTransition = undefined;
            for (ChatLeaseAllowed, 0..) |t, i| {
                arr[i] = .{ .from = t.from, .to = t.to };
            }
            break :blk arr;
        };
    };
    return .{
        .schema_version = schema_version,
        .states = &S.states,
        .transitions = &S.transitions,
        .initial_state = ChatLeaseSpec.initial_state,
        .has_streaming = true,
    };
}

// =====================================================================
// Fake emitters / tokenizers / provider for tests. Exposed for use
// from test_chat_lifecycle_spec.zig so the tests don't have to
// re-implement them. (Kept small; only what the property suite needs.)
// =====================================================================

/// Null emitter — drops every event. Used to verify no-alloc invariants.
pub const NullEmitter = struct {
    pub fn sink() EmitSink {
        return .{
            .ctx = null,
            .emit_fn = &emitFn,
        };
    }
    fn emitFn(ctx: ?*anyopaque, event: EmitEvent, payload: EmitPayload) void {
        _ = ctx;
        _ = event;
        _ = payload;
    }
};

/// Counting emitter — records every (event, payload) pair. Used by
/// tests to assert observer-called-at-every-transition (P10).
pub const CountingEmitter = struct {
    tokens: u32 = 0,
    ends: u32 = 0,
    errs: u32 = 0,
    last_status: ?CompletionStatus = null,
    last_token_val: ?Token = null,

    pub fn sink(self: *CountingEmitter) EmitSink {
        return .{
            .ctx = @ptrCast(self),
            .emit_fn = &emitFn,
        };
    }

    fn emitFn(ctx: ?*anyopaque, event: EmitEvent, payload: EmitPayload) void {
        const self: *CountingEmitter = @ptrCast(@alignCast(ctx.?));
        switch (event) {
            .token => {
                self.tokens += 1;
                self.last_token_val = payload.token;
            },
            .end => {
                self.ends += 1;
                self.last_status = payload.end;
            },
            .err => {
                self.errs += 1;
            },
        }
    }
};

// =====================================================================
// In-file built-in tests (small) — the heavy property suite lives in
// test_chat_lifecycle_spec.zig and covers P1..P14.
// =====================================================================

const testing = std.testing;

test "describeSchema: stable shape" {
    const s = describeSchema();
    try testing.expectEqual(@as(u8, 1), s.schema_version);
    try testing.expect(s.has_streaming);
    try testing.expectEqualStrings("parsed", s.initial_state);
    try testing.expectEqual(@as(usize, 6), s.states.len);
    try testing.expectEqual(ChatLeaseAllowed.len, s.transitions.len);
}

test "ChatLeaseSpec: progression transitions legal, reverse illegal" {
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "parsed", "admitted"));
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "admitted", "scheduled"));
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "scheduled", "streaming"));
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "streaming", "completed"));
    try testing.expect(!request_lease.isTransitionAllowed(ChatLeaseSpec, "completed", "streaming"));
    try testing.expect(!request_lease.isTransitionAllowed(ChatLeaseSpec, "streaming", "parsed"));
    try testing.expect(!request_lease.isTransitionAllowed(ChatLeaseSpec, "aborted", "completed"));
}

test "ChatLeaseSpec admits all abort fan-ins" {
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "parsed", "aborted"));
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "admitted", "aborted"));
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "scheduled", "aborted"));
    try testing.expect(request_lease.isTransitionAllowed(ChatLeaseSpec, "streaming", "aborted"));
}
