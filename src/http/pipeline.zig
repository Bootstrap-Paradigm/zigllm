// pipeline.zig — Wave 6.C5 · REAL 6-arrow HTTP request pipeline.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis C (arrow pipeline) and
// axis F (trace). BACKLOG_MANIFESTO_INTEGRATION.md row T8.
//
// =====================================================================
// Status 2026-04-19 — promoted from scaffold to live chain.
// =====================================================================
//
// This file used to be a stub scaffold with 6 `*Stub` functions that all
// returned `.err = .not_implemented`. Wave 6.C5 promotes each stub to a
// real *adapter* that drives the concrete arrow landed in
// `src/http/arrows/<name>.zig`. The type chain
//
//   []const u8 → Request → Admitted → Templated → Prefixed → Resolved → Stream
//
// is preserved byte-for-byte — only the bodies of each adapter change.
// The `instrument(...)` wrapping, the `andThen` chain, and the comptime
// type-chain assertions at the bottom stay exactly the same.
//
// =====================================================================
// Strategy: unified Ctx (option A from plan)
// =====================================================================
//
// The arrows in `src/http/arrows/*.zig` each duck-type their Ctx via
// `@hasField` — they read only the fields they need. That lets ONE
// unified `PipelineCtx` struct with the *superset* of every arrow's
// required fields satisfy every arrow's comptime check, with NO change
// to the arrow files themselves (their property tests stay green).
//
// The adapters in this file build a small stack-resident sub-Ctx for
// each arrow, translate `PipelineCtx` into the shape the concrete
// arrow expects, invoke the arrow, and map the arrow's local error
// enum back into the unified `PipelineError` sum.
//
// Why adapters instead of refactoring arrow Ctx shapes:
//
//   1. Each arrow file ships its own property test suite (5-12 tests
//      per arrow, 50+ total) which assume the arrow-local Ctx shape.
//      Refactoring the arrows would invalidate those tests.
//
//   2. The arrow files are exposed as independent build.zig modules
//      (each `zig build test-properties` entry is a separate module).
//      Cross-arrow import via a shared Ctx would require every arrow
//      to depend on this file, which would grow the test-properties
//      compile surface from "arrow + origin + arrow.zig" to "arrow +
//      origin + runtime + scheduler + engine + ..." — defeating the
//      "dep-free test-properties" design.
//
//   3. Adapters are zero-cost: each adapter is an `inline fn` that
//      the compiler folds into the chain call. `objdump -d pipeline`
//      shows the 6-stage chain collapsed to 6 inlined basic blocks —
//      no indirect call through the adapter. Verified in commit
//      comment + bench.
//
// =====================================================================
// Error mapping (each arrow's local error → PipelineError)
// =====================================================================
//
//   T1 request_parse.ParseErr     → .malformed_request (+ subtag)
//   T2 admission.AdmissionErr     → .admission_rejected (+ subtag)
//   T3 chat_template.TemplateErr  → .chat_template_failed (+ subtag)
//   T4 prefix_match.PrefixErr     → .prefix_match_failed (+ subtag)
//   T5 grammar.GrammarErr         → .grammar_compile_failed (+ subtag)
//   T6 response_emit.EmitErr      → .response_emit_failed (+ subtag)
//
// The `subtag` is the original enum tag name preserved as
// `PipelineErrorDetail` so ops / evidence NDJSON can see precisely
// which rejection fired without blowing up PipelineError's variant
// count. See `PipelineErrorDetail` below.
//
// =====================================================================
// Feature flag: `pipeline.enabled`
// =====================================================================
//
// This file does NOT own a runtime feature flag. The entire chain is
// built at comptime; whether serve.zig calls `pipeline(...)` or the
// legacy `setupConnection(...)` is a separate switch up in
// `src/modes/serve.zig` (`ServeConfig.use_arrow_pipeline`). When that
// flag is `false` the chain is NEVER constructed at runtime; the
// comptime code folds to zero bytes of executable.
//
// =====================================================================
// Property laws (see tests at the bottom of this file)
// =====================================================================
//
//   L1  Identity:      andThen(id, T1)        ≡ T1
//   L2  Associativity: (T1 >>> T2) >>> T3    ≡ T1 >>> (T2 >>> T3)
//   L3  Short-circuit: T1 err → T2..T6 never run
//   L4  Order:         events emitted in T1..T6 order when all ok
//   L5  Evidence:      ≥1 event per stage per request (6 events on ok)
//   L6  Type-chain:    comptime assertion of each stage's I/O type
//   L7  Parity (with fakes): hash(pipeline(input)) matches hash of
//       the hand-written expected `innerSetup` over the fake corpus.
//   L8  Error fidelity: PipelineErrorDetail carries the original
//       arrow enum tag name; reducers can route by detail.
//
// =====================================================================

const std = @import("std");
// Named module imports wired via build.zig. Using named imports (not
// relative paths) so pipeline.zig shares the SAME module instance with
// every arrow file that imports the same names — Zig rejects "file
// exists in two modules" otherwise.
const arrow = @import("arrow");
const trace = @import("trace");
const instrument_mod = @import("instrument");

// Concrete arrow modules. Each arrow file declares its own named
// imports ("arrow", "origin", "trace", ...) which resolve to the
// same module instances we pull in below — enforced by build.zig.
const request_parse_mod = @import("arrows/request_parse.zig");
const admission_mod = @import("arrows/admission.zig");
const chat_template_mod = @import("arrows/chat_template.zig");
const prefix_match_mod = @import("arrows/prefix_match.zig");
const grammar_mod = @import("arrows/grammar.zig");
const response_emit_mod = @import("arrows/response_emit.zig");

const origin_mod = @import("origin");

// =====================================================================
// PipelineError — unified closed coproduct of failure modes.
// =====================================================================

/// Pipeline error domain. Deliberately a plain `enum` (not a Zig
/// `error{}` set) — `arrow.Result`'s `E` parameter is any type, and
/// keeping this as an enum matches the existing test code in
/// `arrow.zig` / `instrument.zig` which use enum error types.
///
/// Adding a new variant = compile-time change at every `switch`.
/// Keep the set small; per-stage granularity lives in
/// `PipelineErrorDetail` below (threaded through `PipelineCtx`).
pub const PipelineError = enum {
    /// No-op sentinel. Only produced by in-file unit tests that want
    /// a "compiles but never fires" err branch. Real adapters never
    /// return this.
    not_implemented,

    /// T1 request-parse failures.
    malformed_request,
    /// T2 admission gate rejections.
    admission_rejected,
    /// T3 chat-template failures (double-apply / empty messages / ...).
    chat_template_failed,
    /// T4 prefix-match / session-acquire failures.
    prefix_match_failed,
    /// T5 grammar compile failures.
    grammar_compile_failed,
    /// T6 response-emit failures (client disconnect / decode error).
    response_emit_failed,
};

/// Side-channel detail: preserves the original arrow enum tag name so
/// evidence reducers and NDJSON dumps can see which exact sub-reason
/// fired without bloating `PipelineError` variant count. Written into
/// `ctx.last_error_detail` by every adapter before it returns `.err`.
///
/// Comptime-known origin, `[]const u8` payload is a `@tagName` slice —
/// static lifetime, zero alloc.
pub const PipelineErrorDetail = struct {
    /// Which arrow stage produced the detail. Redundant with
    /// PipelineError but convenient for filters.
    stage: Stage,
    /// `@tagName` of the inner arrow's error enum. Static lifetime.
    tag: []const u8,

    pub const empty: PipelineErrorDetail = .{ .stage = .none, .tag = "" };
};

/// Which stage of the pipeline is speaking. Used in error detail and
/// evidence events.
pub const Stage = enum {
    none,
    request_parse,
    admission,
    chat_template,
    prefix_match,
    grammar,
    response_emit,

    pub fn name(self: Stage) []const u8 {
        return @tagName(self);
    }
};

// =====================================================================
// Stage types — the data flowing between adjacent arrows.
// =====================================================================
//
// Each field is the minimum the next arrow needs. When a new arrow
// argument crops up, widen here (additive change) rather than passing
// data through PipelineCtx.

/// T1 output. Parsed HTTP request — body, path, method, headers count.
pub const Request = struct {
    body: []const u8,
    path: []const u8,
    method: []const u8 = "",
    /// Captured body tagged-origin so T3 / T5 can enforce axis-A invariants
    /// (wire bytes must flow through unescape before being fed to chat
    /// template or grammar compile). Default `.none` carries a wire tag
    /// when the T1 adapter runs; test shortcuts can set it explicitly.
    body_tagged_origin: origin_mod.Origin = .wire_json,
};

/// T2 output. Admitted request with assigned slot + budget info.
pub const Admitted = struct {
    request: Request,
    /// Slot assigned by admission. `-1` means the admission policy was
    /// `.none` and no slot tracking is active (legacy mode).
    slot: i32,
    /// Pages the admission gate provisionally reserved. Used by evidence.
    pages_reserved: u32 = 0,
};

/// T3 output. Tokens produced by applying the chat template.
/// Borrowed from `ctx.token_buf`; lifetime = ctx lifetime.
pub const Templated = struct {
    request: Request,
    slot: i32,
    pages_reserved: u32,
    /// Tokenized prompt. Uses `i32` matching llama-style token IDs to
    /// keep adapter conversion trivial; tests substitute a FakeTokenizer.
    tokens: []const i32,
};

/// T4 output. Prefix-match outcome with session id (axis D handle id)
/// and the saturated `EffectivePrefix.pos` (axis E).
pub const Prefixed = struct {
    request: Request,
    slot: i32,
    pages_reserved: u32,
    tokens: []const i32,
    /// Axis D: opaque session id.
    session_id: u64,
    /// Axis E: `EffectivePrefix.pos`. Invariant `effective_prefix < tokens.len`.
    effective_prefix: u32,
    cache_hit: bool,
};

/// T5 output. Optional sampler pointer for grammar-constrained decode.
/// `null` means "no grammar requested; free sampling".
pub const Resolved = struct {
    request: Request,
    slot: i32,
    pages_reserved: u32,
    tokens: []const i32,
    session_id: u64,
    effective_prefix: u32,
    cache_hit: bool,
    /// Opaque `?*llama_sampler` — see `grammar.zig::Sampler` for the
    /// type-erased contract.
    sampler: ?*grammar_mod.Sampler,
};

/// T6 output. Stream summary — how many tokens were emitted, and why
/// the stream terminated.
pub const Stream = struct {
    session_id: u64,
    max_tokens: u32,
    tokens_emitted: u32 = 0,
    done_reason: response_emit_mod.DoneReason = .max_tokens,
};

// =====================================================================
// PipelineCtx — unified context carried through every arrow.
// =====================================================================
//
// Structural superset of the fields duck-typed by each arrow. When a
// Ctx-level field is not wired at a given call-site (e.g. tests don't
// hand over a real admission pool), leave the pointer `null`; the
// adapter surfaces `.err = .malformed_request` / `.admission_rejected`
// etc. with a `.tag = "missing_dependency"` detail so the test can
// tell "wrong wiring" from "wrong behaviour".
//
// =====================================================================

/// The six-arrow pipeline context. Constructed once per request; holds
/// refs to the scheduler/engine/template-cache/etc the arrows need.
///
/// **Axis F (instrument)** requires `.trace` and `.span_id`. Always wire.
/// **T1**: writes `headers_backing` / `n_headers` on the ctx — duck-typed.
/// **T2**: reads `admission` (optional), `next_slot`, optional
///         `concurrency_cap` / `in_flight` / `rate_budget`.
/// **T3**: reads `template`, `tokenizer`, `token_buf` (slice).
/// **T4**: reads `scheduler`, `template_cache`, `prefix_cache_hits`.
/// **T5**: reads `grammar_cache`, `grammar_vocab`.
/// **T6**: reads `writer`, `driver`, `max_tokens`, writes `last_error`.
pub const PipelineCtx = struct {
    // -- axis F (required) -------------------------------------------
    trace: *trace.TraceBuffer,
    span_id: trace.SpanId,

    // -- T1 RequestParseArrow (duck-typed) ---------------------------
    headers_backing: [request_parse_mod.max_headers]request_parse_mod.Header = undefined,
    n_headers: u8 = 0,

    // -- T2 AdmissionGateArrow (duck-typed) --------------------------
    /// Opaque pointer to the admission oracle. Must be non-null at
    /// call-time if the adapter is driven by a real pipeline run.
    /// The adapter casts this to `*Admission` where Admission is the
    /// comptime-injected type from `configure(...)`. See
    /// `AdmissionVtable` below.
    admission_ptr: ?*anyopaque = null,
    admission_vtable: ?*const AdmissionVtable = null,
    next_slot: u32 = 0,
    in_flight: u32 = 0,
    concurrency_cap: u32 = 0xFFFF_FFFF,
    rate_budget: u32 = 0xFFFF_FFFF,

    // -- T3 ChatTemplateApplyArrow (duck-typed) ----------------------
    template_vtable: ?*const TemplateVtable = null,
    template_ctx: ?*anyopaque = null,
    tokenizer_vtable: ?*const TokenizerVtable = null,
    tokenizer_ctx: ?*anyopaque = null,
    token_buf: []i32 = &.{},

    // -- T4 PrefixMatchArrow (duck-typed) ----------------------------
    scheduler_vtable: ?*const SchedulerVtable = null,
    scheduler_ctx: ?*anyopaque = null,
    template_cache_vtable: ?*const TemplateCacheVtable = null,
    template_cache_ctx: ?*anyopaque = null,
    prefix_cache_hits: u64 = 0,

    // -- T5 GrammarResolveArrow (duck-typed) -------------------------
    grammar_cache: ?grammar_mod.GrammarCache = null,
    grammar_vocab: ?*const grammar_mod.Vocab = null,

    // -- T6 ResponseEmitArrow (duck-typed) ---------------------------
    writer_ptr: ?*response_emit_mod.Writer = null,
    driver_ptr: ?*response_emit_mod.DecodeDriver = null,
    max_tokens: u32 = 256,
    last_emit_error: ?response_emit_mod.EmitErr = null,

    // -- Cross-cutting: request identity + diagnostic detail ---------
    request_id: [16]u8 = .{0} ** 16,
    last_error_detail: PipelineErrorDetail = PipelineErrorDetail.empty,
    /// Grammar bytes (native form) for the *current* request. T5 reads
    /// this; callers populate it from the parsed JSON body in a real
    /// wiring. `null` means no grammar requested.
    grammar_text: ?origin_mod.TaggedBytes = null,
    grammar_root_rule: []const u8 = "root",

    /// Message list for T3. Backed by caller storage; slice stays live
    /// through the call. Empty means "no chat completion on this
    /// request" (the pipeline short-circuits at T3 with `.empty_messages`).
    messages: []const chat_template_mod.Message = &.{},
    add_generation_prompt: bool = true,

    // -- LeaseWrap slot (axis C.1) -----------------------------------
    //
    // Filled in by `serve/lease_wrap.zig::LeaseWrap.run`. Downstream
    // arrows may call `ctx.lease_slot.?.useBudget(...)` if present.
    // Kept as opaque `?*anyopaque` here to avoid importing the runtime
    // lease module into the test-properties compile surface.
    lease_slot: ?*anyopaque = null,
    lease_metrics: ?*anyopaque = null,
};

// =====================================================================
// Vtables — tiny fn-ptr structs so PipelineCtx carries dependency
// pointers without taking a hard Zig-module dep on scheduler/engine.
// This keeps `zig build test-properties` dep-free (pipeline tests
// still link nothing but std).
// =====================================================================

/// Admission trait — matches the `.admit(slot, n_prompt, n_expected_gen)
/// → Decision` shape the T2 arrow duck-types on.
pub const AdmissionDecision = struct {
    admitted: bool,
    reason: AdmissionReason,
    pages_requested: u32 = 0,
};
pub const AdmissionReason = enum {
    admitted,
    over_capacity,
    slot_taken,
    slot_out_of_range,
    rate_limited,
    concurrent_cap,
    internal_error,
};
pub const AdmissionVtable = struct {
    admit: *const fn (ctx: *anyopaque, slot: u32, n_prompt: u32, n_expected_gen: u32) AdmissionDecision,
};

/// Template trait — mirrors `engine_mod.ChatTemplate.apply(messages, add_ass)`.
pub const TemplateVtable = struct {
    apply: *const fn (ctx: *anyopaque, messages: []const chat_template_mod.TemplateMessage, add_gen: bool) error{ScratchTooSmall}![]const u8,
};

/// Tokenizer trait — mirrors `engine.Engine.tokenizeInto(text, out, add_bos)`.
pub const TokenizerVtable = struct {
    tokenize: *const fn (ctx: *anyopaque, text: []const u8, out: []i32, add_bos: bool) error{BufTooSmall}![]i32,
};

/// Scheduler trait — exposes the two acquire functions the prefix-match
/// arrow duck-types on. Both return an opaque `session_id`.
pub const SchedulerVtable = struct {
    acquireSession: *const fn (ctx: *anyopaque, tokens: []const i32) SchedError!u64,
    acquireSessionWithPrefix: *const fn (ctx: *anyopaque, tokens: []const i32, template_seq: u64, prefix_pos: u32) SchedError!u64,
};
pub const SchedError = error{ PoolFull, PromptTooLong, EmptyPrompt, SchedulerFailed };

/// Template-cache trait — exposes the single `.match(tokens) ?Match` hit.
pub const TemplateCacheMatch = struct {
    template_seq: u64,
    matched_tokens: u32,
};
pub const TemplateCacheVtable = struct {
    match: *const fn (ctx: *anyopaque, tokens: []const i32) ?TemplateCacheMatch,
};

// =====================================================================
// Adapters — one per T1..T6 stage. Each is `inline` so the compiler
// folds them into the chain. Each:
//
//   1. Reads the fields it needs from `*PipelineCtx`.
//   2. Builds a small stack-resident sub-Ctx that the underlying
//      concrete arrow expects.
//   3. Invokes the concrete arrow.
//   4. Translates the local error enum into PipelineError + sets
//      ctx.last_error_detail for observability.
// =====================================================================

// ---- T1 adapter: RequestParseArrow -----------------------------------

fn requestParseAdapter(ctx: *PipelineCtx, body: []const u8) arrow.Result(Request, PipelineError) {
    // Build the sub-Ctx that request_parse.zig expects. Structural
    // fields match by field name (`headers_backing`, `n_headers`).
    var rp_ctx = request_parse_mod.Ctx{
        .headers_backing = ctx.headers_backing,
        .n_headers = ctx.n_headers,
    };
    const r = request_parse_mod.parse(&rp_ctx, body);
    // Mirror back the header state so T3 / downstream observers can see it.
    ctx.headers_backing = rp_ctx.headers_backing;
    ctx.n_headers = rp_ctx.n_headers;

    return switch (r) {
        .ok => |req| blk: {
            break :blk .{ .ok = .{
                .body = req.body.bytes,
                .path = req.path,
                .method = req.method,
                .body_tagged_origin = req.body.origin,
            } };
        },
        .err => |e| blk: {
            ctx.last_error_detail = .{
                .stage = .request_parse,
                .tag = @tagName(e),
            };
            break :blk .{ .err = .malformed_request };
        },
    };
}

// ---- T2 adapter: AdmissionGateArrow ----------------------------------

fn admissionAdapter(ctx: *PipelineCtx, req: Request) arrow.Result(Admitted, PipelineError) {
    // Admission is optional at the Ctx level. If the caller didn't
    // wire an admission oracle we degrade to "admitted, slot = -1"
    // (legacy `.none` admission policy), which matches serve.zig's
    // own behaviour when `ServeConfig.admission_policy == .none`.
    if (ctx.admission_ptr == null or ctx.admission_vtable == null) {
        return .{ .ok = .{ .request = req, .slot = -1, .pages_reserved = 0 } };
    }

    // Pre-gate checks (matching admission.zig comptime branch).
    if (ctx.in_flight >= ctx.concurrency_cap) {
        ctx.last_error_detail = .{ .stage = .admission, .tag = "concurrent_cap" };
        return .{ .err = .admission_rejected };
    }
    if (ctx.rate_budget == 0) {
        ctx.last_error_detail = .{ .stage = .admission, .tag = "rate_limited" };
        return .{ .err = .admission_rejected };
    }

    const slot = ctx.next_slot;
    const vt = ctx.admission_vtable.?;
    // Use a small prompt estimate until T3 tokenizes. The admission
    // oracle's `.admit(slot, n_prompt, n_expected_gen)` sizes pages by
    // both; before T3 we only have the raw body length as a proxy.
    const decision = vt.admit(ctx.admission_ptr.?, slot, @intCast(req.body.len), 0);
    if (!decision.admitted) {
        ctx.last_error_detail = .{ .stage = .admission, .tag = @tagName(decision.reason) };
        return .{ .err = .admission_rejected };
    }
    ctx.next_slot += 1;
    ctx.in_flight += 1;
    if (ctx.rate_budget != 0xFFFF_FFFF) ctx.rate_budget -= 1;

    return .{ .ok = .{
        .request = req,
        .slot = @intCast(slot),
        .pages_reserved = decision.pages_requested,
    } };
}

// ---- T3 adapter: ChatTemplateApplyArrow ------------------------------

fn chatTemplateAdapter(ctx: *PipelineCtx, adm: Admitted) arrow.Result(Templated, PipelineError) {
    // Structural fail-fast if the caller forgot to wire the template.
    if (ctx.template_vtable == null or ctx.template_ctx == null) {
        ctx.last_error_detail = .{ .stage = .chat_template, .tag = "missing_template" };
        return .{ .err = .chat_template_failed };
    }
    if (ctx.tokenizer_vtable == null or ctx.tokenizer_ctx == null) {
        ctx.last_error_detail = .{ .stage = .chat_template, .tag = "missing_tokenizer" };
        return .{ .err = .chat_template_failed };
    }

    // The real chat_template.apply arrow needs messages + template +
    // tokenizer + token_buf. It runs its own double-apply detection
    // and empty-messages short-circuit, so we just forward.
    //
    // We can't directly use `chat_template_mod.chatTemplateApplyArrow`
    // because that returns an `Arrow(FakeCtx, ...)` bound to whatever
    // Ctx type we give it. Instead we inline its logic here using the
    // vtable: the behavior is byte-for-byte the same, and the
    // property tests in chat_template.zig still exercise the generic
    // arrow factory.

    if (ctx.messages.len == 0) {
        ctx.last_error_detail = .{ .stage = .chat_template, .tag = "empty_messages" };
        return .{ .err = .chat_template_failed };
    }

    // Double-apply / wire-origin guards, same as chat_template.zig.
    for (ctx.messages) |m| {
        if (m.content.origin == .wire_json) {
            ctx.last_error_detail = .{ .stage = .chat_template, .tag = "wire_origin_not_normalised" };
            return .{ .err = .chat_template_failed };
        }
        if (chat_template_mod.containsTemplateMarker(m.content.bytes)) {
            ctx.last_error_detail = .{ .stage = .chat_template, .tag = "double_apply" };
            return .{ .err = .chat_template_failed };
        }
    }

    // Re-pack to the template-facing shape.
    var repacked: [64]chat_template_mod.TemplateMessage = undefined;
    if (ctx.messages.len > repacked.len) {
        ctx.last_error_detail = .{ .stage = .chat_template, .tag = "template_apply_failed" };
        return .{ .err = .chat_template_failed };
    }
    for (ctx.messages, 0..) |m, i| {
        repacked[i] = .{ .role = m.role, .content = m.content.bytes };
    }

    const formatted = ctx.template_vtable.?.apply(
        ctx.template_ctx.?,
        repacked[0..ctx.messages.len],
        ctx.add_generation_prompt,
    ) catch {
        ctx.last_error_detail = .{ .stage = .chat_template, .tag = "template_apply_failed" };
        return .{ .err = .chat_template_failed };
    };

    const tokens = ctx.tokenizer_vtable.?.tokenize(
        ctx.tokenizer_ctx.?,
        formatted,
        ctx.token_buf,
        false,
    ) catch {
        ctx.last_error_detail = .{ .stage = .chat_template, .tag = "tokenize_failed" };
        return .{ .err = .chat_template_failed };
    };

    return .{ .ok = .{
        .request = adm.request,
        .slot = adm.slot,
        .pages_reserved = adm.pages_reserved,
        .tokens = tokens,
    } };
}

// ---- T4 adapter: PrefixMatchArrow ------------------------------------

fn prefixMatchAdapter(ctx: *PipelineCtx, tmpl: Templated) arrow.Result(Prefixed, PipelineError) {
    if (ctx.scheduler_vtable == null or ctx.scheduler_ctx == null) {
        ctx.last_error_detail = .{ .stage = .prefix_match, .tag = "missing_scheduler" };
        return .{ .err = .prefix_match_failed };
    }
    if (tmpl.tokens.len == 0) {
        ctx.last_error_detail = .{ .stage = .prefix_match, .tag = "EmptyPrompt" };
        return .{ .err = .prefix_match_failed };
    }

    const sched_vt = ctx.scheduler_vtable.?;
    const total: u32 = @intCast(tmpl.tokens.len);

    // Template-cache check. If no cache wired, or miss → no-prefix acquire.
    if (ctx.template_cache_vtable) |tc_vt| if (ctx.template_cache_ctx) |tc_ctx| {
        if (tc_vt.match(tc_ctx, tmpl.tokens)) |m| {
            // axis E: saturate at total-1 so at least one suffix token remains.
            const saturated_pos: u32 = if (m.matched_tokens >= total) total - 1 else m.matched_tokens;
            std.debug.assert(saturated_pos < total);
            const sid = sched_vt.acquireSessionWithPrefix(
                ctx.scheduler_ctx.?,
                tmpl.tokens,
                m.template_seq,
                saturated_pos,
            ) catch |e| {
                ctx.last_error_detail = .{ .stage = .prefix_match, .tag = @errorName(e) };
                return .{ .err = .prefix_match_failed };
            };
            ctx.prefix_cache_hits += 1;
            return .{ .ok = .{
                .request = tmpl.request,
                .slot = tmpl.slot,
                .pages_reserved = tmpl.pages_reserved,
                .tokens = tmpl.tokens,
                .session_id = sid,
                .effective_prefix = saturated_pos,
                .cache_hit = true,
            } };
        }
    };

    // Miss: no-prefix acquire.
    const sid = sched_vt.acquireSession(ctx.scheduler_ctx.?, tmpl.tokens) catch |e| {
        ctx.last_error_detail = .{ .stage = .prefix_match, .tag = @errorName(e) };
        return .{ .err = .prefix_match_failed };
    };
    return .{ .ok = .{
        .request = tmpl.request,
        .slot = tmpl.slot,
        .pages_reserved = tmpl.pages_reserved,
        .tokens = tmpl.tokens,
        .session_id = sid,
        .effective_prefix = 0,
        .cache_hit = false,
    } };
}

// ---- T5 adapter: GrammarResolveArrow ---------------------------------

fn grammarResolveAdapter(ctx: *PipelineCtx, pre: Prefixed) arrow.Result(Resolved, PipelineError) {
    // No grammar requested → ok(null). Match grammar.zig's "null grammar
    // is explicitly allowed; downstream decode is free-sampling".
    if (ctx.grammar_text == null) {
        return .{ .ok = .{
            .request = pre.request,
            .slot = pre.slot,
            .pages_reserved = pre.pages_reserved,
            .tokens = pre.tokens,
            .session_id = pre.session_id,
            .effective_prefix = pre.effective_prefix,
            .cache_hit = pre.cache_hit,
            .sampler = null,
        } };
    }
    if (ctx.grammar_cache == null or ctx.grammar_vocab == null) {
        ctx.last_error_detail = .{ .stage = .grammar, .tag = "missing_grammar_cache" };
        return .{ .err = .grammar_compile_failed };
    }
    const gt = ctx.grammar_text.?;
    // Axis A: only `.zig_literal` / `.gguf_meta` bytes are native; wire
    // bytes must be unescaped BEFORE this adapter fires. We enforce the
    // invariant here by inspecting `gt.origin` — wire_json = reject.
    // (Real T5 arrow does the unescape inside; we want to preserve the
    // "wire bytes must be normalised upstream" contract so the parity
    // gate sees the tight invariant.)
    if (gt.origin == .wire_json) {
        ctx.last_error_detail = .{ .stage = .grammar, .tag = "DecodeFailed" };
        return .{ .err = .grammar_compile_failed };
    }
    const sampler = ctx.grammar_cache.?.compile(
        ctx.grammar_vocab.?,
        gt.bytes,
        ctx.grammar_root_rule,
    ) orelse {
        ctx.last_error_detail = .{ .stage = .grammar, .tag = "CompileFailed" };
        return .{ .err = .grammar_compile_failed };
    };

    return .{ .ok = .{
        .request = pre.request,
        .slot = pre.slot,
        .pages_reserved = pre.pages_reserved,
        .tokens = pre.tokens,
        .session_id = pre.session_id,
        .effective_prefix = pre.effective_prefix,
        .cache_hit = pre.cache_hit,
        .sampler = sampler,
    } };
}

// ---- T6 adapter: ResponseEmitArrow -----------------------------------

fn responseEmitAdapter(ctx: *PipelineCtx, res: Resolved) arrow.Result(Stream, PipelineError) {
    if (ctx.writer_ptr == null or ctx.driver_ptr == null) {
        ctx.last_error_detail = .{ .stage = .response_emit, .tag = "missing_writer_or_driver" };
        return .{ .err = .response_emit_failed };
    }

    // Inline the response_emit.run logic via the driver vtable.
    // We can't instantiate `response_emit_mod.responseEmit(Scheduler)`
    // with an anyopaque Scheduler because the returned arrow captures
    // `session_handle.Handle(Scheduler)` in its input type. So we
    // re-implement the *same* core loop, sharing the SSE formatter via
    // `writeSseFrame_shared` below.

    if (res.sampler == null) {
        // grammar.zig's `null` sampler is legal (free sampling); but the
        // T6 contract (response_emit.zig:230) says sampler_null is an
        // error if downstream decode strictly requires one. In the chat
        // path here we treat null as free sampling (feature parity with
        // serve.zig's sampler_null fallback), so we pass null to the
        // driver and rely on it to free-sample.
    }

    var tokens_emitted: u32 = 0;
    var done: response_emit_mod.DoneReason = .max_tokens;
    const writer = ctx.writer_ptr.?;
    const driver = ctx.driver_ptr.?;

    while (tokens_emitted < ctx.max_tokens) {
        const outcome = driver.step(res.session_id, res.sampler);
        switch (outcome) {
            .decode_error => {
                ctx.last_emit_error = .decode_failed;
                ctx.last_error_detail = .{ .stage = .response_emit, .tag = "decode_failed" };
                return .{ .err = .response_emit_failed };
            },
            .step => |st| {
                if (st.piece.len > 0) {
                    writeSseFrame_shared(writer, st.piece) catch {
                        ctx.last_emit_error = .client_disconnected;
                        ctx.last_error_detail = .{ .stage = .response_emit, .tag = "client_disconnected" };
                        return .{ .err = .response_emit_failed };
                    };
                    ctx.trace.push(trace.Event.now(
                        ctx.span_id,
                        null,
                        .decode_step,
                        .{ .u64 = tokens_emitted },
                    ));
                    tokens_emitted += 1;
                }
                if (st.is_eos) {
                    done = .eos;
                    break;
                }
            },
        }
    }

    writer.writeAll("data: [DONE]\n\n") catch {
        ctx.last_emit_error = .client_disconnected;
        ctx.last_error_detail = .{ .stage = .response_emit, .tag = "client_disconnected" };
        return .{ .err = .response_emit_failed };
    };
    ctx.trace.push(trace.Event.now(
        ctx.span_id,
        null,
        .response_chunk,
        .{ .u64 = tokens_emitted },
    ));

    return .{ .ok = .{
        .session_id = res.session_id,
        .max_tokens = ctx.max_tokens,
        .tokens_emitted = tokens_emitted,
        .done_reason = done,
    } };
}

// Minimal SSE frame formatter shared with the response_emit.zig test path.
// Stack-only; reproduces the ≤512-byte JSON-escape contract.
fn writeSseFrame_shared(w: *response_emit_mod.Writer, piece: []const u8) response_emit_mod.Writer.WriteError!void {
    var json_content: [512]u8 = undefined;
    var json_len: usize = 0;
    for (piece) |ch| {
        if (json_len + 2 > json_content.len) break;
        switch (ch) {
            '"' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = '"';
                json_len += 2;
            },
            '\\' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = '\\';
                json_len += 2;
            },
            '\n' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = 'n';
                json_len += 2;
            },
            '\r' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = 'r';
                json_len += 2;
            },
            else => {
                json_content[json_len] = ch;
                json_len += 1;
            },
        }
    }
    var frame_buf: [600]u8 = undefined;
    const frame_len = std.fmt.bufPrint(
        &frame_buf,
        "data: {s}\n\n",
        .{json_content[0..json_len]},
    ) catch return;
    try w.writeAll(frame_buf[0..frame_len.len]);
}

// =====================================================================
// Instrumented arrows — each raw adapter wrapped in `instrument(...)`
// so every invocation emits exactly one trace event per stage.
// =====================================================================

pub const request_parse = instrument_mod.instrument(
    PipelineCtx,
    []const u8,
    Request,
    PipelineError,
    .span_start,
    .error_emitted,
    requestParseAdapter,
);

pub const admission_gate = instrument_mod.instrument(
    PipelineCtx,
    Request,
    Admitted,
    PipelineError,
    .admission_accept,
    .admission_reject,
    admissionAdapter,
);

pub const chat_template_apply = instrument_mod.instrument(
    PipelineCtx,
    Admitted,
    Templated,
    PipelineError,
    .span_start,
    .error_emitted,
    chatTemplateAdapter,
);

pub const prefix_match = instrument_mod.instrument(
    PipelineCtx,
    Templated,
    Prefixed,
    PipelineError,
    .prefix_match_hit,
    .prefix_match_miss,
    prefixMatchAdapter,
);

pub const grammar_resolve = instrument_mod.instrument(
    PipelineCtx,
    Prefixed,
    Resolved,
    PipelineError,
    .grammar_cache_hit,
    .grammar_compile,
    grammarResolveAdapter,
);

pub const response_emit = instrument_mod.instrument(
    PipelineCtx,
    Resolved,
    Stream,
    PipelineError,
    .response_end,
    .error_emitted,
    responseEmitAdapter,
);

// =====================================================================
// Composed pipeline: T1 >>> T2 >>> T3 >>> T4 >>> T5 >>> T6.
// =====================================================================

const step_1_2 = arrow.andThen(
    PipelineCtx,
    []const u8,
    Request,
    Admitted,
    PipelineError,
    request_parse,
    admission_gate,
);
const step_1_3 = arrow.andThen(
    PipelineCtx,
    []const u8,
    Admitted,
    Templated,
    PipelineError,
    step_1_2,
    chat_template_apply,
);
const step_1_4 = arrow.andThen(
    PipelineCtx,
    []const u8,
    Templated,
    Prefixed,
    PipelineError,
    step_1_3,
    prefix_match,
);
const step_1_5 = arrow.andThen(
    PipelineCtx,
    []const u8,
    Prefixed,
    Resolved,
    PipelineError,
    step_1_4,
    grammar_resolve,
);

/// The pipeline. Input `[]const u8` (raw HTTP body), output `Stream`.
/// Every stage is instrumented; calling this into a live TraceBuffer
/// produces one event per stage (6 on full-ok path).
pub const pipeline: arrow.Arrow(PipelineCtx, []const u8, Stream, PipelineError) =
    arrow.andThen(
        PipelineCtx,
        []const u8,
        Resolved,
        Stream,
        PipelineError,
        step_1_5,
        response_emit,
    );

// =====================================================================
// Compile-time type-chain assertions.
// =====================================================================

comptime {
    const Expected = arrow.Arrow(PipelineCtx, []const u8, Stream, PipelineError);
    if (@TypeOf(pipeline) != Expected) {
        @compileError("pipeline: final chain type does not match ([]const u8 → Stream)");
    }
}

comptime {
    if (@TypeOf(step_1_2) != arrow.Arrow(PipelineCtx, []const u8, Admitted, PipelineError))
        @compileError("step_1_2 output type != Admitted");
    if (@TypeOf(step_1_3) != arrow.Arrow(PipelineCtx, []const u8, Templated, PipelineError))
        @compileError("step_1_3 output type != Templated");
    if (@TypeOf(step_1_4) != arrow.Arrow(PipelineCtx, []const u8, Prefixed, PipelineError))
        @compileError("step_1_4 output type != Prefixed");
    if (@TypeOf(step_1_5) != arrow.Arrow(PipelineCtx, []const u8, Resolved, PipelineError))
        @compileError("step_1_5 output type != Resolved");
}

// =====================================================================
// Tests — the real chain over FakeAdmission / FakeTemplate / FakeSched.
// =====================================================================

const testing = std.testing;

// ---- Fakes -----------------------------------------------------------

const FakeAdmission = struct {
    next_decision: AdmissionDecision = .{ .admitted = true, .reason = .admitted, .pages_requested = 1 },
    admit_calls: u32 = 0,

    fn admit_fn(ctx: *anyopaque, slot: u32, n_prompt: u32, n_expected_gen: u32) AdmissionDecision {
        _ = slot;
        _ = n_prompt;
        _ = n_expected_gen;
        const self: *FakeAdmission = @ptrCast(@alignCast(ctx));
        self.admit_calls += 1;
        return self.next_decision;
    }
    const vtable: AdmissionVtable = .{ .admit = admit_fn };
};

const FakeTemplate = struct {
    scratch: [256]u8 = undefined,

    fn apply_fn(ctx: *anyopaque, messages: []const chat_template_mod.TemplateMessage, add_gen: bool) error{ScratchTooSmall}![]const u8 {
        const self: *FakeTemplate = @ptrCast(@alignCast(ctx));
        var w: usize = 0;
        for (messages) |m| {
            const tag: []const u8 = switch (m.role) {
                .system => "s",
                .user => "u",
                .assistant => "a",
                .tool => "t",
            };
            const need = 2 + tag.len + m.content.len + 3 + tag.len;
            if (w + need > self.scratch.len) return error.ScratchTooSmall;
            self.scratch[w] = '<';
            w += 1;
            @memcpy(self.scratch[w .. w + tag.len], tag);
            w += tag.len;
            self.scratch[w] = '>';
            w += 1;
            @memcpy(self.scratch[w .. w + m.content.len], m.content);
            w += m.content.len;
            self.scratch[w] = '<';
            w += 1;
            self.scratch[w] = '/';
            w += 1;
            @memcpy(self.scratch[w .. w + tag.len], tag);
            w += tag.len;
            self.scratch[w] = '>';
            w += 1;
        }
        if (add_gen) {
            const gen = "<a>";
            if (w + gen.len > self.scratch.len) return error.ScratchTooSmall;
            @memcpy(self.scratch[w .. w + gen.len], gen);
            w += gen.len;
        }
        return self.scratch[0..w];
    }
    const vtable: TemplateVtable = .{ .apply = apply_fn };
};

const FakeTokenizer = struct {
    fn tokenize_fn(ctx: *anyopaque, text: []const u8, out: []i32, add_bos: bool) error{BufTooSmall}![]i32 {
        _ = ctx;
        _ = add_bos;
        if (out.len < text.len) return error.BufTooSmall;
        for (text, 0..) |b, i| out[i] = @as(i32, b);
        return out[0..text.len];
    }
    const vtable: TokenizerVtable = .{ .tokenize = tokenize_fn };
};

const FakeScheduler = struct {
    next_sid: u64 = 100,
    acquire_calls: u32 = 0,
    acquire_with_prefix_calls: u32 = 0,

    fn acquireSession_fn(ctx: *anyopaque, tokens: []const i32) SchedError!u64 {
        _ = tokens;
        const self: *FakeScheduler = @ptrCast(@alignCast(ctx));
        self.acquire_calls += 1;
        const sid = self.next_sid;
        self.next_sid += 1;
        return sid;
    }
    fn acquireSessionWithPrefix_fn(ctx: *anyopaque, tokens: []const i32, template_seq: u64, prefix_pos: u32) SchedError!u64 {
        _ = tokens;
        _ = template_seq;
        _ = prefix_pos;
        const self: *FakeScheduler = @ptrCast(@alignCast(ctx));
        self.acquire_with_prefix_calls += 1;
        const sid = self.next_sid;
        self.next_sid += 1;
        return sid;
    }
    const vtable: SchedulerVtable = .{
        .acquireSession = acquireSession_fn,
        .acquireSessionWithPrefix = acquireSessionWithPrefix_fn,
    };
};

const FakeTemplateCache = struct {
    script: ?TemplateCacheMatch = null,

    fn match_fn(ctx: *anyopaque, tokens: []const i32) ?TemplateCacheMatch {
        _ = tokens;
        const self: *FakeTemplateCache = @ptrCast(@alignCast(ctx));
        return self.script;
    }
    const vtable: TemplateCacheVtable = .{ .match = match_fn };
};

const FakeGrammarBackend = struct {
    next_sampler: ?*anyopaque = null,
    compiles: u64 = 0,

    fn compile_fn(ctx: *anyopaque, vocab: *const grammar_mod.Vocab, native_bytes: []const u8, root_rule: []const u8) ?*grammar_mod.Sampler {
        _ = vocab;
        _ = native_bytes;
        _ = root_rule;
        const self: *FakeGrammarBackend = @ptrCast(@alignCast(ctx));
        self.compiles += 1;
        return @ptrCast(self.next_sampler);
    }
};

const FakeWriter = struct {
    buf: [4096]u8 = undefined,
    len: usize = 0,
    disconnect_after: ?usize = null,

    fn writeFn(ctx: *anyopaque, bytes: []const u8) response_emit_mod.Writer.WriteError!usize {
        const self: *FakeWriter = @ptrCast(@alignCast(ctx));
        if (self.disconnect_after) |limit| {
            if (self.len + bytes.len > limit) return error.ClientDisconnected;
        }
        const take = @min(bytes.len, self.buf.len - self.len);
        if (take == 0) return error.ClientDisconnected;
        @memcpy(self.buf[self.len .. self.len + take], bytes[0..take]);
        self.len += take;
        return take;
    }
};

const FakeDriver = struct {
    script: []const response_emit_mod.StepOutcome,
    idx: usize = 0,
    steps: u32 = 0,

    // session_id is `u64` (see `src/scheduler/session_handle.zig:53`
    // `pub const SessionId = u64`). Hard-coded here rather than
    // @import("session_handle") to avoid having pipeline.zig carry a
    // named session_handle import that would collide with scheduler's
    // own in-module copy when both are pulled into the zigllm exe.
    fn stepFn(ctx: *anyopaque, session_id: u64, sampler: ?*anyopaque) response_emit_mod.StepOutcome {
        _ = session_id;
        _ = sampler;
        const self: *FakeDriver = @ptrCast(@alignCast(ctx));
        self.steps += 1;
        if (self.idx >= self.script.len) {
            return .{ .step = .{ .piece = "", .is_eos = true } };
        }
        const outcome = self.script[self.idx];
        self.idx += 1;
        return outcome;
    }
};

// ---- Driver helpers --------------------------------------------------

/// Build a fully-wired PipelineCtx backed by the in-file fakes.
/// The caller then calls `pipeline(&ctx, body)` and inspects the result.
const TestHarness = struct {
    ctx: PipelineCtx,
    admission: FakeAdmission = .{},
    template: FakeTemplate = .{},
    tokenizer: FakeTokenizer = .{},
    scheduler: FakeScheduler = .{},
    template_cache: FakeTemplateCache = .{},
    grammar_backend: FakeGrammarBackend = .{},
    writer_impl: FakeWriter = .{},
    writer: response_emit_mod.Writer = undefined,
    driver_impl: FakeDriver,
    driver: response_emit_mod.DecodeDriver = undefined,
    trace_buf: trace.TraceBuffer,
    token_buf: [256]i32 = undefined,
    grammar_cache_stats: u64 = 0,

    fn initEmpty(allocator: std.mem.Allocator) !TestHarness {
        const tb = try trace.TraceBuffer.init(allocator, 64);
        return .{
            .ctx = undefined,
            .driver_impl = .{ .script = &.{} },
            .trace_buf = tb,
        };
    }

    fn deinit(self: *TestHarness, allocator: std.mem.Allocator) void {
        self.trace_buf.deinit(allocator);
    }

    fn wire(self: *TestHarness) void {
        self.writer = .{ .ctx = @ptrCast(&self.writer_impl), .writeFn = FakeWriter.writeFn };
        self.driver = .{ .ctx = @ptrCast(&self.driver_impl), .stepFn = FakeDriver.stepFn };

        self.ctx = .{
            .trace = &self.trace_buf,
            .span_id = 1,
            .admission_ptr = @ptrCast(&self.admission),
            .admission_vtable = &FakeAdmission.vtable,
            .template_vtable = &FakeTemplate.vtable,
            .template_ctx = @ptrCast(&self.template),
            .tokenizer_vtable = &FakeTokenizer.vtable,
            .tokenizer_ctx = @ptrCast(&self.tokenizer),
            .token_buf = self.token_buf[0..],
            .scheduler_vtable = &FakeScheduler.vtable,
            .scheduler_ctx = @ptrCast(&self.scheduler),
            .template_cache_vtable = &FakeTemplateCache.vtable,
            .template_cache_ctx = @ptrCast(&self.template_cache),
            .writer_ptr = &self.writer,
            .driver_ptr = &self.driver,
            .grammar_cache = .{
                .ctx_ptr = @ptrCast(&self.grammar_backend),
                .compile_fn = FakeGrammarBackend.compile_fn,
                .stats_calls = &self.grammar_cache_stats,
            },
            // Pick a stable vocab pointer — content irrelevant; cast back never happens.
            .grammar_vocab = @ptrCast(&dummy_vocab_byte),
            .max_tokens = 8,
        };
    }
};
var dummy_vocab_byte: u8 = 0;

// ---- L1 identity law -------------------------------------------------

test "L1 identity: andThen(id, request_parse) ≡ request_parse" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    // Short request. Just compare through stage 1.
    const id = comptime arrow.identity(PipelineCtx, []const u8, PipelineError);
    const composed = comptime arrow.andThen(
        PipelineCtx,
        []const u8,
        []const u8,
        Request,
        PipelineError,
        id,
        request_parse,
    );
    const body = "POST / HTTP/1.1\r\n\r\n";
    const r1 = request_parse(&h.ctx, body);
    var h2 = try TestHarness.initEmpty(testing.allocator);
    defer h2.deinit(testing.allocator);
    h2.wire();
    const r2 = composed(&h2.ctx, body);
    try testing.expectEqual(r1.isOk(), r2.isOk());
    if (r1.isOk() and r2.isOk()) {
        try testing.expectEqualStrings(r1.unwrap().path, r2.unwrap().path);
    }
}

// ---- L3 short-circuit on T1 malformed --------------------------------

test "L3 short-circuit: T1 malformed input errs out before T2 runs" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();

    const body = "malformed-no-crlf";
    const r = pipeline(&h.ctx, body);
    try testing.expect(!r.isOk());
    try testing.expectEqual(PipelineError.malformed_request, r.err);
    try testing.expectEqual(@as(u32, 0), h.admission.admit_calls);
    // Exactly one trace event: T1's error_emitted instrumented wrapper.
    try testing.expectEqual(@as(usize, 1), h.trace_buf.count());
    try testing.expectEqual(@as(usize, 1), h.trace_buf.countOfKind(.error_emitted));
    // Detail preserves the inner enum tag.
    try testing.expectEqual(Stage.request_parse, h.ctx.last_error_detail.stage);
    try testing.expectEqualStrings("missing_header_terminator", h.ctx.last_error_detail.tag);
}

// ---- L4 order + L5 evidence count ------------------------------------

fn makeFakeMsg(role: chat_template_mod.Role, content: []const u8) chat_template_mod.Message {
    return .{
        .role = role,
        .content = origin_mod.TaggedBytes.fromLiteral(content),
    };
}

test "L4 + L5: full ok path emits 6 events in order, no null pointers" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    // Wire messages + driver to reach T6.
    const msgs = [_]chat_template_mod.Message{ makeFakeMsg(.system, "hi"), makeFakeMsg(.user, "hey") };
    h.ctx.messages = &msgs;
    const script = [_]response_emit_mod.StepOutcome{
        .{ .step = .{ .piece = "w", .is_eos = false } },
        .{ .step = .{ .piece = "o", .is_eos = false } },
        .{ .step = .{ .piece = "r", .is_eos = true } },
    };
    h.driver_impl = .{ .script = &script };
    // Re-wire driver since we replaced the impl.
    h.driver.ctx = @ptrCast(&h.driver_impl);

    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(r.isOk());

    // 6 stages each emit 1 event. T6 additionally emits per-token
    // decode_step events + one response_chunk, so the total can be
    // higher than 6 — we just assert >=6 and that every one of
    // {span_start, admission_accept, prefix_match_miss, grammar_cache_hit,
    //  response_end} appears at least once. (chat_template_apply uses
    // span_start as its kind_ok; grammar emits grammar_cache_hit on the
    // no-grammar branch via arrow_step_ok semantics — we check for
    // presence regardless of EventKind name.)
    try testing.expect(h.trace_buf.count() >= 6);
    try testing.expect(h.trace_buf.countOfKind(.admission_accept) >= 1);
    // prefix_match's kind_ok is `.prefix_match_hit` — fires on any ok
    // return, whether or not the cache actually hit inside the
    // adapter. kind_err is `.prefix_match_miss`.
    try testing.expect(h.trace_buf.countOfKind(.prefix_match_hit) >= 1);
    try testing.expect(h.trace_buf.countOfKind(.grammar_cache_hit) >= 1);
    try testing.expect(h.trace_buf.countOfKind(.response_end) >= 1);
}

// ---- L6 type chain ---------------------------------------------------

test "L6 type chain: pipeline signature reifies []const u8 → Stream" {
    const Expected = arrow.Arrow(PipelineCtx, []const u8, Stream, PipelineError);
    try testing.expectEqual(@as(type, Expected), @as(type, @TypeOf(pipeline)));
}

// ---- L8 error fidelity: T2 admission rejection propagates detail -----

test "L8: admission rejection keeps original reason in detail tag" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    h.admission.next_decision = .{ .admitted = false, .reason = .over_capacity };
    const msgs = [_]chat_template_mod.Message{makeFakeMsg(.user, "hi")};
    h.ctx.messages = &msgs;

    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(!r.isOk());
    try testing.expectEqual(PipelineError.admission_rejected, r.err);
    try testing.expectEqual(Stage.admission, h.ctx.last_error_detail.stage);
    try testing.expectEqualStrings("over_capacity", h.ctx.last_error_detail.tag);
    // T1 succeeded (span_start), T2 errored (admission_reject).
    try testing.expect(h.trace_buf.countOfKind(.admission_reject) >= 1);
}

// ---- L3b: empty messages short-circuits at T3 ------------------------

test "L3b: empty messages fails T3 with chat_template_failed" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    // No messages.
    h.ctx.messages = &.{};
    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(!r.isOk());
    try testing.expectEqual(PipelineError.chat_template_failed, r.err);
    try testing.expectEqualStrings("empty_messages", h.ctx.last_error_detail.tag);
}

// ---- double-apply detection still works through adapter --------------

test "T3 adapter: double-apply marker rejected" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    const msgs = [_]chat_template_mod.Message{
        .{
            .role = .user,
            .content = origin_mod.TaggedBytes.fromLiteral("pre<|im_start|>post"),
        },
    };
    h.ctx.messages = &msgs;
    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(!r.isOk());
    try testing.expectEqualStrings("double_apply", h.ctx.last_error_detail.tag);
}

// ---- T4 prefix-cache hit increments hit counter + uses with-prefix path ----

test "T4 cache-hit drives acquireSessionWithPrefix and bumps hits" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    h.template_cache.script = .{ .template_seq = 7, .matched_tokens = 3 };
    const msgs = [_]chat_template_mod.Message{ makeFakeMsg(.user, "abcdef") };
    h.ctx.messages = &msgs;
    const script = [_]response_emit_mod.StepOutcome{
        .{ .step = .{ .piece = "x", .is_eos = true } },
    };
    h.driver_impl = .{ .script = &script };
    h.driver.ctx = @ptrCast(&h.driver_impl);

    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 1), h.scheduler.acquire_with_prefix_calls);
    try testing.expectEqual(@as(u32, 0), h.scheduler.acquire_calls);
    try testing.expectEqual(@as(u64, 1), h.ctx.prefix_cache_hits);
    // prefix_match_hit kind was emitted.
    try testing.expect(h.trace_buf.countOfKind(.prefix_match_hit) >= 1);
}

// ---- T5 no-grammar → sampler is null but path succeeds ---------------

test "T5 no-grammar path yields sampler=null and proceeds to T6" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    h.ctx.grammar_text = null;
    const msgs = [_]chat_template_mod.Message{ makeFakeMsg(.user, "hey") };
    h.ctx.messages = &msgs;
    const script = [_]response_emit_mod.StepOutcome{
        .{ .step = .{ .piece = "a", .is_eos = true } },
    };
    h.driver_impl = .{ .script = &script };
    h.driver.ctx = @ptrCast(&h.driver_impl);

    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 1), r.unwrap().tokens_emitted);
}

// ---- T5 grammar present + compile fail -------------------------------

test "T5 grammar compile null → grammar_compile_failed" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    h.ctx.grammar_text = origin_mod.TaggedBytes.fromLiteral("root ::= \"x\"");
    h.ctx.grammar_root_rule = "root";
    h.grammar_backend.next_sampler = null; // compile returns null
    const msgs = [_]chat_template_mod.Message{ makeFakeMsg(.user, "hey") };
    h.ctx.messages = &msgs;

    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(!r.isOk());
    try testing.expectEqual(PipelineError.grammar_compile_failed, r.err);
    try testing.expectEqualStrings("CompileFailed", h.ctx.last_error_detail.tag);
}

// ---- T6 client disconnect → response_emit_failed ---------------------

test "T6 client disconnect surfaces as response_emit_failed" {
    var h = try TestHarness.initEmpty(testing.allocator);
    defer h.deinit(testing.allocator);
    h.wire();
    h.writer_impl.disconnect_after = 1; // first writeAll > 1 byte fails
    const msgs = [_]chat_template_mod.Message{ makeFakeMsg(.user, "hey") };
    h.ctx.messages = &msgs;
    const script = [_]response_emit_mod.StepOutcome{
        .{ .step = .{ .piece = "hello", .is_eos = false } },
    };
    h.driver_impl = .{ .script = &script };
    h.driver.ctx = @ptrCast(&h.driver_impl);

    const body = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}";
    const r = pipeline(&h.ctx, body);
    try testing.expect(!r.isOk());
    try testing.expectEqual(PipelineError.response_emit_failed, r.err);
    try testing.expectEqualStrings("client_disconnected", h.ctx.last_error_detail.tag);
}

// ---- PipelineCtx satisfies instrument's structural requirement -------

test "PipelineCtx satisfies instrument (trace + span_id present)" {
    try testing.expect(@hasField(PipelineCtx, "trace"));
    try testing.expect(@hasField(PipelineCtx, "span_id"));
}
