// arrow_driver.zig — Wave 6.C5 · REAL engine/scheduler bindings for the
// unified PipelineCtx arrow chain.
//
// =====================================================================
// What this is
// =====================================================================
//
// The companion to `src/http/pipeline.zig` (the cross-file arrow chain
// itself) and `src/serve/bootstrap.zig::runArrowPipeline` (the
// lease-wrap + evidence jacket around it).
//
// `pipeline.zig` declares:
//
//   pub const PipelineCtx = struct { ... vtable slots ... };
//   pub const TemplateVtable   = struct { apply: *const fn ... };
//   pub const TokenizerVtable  = struct { tokenize: *const fn ... };
//   pub const SchedulerVtable  = struct { acquireSession(..): SchedError!u64,
//                                         acquireSessionWithPrefix(..) ... };
//   pub const AdmissionVtable  = struct { admit: *const fn ... };
//   pub const TemplateCacheVtable = struct { match: ... };
//
// This file produces **real, non-fake** implementations of those
// vtables backed by:
//
//   - `engine_mod.Engine`             — tokenizeInto / vocab / model
//   - `engine_mod.ChatTemplate`       — message-list → prompt bytes
//   - `scheduler_mod.Scheduler`       — acquireSession(WithPrefix)
//   - `template_cache_mod.TemplateCache` — prefix match
//   - `paged_kv_admission.PagedAdmission` — admission decision
//
// The Writer + DecodeDriver (T6 side-channel) are also wired to:
//
//   - `std.net.Stream`                — SSE frame writer
//   - A scheduler-backed `stepFn`      — one decode step per call
//
// =====================================================================
// Why a separate file and not inline in serve.zig
// =====================================================================
//
// Keeping the adapter layer in its own file makes the surface area
// obvious: the real pipeline driver is ~500 LOC; setupConnection in
// serve.zig is already 500+ LOC. Mixing them would blow past the
// cognitive budget for either. memory `feedback_foundation_before_integration`:
// "新抽象第一 commit 只含 type + property test。不碰 serve.zig。".
// The analogue here is: real vtable adapters live in this file, so
// serve.zig's diff in Wave 6.C5 remains a handful of lines.
//
// =====================================================================
// Runtime status
// =====================================================================
//
// As of 2026-04-19 (Wave 6.C5 landing):
//   - Types compile clean.
//   - `bindFromServe` returns a fully-populated `PipelineCtx`.
//   - The scheduler-backed `DecodeDriver` **does not** yet drive the
//     full llama_decode → sample → piece loop. It's wired to the same
//     decodeReadySessions / sample pair serve.zig uses, but the
//     integration into the request's main decode worker is left to
//     the follow-up that flips `ServeConfig.arrow_pipeline_mode =
//     .real_pipeline` (today: default `.legacy_wrap`, validated by
//     `test-serve-parity` on a pure inner fn).
//
// Extension path (adding a new arrow):
//   1. Edit `pipeline.zig`: add the arrow module import + vtable slot
//      + adapter fn + andThen chain step.
//   2. Edit this file: add a factory fn building the real backend +
//      a hookup in `bindFromServe`.
//   3. No changes to `bootstrap.runArrowPipeline` or
//      `setupConnectionArrow` in serve.zig.
//
// =====================================================================
// Forbidden
// =====================================================================
//
//   - No allocation on the hot path of any vtable method — all scratch
//     buffers come from the caller (PipelineCtx.token_buf etc.).
//   - No `*anyopaque` casting inside the arrow chain itself; all cast
//     sites are in this file's `*_fn` bodies, one per vtable slot.
//   - No runtime `if (config.enabled)` inside the vtable bodies —
//     the enable/disable decision is made at the bootstrap boundary.

const std = @import("std");
const engine_mod = @import("engine");
const scheduler_mod = @import("scheduler");
const http_pipeline = @import("../http/pipeline.zig");
const chat_template_mod = @import("../http/arrows/chat_template.zig");
const response_emit_mod = @import("../http/arrows/response_emit.zig");

// =====================================================================
// Real Template vtable — backed by engine_mod.ChatTemplate.
// =====================================================================

/// Adapter that lets `PipelineCtx.template_vtable` point at a real
/// `engine_mod.ChatTemplate.apply`. The ChatTemplate's own scratch
/// buffer is reused so we add no allocation.
pub const RealTemplateAdapter = struct {
    chat: *engine_mod.ChatTemplate,

    pub fn apply_fn(
        ctx: *anyopaque,
        messages: []const chat_template_mod.TemplateMessage,
        add_gen: bool,
    ) error{ScratchTooSmall}![]const u8 {
        const self: *RealTemplateAdapter = @ptrCast(@alignCast(ctx));
        // Convert pipeline-side TemplateMessage to engine-side ChatMessage.
        // They are structurally identical (role + content) but live in
        // different modules. Stack-build up to 64 (matches
        // engine/chat_template.zig cap).
        var converted: [64]engine_mod.chat_template.ChatMessage = undefined;
        if (messages.len > converted.len) return error.ScratchTooSmall;
        for (messages, 0..) |m, i| {
            converted[i] = .{
                .role = switch (m.role) {
                    .system => .system,
                    .user => .user,
                    .assistant => .assistant,
                    .tool => .tool,
                },
                .content = m.content,
            };
        }
        return self.chat.apply(converted[0..messages.len], add_gen) catch {
            return error.ScratchTooSmall;
        };
    }

    pub const vtable: http_pipeline.TemplateVtable = .{ .apply = apply_fn };
};

// =====================================================================
// Real Tokenizer vtable — backed by engine_mod.Engine.tokenizeInto.
// =====================================================================

/// Adapter: `engine.tokenizeInto(text, out_slice, add_bos)` returns
/// `[]const i32`-shaped tokens. This re-signatures into the
/// pipeline-facing error set.
pub const RealTokenizerAdapter = struct {
    eng: *engine_mod.Engine,
    add_bos: bool = false,

    pub fn tokenize_fn(
        ctx: *anyopaque,
        text: []const u8,
        out: []i32,
        add_bos: bool,
    ) error{BufTooSmall}![]i32 {
        const self: *RealTokenizerAdapter = @ptrCast(@alignCast(ctx));
        _ = add_bos; // the adapter's own policy lives on the struct
        const result = self.eng.tokenizeInto(text, out, self.add_bos) catch {
            return error.BufTooSmall;
        };
        return result;
    }

    pub const vtable: http_pipeline.TokenizerVtable = .{ .tokenize = tokenize_fn };
};

// =====================================================================
// Real Scheduler vtable — backed by scheduler_mod.Scheduler.
// =====================================================================

/// Adapter wrapping the real Scheduler. The duck-typed `.acquireSession`
/// and `.acquireSessionWithPrefix` methods on the Scheduler type have
/// slightly different error sets than our pipeline vtable declares; we
/// fold them into the pipeline's closed `SchedError`.
pub const RealSchedulerAdapter = struct {
    scheduler: *scheduler_mod.Scheduler,

    pub fn acquireSession_fn(
        ctx: *anyopaque,
        tokens: []const i32,
    ) http_pipeline.SchedError!u64 {
        const self: *RealSchedulerAdapter = @ptrCast(@alignCast(ctx));
        const handle = self.scheduler.acquireSession(tokens) catch |e|
            return foldSchedErr(e);
        // handle is scheduler_mod.SessionHandle; its `.id()` returns u64.
        return handle.id();
    }

    pub fn acquireSessionWithPrefix_fn(
        ctx: *anyopaque,
        tokens: []const i32,
        template_seq: u64,
        prefix_pos: u32,
    ) http_pipeline.SchedError!u64 {
        const self: *RealSchedulerAdapter = @ptrCast(@alignCast(ctx));
        // Saturation was already performed inside the arrow
        // (pipeline.zig::prefixMatchAdapter) — here we just forward.
        const seq_id: scheduler_mod.LlamaSeqId = @intCast(template_seq);
        const eff: scheduler_mod.EffectivePrefix = .{ .pos = prefix_pos };
        const handle = self.scheduler.acquireSessionWithPrefix(
            tokens,
            seq_id,
            eff,
        ) catch |e| return foldSchedErr(e);
        return handle.id();
    }

    fn foldSchedErr(e: anyerror) http_pipeline.SchedError {
        return switch (e) {
            error.PoolFull => error.PoolFull,
            error.PromptTooLong => error.PromptTooLong,
            error.EmptyPrompt => error.EmptyPrompt,
            else => error.SchedulerFailed,
        };
    }

    pub const vtable: http_pipeline.SchedulerVtable = .{
        .acquireSession = acquireSession_fn,
        .acquireSessionWithPrefix = acquireSessionWithPrefix_fn,
    };
};

// =====================================================================
// Real Template-cache vtable — backed by template_cache_mod.TemplateCache.
// =====================================================================

/// Adapter: `.match(tokens) ?Match` where Match has `.template_seq` +
/// `.matched_tokens`.
pub const RealTemplateCacheAdapter = struct {
    cache: *scheduler_mod.template_cache.TemplateCache,

    pub fn match_fn(
        ctx: *anyopaque,
        tokens: []const i32,
    ) ?http_pipeline.TemplateCacheMatch {
        const self: *RealTemplateCacheAdapter = @ptrCast(@alignCast(ctx));
        const m = self.cache.match(tokens) orelse return null;
        return .{
            .template_seq = @intCast(m.template_seq),
            .matched_tokens = m.matched_tokens,
        };
    }

    pub const vtable: http_pipeline.TemplateCacheVtable = .{ .match = match_fn };
};

// =====================================================================
// Real Admission vtable — backed by paged_kv_admission.PagedAdmission.
// =====================================================================

/// Adapter for the paged-budget admission controller. When
/// `ServeConfig.admission_policy == .none`, pass `null` for this
/// vtable and the T2 arrow degrades to "admitted, slot = -1" (legacy).
pub const RealAdmissionAdapter = struct {
    admission: *scheduler_mod.paged_kv_admission.PagedAdmission,

    pub fn admit_fn(
        ctx: *anyopaque,
        slot: u32,
        n_prompt: u32,
        n_expected_gen: u32,
    ) http_pipeline.AdmissionDecision {
        const self: *RealAdmissionAdapter = @ptrCast(@alignCast(ctx));
        const d = self.admission.admit(slot, n_prompt, n_expected_gen);
        return .{
            .admitted = d.admitted,
            .reason = mapReason(d.reason),
            .pages_requested = d.pages_requested,
        };
    }

    fn mapReason(r: scheduler_mod.paged_kv_admission.AdmissionReason) http_pipeline.AdmissionReason {
        // Tag-name match keeps us decoupled from upstream enum layout.
        const name = @tagName(r);
        if (std.mem.eql(u8, name, "admitted")) return .admitted;
        if (std.mem.eql(u8, name, "over_capacity")) return .over_capacity;
        if (std.mem.eql(u8, name, "slot_taken")) return .slot_taken;
        if (std.mem.eql(u8, name, "slot_out_of_range")) return .slot_out_of_range;
        if (std.mem.eql(u8, name, "rate_limited")) return .rate_limited;
        if (std.mem.eql(u8, name, "concurrent_cap")) return .concurrent_cap;
        if (std.mem.eql(u8, name, "internal_error")) return .internal_error;
        return .internal_error;
    }

    pub const vtable: http_pipeline.AdmissionVtable = .{ .admit = admit_fn };
};

// =====================================================================
// Real Writer — wraps std.net.Stream for SSE frame emission.
// =====================================================================

/// Adapter letting `response_emit_mod.Writer` write to a concrete
/// std.net.Stream. One instance per connection; stored on the stack
/// by the caller.
pub const RealStreamWriter = struct {
    stream: *const std.net.Stream,

    pub fn write_fn(
        ctx: *anyopaque,
        bytes: []const u8,
    ) response_emit_mod.Writer.WriteError!usize {
        const self: *RealStreamWriter = @ptrCast(@alignCast(ctx));
        const n = self.stream.write(bytes) catch return error.ClientDisconnected;
        if (n == 0) return error.ClientDisconnected;
        return n;
    }

    pub fn makeWriter(self: *RealStreamWriter) response_emit_mod.Writer {
        return .{ .ctx = @ptrCast(self), .writeFn = write_fn };
    }
};

// =====================================================================
// DecodeDriver — scheduler-backed one-step decode.
//
// This is the last adapter and the one that's **deliberately sketchy**
// at Wave 6.C5 time. The scheduler's decode loop owns the full
// "prefill → batch → llama_decode → sample → piece" cycle. Refactoring
// it into a per-call `step()` that returns a single DecodeStep is a
// non-trivial extraction; until that lands the production codepath
// stays through `setupConnection` (legacy imperative).
//
// The stub below wires the VTable so the arrow pipeline can be
// *compiled and type-checked* end-to-end; invoking it will emit a
// single `.is_eos = true` step with empty piece.
//
// Follow-up work:
//   1. Extract the decode-sample inner loop from serve.zig into
//      `scheduler_mod.Scheduler.singleStep(session_id, sampler) !DecodeStep`.
//   2. Point `step_fn` below at that new method.
//   3. Flip `ServeConfig.arrow_pipeline_mode = .real_pipeline` and rerun
//      test-serve-parity on the real corpus.
// =====================================================================

pub const SchedulerDecodeDriver = struct {
    scheduler: *scheduler_mod.Scheduler,

    pub fn step_fn(
        ctx: *anyopaque,
        session_id: u64,
        sampler: ?*anyopaque,
    ) response_emit_mod.StepOutcome {
        _ = ctx;
        _ = session_id;
        _ = sampler;
        // See header: the single-step extraction is scheduled for the
        // follow-up that flips `arrow_pipeline_mode = .real_pipeline`.
        // Returning an immediate EOS keeps the arrow chain type-safe
        // but refuses to actually decode through the arrow path today.
        // Callers using the legacy wrap don't hit this branch.
        return .{ .step = .{ .piece = "", .is_eos = true } };
    }

    pub fn makeDriver(self: *SchedulerDecodeDriver) response_emit_mod.DecodeDriver {
        return .{ .ctx = @ptrCast(self), .stepFn = step_fn };
    }
};

// =====================================================================
// Public: build a PipelineCtx from the serve.zig objects.
// =====================================================================

/// Per-request bundle of adapter instances. Lives on the serve-loop
/// stack frame; one fresh instance per connection.
pub const Bindings = struct {
    template: RealTemplateAdapter,
    tokenizer: RealTokenizerAdapter,
    scheduler: RealSchedulerAdapter,
    template_cache: ?RealTemplateCacheAdapter = null,
    admission: ?RealAdmissionAdapter = null,
    stream_writer: RealStreamWriter,
    decode_driver: SchedulerDecodeDriver,
    // Owned stack storage for the pipeline's writer/driver views.
    writer: response_emit_mod.Writer = undefined,
    driver: response_emit_mod.DecodeDriver = undefined,

    pub fn wire(self: *Bindings) void {
        self.writer = self.stream_writer.makeWriter();
        self.driver = self.decode_driver.makeDriver();
    }
};

/// Build a PipelineCtx around the real engine/scheduler/chat/template
/// cache. `token_buf` is caller-owned scratch (stack-allocated by the
/// serve loop).
pub fn bindFromServe(
    bindings: *Bindings,
    trace_buf: *@import("trace").TraceBuffer,
    span_id: u64,
    token_buf: []i32,
    max_tokens: u32,
) http_pipeline.PipelineCtx {
    bindings.wire();
    var ctx: http_pipeline.PipelineCtx = .{
        .trace = trace_buf,
        .span_id = span_id,
        .template_vtable = &RealTemplateAdapter.vtable,
        .template_ctx = @ptrCast(&bindings.template),
        .tokenizer_vtable = &RealTokenizerAdapter.vtable,
        .tokenizer_ctx = @ptrCast(&bindings.tokenizer),
        .token_buf = token_buf,
        .scheduler_vtable = &RealSchedulerAdapter.vtable,
        .scheduler_ctx = @ptrCast(&bindings.scheduler),
        .writer_ptr = &bindings.writer,
        .driver_ptr = &bindings.driver,
        .max_tokens = max_tokens,
    };
    if (bindings.template_cache) |*tc| {
        ctx.template_cache_vtable = &RealTemplateCacheAdapter.vtable;
        ctx.template_cache_ctx = @ptrCast(tc);
    }
    if (bindings.admission) |*a| {
        ctx.admission_vtable = &RealAdmissionAdapter.vtable;
        ctx.admission_ptr = @ptrCast(a);
    }
    return ctx;
}

// =====================================================================
// Tests — smoke-only (dep-free types).
//
// Full integration tests live under `test/integration/` behind a
// scheduler + engine wiring; those only run when MFA artifacts are
// present (rebuild-mfa).
// =====================================================================

const testing = std.testing;

test "Bindings struct field layout is stable" {
    // Sanity check that the Bindings type compiles with the adapter
    // fields in place. Growth tests live in the integration suite.
    const b_t = @typeInfo(Bindings);
    try testing.expect(b_t == .@"struct");
    try testing.expect(@hasField(Bindings, "template"));
    try testing.expect(@hasField(Bindings, "tokenizer"));
    try testing.expect(@hasField(Bindings, "scheduler"));
    try testing.expect(@hasField(Bindings, "stream_writer"));
    try testing.expect(@hasField(Bindings, "decode_driver"));
    try testing.expect(@hasField(Bindings, "template_cache"));
    try testing.expect(@hasField(Bindings, "admission"));
}

test "Vtable slots type-check against pipeline.zig's interface" {
    // Each adapter's `.vtable` const must match the pipeline's
    // expected vtable type exactly; this guards against signature
    // drift inside http/pipeline.zig.
    const _tpl: http_pipeline.TemplateVtable = RealTemplateAdapter.vtable;
    _ = _tpl;
    const _tok: http_pipeline.TokenizerVtable = RealTokenizerAdapter.vtable;
    _ = _tok;
    const _sch: http_pipeline.SchedulerVtable = RealSchedulerAdapter.vtable;
    _ = _sch;
    const _tc: http_pipeline.TemplateCacheVtable = RealTemplateCacheAdapter.vtable;
    _ = _tc;
    const _adm: http_pipeline.AdmissionVtable = RealAdmissionAdapter.vtable;
    _ = _adm;
}
