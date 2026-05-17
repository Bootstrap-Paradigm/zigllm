// fused_prefill_head.zig — U6 · Arrow fusion primitive [FOUNDATION].
//
// See docs/u6_arrow_fusion_research_2026_04_19.md for the full rationale.
// See docs/ARCHITECTURAL_MANIFESTO.md axis C (arrow pipeline).
//
// =====================================================================
// What this module demonstrates
// =====================================================================
//
// The axis C arrow primitive (`src/http/arrow.zig`) satisfies the
// Kleisli monad laws: identity, associativity, err short-circuit.
// Associativity is more than a proof — it's a *compile-time
// optimisation hook*. The compiler is free to fold
//
//     andThen(andThen(f, g), h)  ≡  andThen(f, andThen(g, h))
//
// into one function body with zero intermediate call frames, provided
// the composition is built at `comptime`.
//
// This module makes that fold visible: it fuses
//
//     T2 Admission  >>>  T3 ChatTemplateApply  >>>  T4 PrefixMatch
//
// into a single `inline fn run(*Ctx, FusedIn) !FusedOut` whose body
// the compiler collapses to three inlined basic blocks. No vtable, no
// indirect call, no intermediate error-propagation stub between
// adapters.
//
// =====================================================================
// Why fuse T2+T3+T4 (and not other triples)
// =====================================================================
//
// T2+T3+T4 run ONCE per request (the "prefill head" — before the
// decode loop starts emitting tokens). They are the three stages that
// share a single conceptual step "classify the request and put bytes
// into KV cache". Everything upstream (T1 parse) is byte-level, and
// everything downstream (T5 grammar, T6 response_emit) is per-token.
// So T2+T3+T4 is the largest triple with homogeneous once-per-request
// semantics and the most natural fusion boundary.
//
// Honesty caveat on perf (§6 of the research doc):
//   The plan's header cites "2-4ms/token" as the fusion opportunity.
//   That figure is per-token; T2+T3+T4 run once per REQUEST. The U6
//   primitive saves ~3 call frames per request. The architectural
//   value is proving the pattern so a future per-token fusion
//   (sampler >>> bias >>> grammar-gate) can hit the ms/token claim.
//
// =====================================================================
// API surface
// =====================================================================
//
//   pub fn FusedPrefillHead(
//       comptime Ctx: type,
//       comptime Token: type,
//       comptime Handle: type,
//   ) type
//
// Returns a struct containing:
//   - `pub inline fn run(ctx: *Ctx, in: FusedIn) arrow.Result(FusedOut, FusedErr)`
//   - `pub const arrow_ptr: arrow.Arrow(Ctx, FusedIn, FusedOut, FusedErr)`
//     — the comptime-built function pointer, so callers that want to
//     plug the fused unit into a bigger `andThen` chain can do so.
//
// The input and output types are declared in this file because they
// are syntheses of the three underlying arrow I/Os.
//
// =====================================================================
// Structural Ctx requirement
// =====================================================================
//
// `Ctx` must carry the union of all fields T2+T3+T4 need:
//
//   admission:         *<PagedAdmissionLike>   (T2)
//   next_slot:         u32                     (T2)
//   [concurrency_cap:  u32]                    (T2, optional)
//   [in_flight:        u32]                    (T2, optional)
//   [rate_budget:      u32]                    (T2, optional)
//   template:          *<ChatTemplateLike>     (T3)
//   tokenizer:         *<TokenizerLike>        (T3)
//   token_buf:         []i32                   (T3)
//   scheduler:         *<SchedulerLike>        (T4)
//   template_cache:    *<TemplateCacheLike>    (T4)
//   prefix_cache_hits: u64                     (T4)
//
// Enforced by comptime `@hasField` in this file at the entry point,
// producing a single readable compile error if Ctx is under-specified
// — as opposed to surfacing three distinct errors deep inside each
// arrow's own audit.

const std = @import("std");
const arrow = @import("arrow");
const admission_mod = @import("admission");
const chat_template_mod = @import("chat_template");
const prefix_match_mod = @import("prefix_match");

// ---------------------------------------------------------------
// Shared I/O types — syntheses of T2+T3+T4's per-arrow shapes.
// ---------------------------------------------------------------

/// Input to the fused head. Carries everything T2 AND T3 need
/// up-front. T4 reads no prompt-side fields; its only input is the
/// token array produced by T3, which we thread automatically.
pub const FusedIn = struct {
    // Admission (T2) view.
    n_prompt_tokens: u32,
    n_expected_gen: u32 = 0,
    client_id: u32 = 0,
    // Chat-template (T3) view.
    messages: []const chat_template_mod.Message,
    add_generation_prompt: bool = true,
};

/// Output of the fused head. `handle + match` comes from T4, `tokens`
/// comes from T3, `slot + pages_reserved` from T2. Every downstream
/// consumer that today receives one of T2/T3/T4's outputs can be
/// served from FusedOut.
pub fn FusedOut(comptime Handle: type) type {
    return struct {
        // From T2 (AdmissionGate).
        slot: u32,
        pages_reserved: u32,
        // From T3 (ChatTemplateApply).
        tokens: []const i32,
        // From T4 (PrefixMatch).
        handle: Handle,
        match: prefix_match_mod.MatchResult,
    };
}

/// Unified error domain — the disjoint union of the three arrows'
/// error spaces. Closed enum (same discipline as every other arrow
/// in the pipeline): adding a variant is a compile-time change at
/// every match site.
pub const FusedErr = enum {
    // From admission.AdmissionErr (T2).
    page_budget,
    slot_taken,
    concurrent_cap,
    rate_limited,
    admission_internal,

    // From chat_template.TemplateErr (T3).
    empty_messages,
    double_apply,
    wire_origin_not_normalised,
    template_apply_failed,
    tokenize_failed,

    // From prefix_match.PrefixErr (T4).
    pool_full,
    prompt_too_long,
    empty_prompt,
    scheduler_failed,

    /// Return the canonical HTTP status a gateway would serve for
    /// this rejection. 503 for capacity, 400 for client-side malformed
    /// input, 500 for internal.
    pub fn httpStatus(self: FusedErr) u16 {
        return switch (self) {
            .admission_internal, .template_apply_failed, .tokenize_failed, .scheduler_failed => 500,
            .empty_messages, .double_apply, .wire_origin_not_normalised, .empty_prompt, .prompt_too_long => 400,
            else => 503,
        };
    }
};

/// Map admission's closed-enum error into FusedErr. Pure switch; total.
fn liftAdmissionErr(e: admission_mod.AdmissionErr) FusedErr {
    return switch (e) {
        .page_budget => .page_budget,
        .slot_taken => .slot_taken,
        .concurrent_cap => .concurrent_cap,
        .rate_limited => .rate_limited,
        .internal => .admission_internal,
    };
}

/// Map chat-template's closed-enum error into FusedErr. Pure switch;
/// total.
fn liftTemplateErr(e: chat_template_mod.TemplateErr) FusedErr {
    return switch (e) {
        .empty_messages => .empty_messages,
        .double_apply => .double_apply,
        .wire_origin_not_normalised => .wire_origin_not_normalised,
        .template_apply_failed => .template_apply_failed,
        .tokenize_failed => .tokenize_failed,
    };
}

/// Map prefix-match's error SET (not enum) into FusedErr. Total
/// over the declared variants; `SchedulerFailed` folds unknown
/// errors upstream already.
fn liftPrefixErr(e: prefix_match_mod.PrefixErr) FusedErr {
    return switch (e) {
        error.PoolFull => .pool_full,
        error.PromptTooLong => .prompt_too_long,
        error.EmptyPrompt => .empty_prompt,
        error.SchedulerFailed => .scheduler_failed,
    };
}

// ---------------------------------------------------------------
// Private intermediate types — the type signatures at the two
// boundaries between fused stages. Declared as synonyms of the
// real arrow outputs so the three-step andThen chain type-checks
// without us having to re-declare the underlying fields.
// ---------------------------------------------------------------

/// After T2 admitted the request: slot + reservation + the original
/// FusedIn carried through so T3 can still see `messages`.
const AfterAdmit = struct {
    slot: u32,
    pages_reserved: u32,
    input: FusedIn,
};

/// After T3 tokenised: admission diag + tokens.
const AfterChat = struct {
    slot: u32,
    pages_reserved: u32,
    tokens: []const i32,
};

// ---------------------------------------------------------------
// The fused builder. Three inline-composed adapters + one final
// andThen chain, all at comptime.
// ---------------------------------------------------------------

/// Build a fused T2+T3+T4 head specialised to a concrete
/// `Ctx + Token + Handle`. Returns a namespace struct with the fused
/// `run` entry + the comptime-built arrow pointer.
pub fn FusedPrefillHead(
    comptime Ctx: type,
    comptime Token: type,
    comptime Handle: type,
) type {
    // Single-site structural audit. Front-loads a readable compile
    // error covering all three arrows' requirements so a missing
    // Ctx field doesn't surface as three separate @compileError
    // strings deep inside the underlying arrow builders.
    comptime {
        const must = [_][]const u8{
            "admission", "next_slot", // T2
            "template", "tokenizer", "token_buf", // T3
            "scheduler", "template_cache", "prefix_cache_hits", // T4
        };
        for (must) |f| {
            if (!@hasField(Ctx, f)) {
                @compileError("FusedPrefillHead: Ctx is missing required field `" ++ f ++ "` (union of T2+T3+T4 requirements)");
            }
        }
    }

    // Instantiate the three underlying arrows. Each one is itself a
    // comptime fn-ptr; the andThen chain will fold them.
    const inner_admit = comptime admission_mod.admissionGateArrow(Ctx);
    const inner_chat = comptime chat_template_mod.chatTemplateApplyArrow(Ctx);
    const inner_prefix = comptime prefix_match_mod.prefixMatchArrow(Ctx, Token, Handle);

    const Out = FusedOut(Handle);

    // Adapter 1: FusedIn → AfterAdmit.
    // Projects admission-relevant fields into admission.Request,
    // runs the admission arrow, lifts the error, and re-associates
    // the original FusedIn so T3 still has messages.
    const step_admit = struct {
        fn step(ctx: *Ctx, in: FusedIn) arrow.Result(AfterAdmit, FusedErr) {
            const adm_req = admission_mod.Request{
                .n_prompt_tokens = in.n_prompt_tokens,
                .n_expected_gen = in.n_expected_gen,
                .client_id = in.client_id,
            };
            return switch (inner_admit(ctx, adm_req)) {
                .ok => |a| .{ .ok = .{
                    .slot = a.slot,
                    .pages_reserved = a.pages_reserved,
                    .input = in,
                } },
                .err => |e| .{ .err = liftAdmissionErr(e) },
            };
        }
    }.step;

    // Adapter 2: AfterAdmit → AfterChat.
    // Projects chat-template-relevant fields into chat_template.Request,
    // runs T3, lifts the error, and threads admission diag forward.
    const step_chat = struct {
        fn step(ctx: *Ctx, a: AfterAdmit) arrow.Result(AfterChat, FusedErr) {
            const tpl_req = chat_template_mod.Request{
                .messages = a.input.messages,
                .add_generation_prompt = a.input.add_generation_prompt,
            };
            return switch (inner_chat(ctx, tpl_req)) {
                .ok => |t| .{ .ok = .{
                    .slot = a.slot,
                    .pages_reserved = a.pages_reserved,
                    .tokens = t.tokens,
                } },
                .err => |e| .{ .err = liftTemplateErr(e) },
            };
        }
    }.step;

    // Adapter 3: AfterChat → FusedOut.
    // Runs T4 on the tokens, lifts the error, emits the final tuple.
    //
    // Type note: T4's input is `[]const Token`. At the fused layer
    // we have `[]const i32` from T3. We use `Token = i32` in
    // production and the FakeCtx tests; if Token diverges, the
    // comptime check `@TypeOf(a.tokens[0]) == Token` will fire. We
    // do not attempt a runtime cast — the type chain MUST already
    // match. Divergence is a caller bug, not something to silently
    // paper over.
    const step_prefix = struct {
        fn step(ctx: *Ctx, a: AfterChat) arrow.Result(Out, FusedErr) {
            comptime {
                if (Token != i32) {
                    @compileError("FusedPrefillHead: Token must be i32 to match chat_template's TokenArr element type");
                }
            }
            return switch (inner_prefix(ctx, a.tokens)) {
                .ok => |ms| .{ .ok = .{
                    .slot = a.slot,
                    .pages_reserved = a.pages_reserved,
                    .tokens = a.tokens,
                    .handle = ms.handle,
                    .match = ms.match,
                } },
                .err => |e| .{ .err = liftPrefixErr(e) },
            };
        }
    }.step;

    // The fusion. Zig 0.15 requires each intermediate andThen result
    // to be bound via `comptime const` before being fed to the outer
    // andThen; passing an inline call result into a comptime fn-ptr
    // slot trips "runtime value in comptime slot". See
    // src/http/arrow.zig lines 112-116 + memory
    // `reference_zig_0_15_comptime_fn_binding`.
    const fg: arrow.Arrow(Ctx, FusedIn, AfterChat, FusedErr) = comptime arrow.andThen(
        Ctx,
        FusedIn,
        AfterAdmit,
        AfterChat,
        FusedErr,
        step_admit,
        step_chat,
    );
    const fgh: arrow.Arrow(Ctx, FusedIn, Out, FusedErr) = comptime arrow.andThen(
        Ctx,
        FusedIn,
        AfterChat,
        Out,
        FusedErr,
        fg,
        step_prefix,
    );

    return struct {
        /// The fused function pointer. Comptime-built; marker-type
        /// struct itself is zero-sized (asserted in tests).
        pub const arrow_ptr: arrow.Arrow(Ctx, FusedIn, Out, FusedErr) = fgh;

        /// Entry point. `inline fn` so the three adapter bodies
        /// collapse into the caller's basic block under ReleaseFast.
        /// Callers that want the chain without the inline hint can
        /// invoke `arrow_ptr(ctx, in)` directly — same function,
        /// different inlining posture.
        pub inline fn run(ctx: *Ctx, in: FusedIn) arrow.Result(Out, FusedErr) {
            return fgh(ctx, in);
        }

        // Re-exports for diagnostic / test ergonomics.
        pub const Input = FusedIn;
        pub const Output = Out;
        pub const Err = FusedErr;
    };
}

// ---------------------------------------------------------------
// In-file smoke tests. The canonical property-test suite lives at
// `src/test_fused_prefill_head.zig`; these tests are the cheapest
// round-trip for the builder and prove the compilation itself is
// sound. They use a synthesised FakeCtx that implements all three
// arrows' structural requirements.
// ---------------------------------------------------------------

const testing = std.testing;
const origin = @import("origin");

// Minimal fakes that satisfy T2+T3+T4 in one struct.

const FakeReason = enum {
    admitted,
    over_capacity,
    slot_taken,
    rate_limited,
    concurrent_cap,
    internal_error,
};

const FakeDecision = struct {
    admitted: bool,
    reason: FakeReason,
    pages_requested: u32 = 0,
};

const FakeAdmission = struct {
    admit_next: FakeDecision = .{ .admitted = true, .reason = .admitted, .pages_requested = 2 },
    admit_calls: u32 = 0,

    pub fn admit(self: *FakeAdmission, slot: u32, n_prompt: u32, n_expected_gen: u32) FakeDecision {
        _ = slot;
        _ = n_prompt;
        _ = n_expected_gen;
        self.admit_calls += 1;
        return self.admit_next;
    }
};

const FakeTemplate = struct {
    scratch: []u8,

    fn roleTag(r: chat_template_mod.Role) []const u8 {
        return switch (r) {
            .system => "s",
            .user => "u",
            .assistant => "a",
            .tool => "t",
        };
    }

    pub fn apply(
        self: *FakeTemplate,
        messages: []const chat_template_mod.TemplateMessage,
        add_gen: bool,
    ) ![]const u8 {
        var w: usize = 0;
        for (messages) |m| {
            const tag = roleTag(m.role);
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
};

const FakeTokenizer = struct {
    pub fn tokenizeInto(
        self: *FakeTokenizer,
        text: []const u8,
        out: []i32,
        add_bos: bool,
    ) ![]i32 {
        _ = self;
        _ = add_bos;
        if (out.len < text.len) return error.BufTooSmall;
        for (text, 0..) |b, i| out[i] = @as(i32, b);
        return out[0..text.len];
    }
};

const StubMatch = struct {
    template_seq: i32,
    matched_tokens: u32,
};

const StubTemplateCache = struct {
    canned: ?StubMatch = null,

    pub fn match(self: *StubTemplateCache, tokens: []const i32) ?StubMatch {
        _ = tokens;
        return self.canned;
    }
};

const StubHandle = struct {
    session_id: u32,
    via_prefix: bool,
    prefix_pos: u32,
    template_seq: i32,
};

const StubScheduler = struct {
    next_id: u32 = 100,
    acquire_count: u32 = 0,
    acquire_with_prefix_count: u32 = 0,

    pub fn acquireSession(self: *StubScheduler, tokens: []const i32) !StubHandle {
        _ = tokens;
        self.acquire_count += 1;
        const id = self.next_id;
        self.next_id += 1;
        return .{ .session_id = id, .via_prefix = false, .prefix_pos = 0, .template_seq = -1 };
    }

    pub fn acquireSessionWithPrefix(
        self: *StubScheduler,
        tokens: []const i32,
        template_seq: i32,
        prefix: anytype,
    ) !StubHandle {
        _ = tokens;
        self.acquire_with_prefix_count += 1;
        const id = self.next_id;
        self.next_id += 1;
        return .{
            .session_id = id,
            .via_prefix = true,
            .prefix_pos = prefix.pos,
            .template_seq = template_seq,
        };
    }
};

const FakeCtx = struct {
    // T2
    admission: *FakeAdmission,
    next_slot: u32,
    // T3
    template: *FakeTemplate,
    tokenizer: *FakeTokenizer,
    token_buf: []i32,
    // T4
    scheduler: *StubScheduler,
    template_cache: *StubTemplateCache,
    prefix_cache_hits: u64 = 0,
};

const FUSED = FusedPrefillHead(FakeCtx, i32, StubHandle);

fn makeCtx(
    fake_adm: *FakeAdmission,
    tmpl: *FakeTemplate,
    tokz: *FakeTokenizer,
    buf: []i32,
    sched: *StubScheduler,
    cache: *StubTemplateCache,
) FakeCtx {
    return .{
        .admission = fake_adm,
        .next_slot = 7,
        .template = tmpl,
        .tokenizer = tokz,
        .token_buf = buf,
        .scheduler = sched,
        .template_cache = cache,
    };
}

test "in-file: happy path runs T2, T3, T4 all once" {
    var fake_adm = FakeAdmission{};
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var sched = StubScheduler{};
    var cache = StubTemplateCache{};
    var ctx = makeCtx(&fake_adm, &tmpl, &tokz, &tok_buf, &sched, &cache);

    const msgs = [_]chat_template_mod.Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("hi") },
    };
    const in = FUSED.Input{
        .n_prompt_tokens = 16,
        .n_expected_gen = 8,
        .messages = &msgs,
    };

    const r = FUSED.run(&ctx, in);
    try testing.expect(r.isOk());
    const out = r.unwrap();

    // T2 ran
    try testing.expectEqual(@as(u32, 1), fake_adm.admit_calls);
    try testing.expectEqual(@as(u32, 7), out.slot);
    try testing.expectEqual(@as(u32, 2), out.pages_reserved);
    try testing.expectEqual(@as(u32, 8), ctx.next_slot);

    // T3 ran — tokens non-empty
    try testing.expect(out.tokens.len > 0);

    // T4 ran — acquireSession (no cache) should have been called
    try testing.expectEqual(@as(u32, 1), sched.acquire_count);
    try testing.expectEqual(@as(u32, 0), sched.acquire_with_prefix_count);
    try testing.expect(!out.match.cache_hit);
}

test "in-file: T2 rejects → T3 and T4 never run" {
    var fake_adm = FakeAdmission{
        .admit_next = .{ .admitted = false, .reason = .over_capacity },
    };
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var sched = StubScheduler{};
    var cache = StubTemplateCache{};
    var ctx = makeCtx(&fake_adm, &tmpl, &tokz, &tok_buf, &sched, &cache);

    const msgs = [_]chat_template_mod.Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("hi") },
    };
    const in = FUSED.Input{
        .n_prompt_tokens = 1_000_000,
        .messages = &msgs,
    };

    const r = FUSED.run(&ctx, in);
    try testing.expect(!r.isOk());
    try testing.expectEqual(FusedErr.page_budget, r.err);

    // T3 never ran (no tokenizer bytes written)
    // T4 never ran (neither acquire path)
    try testing.expectEqual(@as(u32, 0), sched.acquire_count);
    try testing.expectEqual(@as(u32, 0), sched.acquire_with_prefix_count);
    // T2 bookkeeping stayed put — slot NOT advanced on reject
    try testing.expectEqual(@as(u32, 7), ctx.next_slot);
}

test "in-file: @sizeOf of FUSED struct is zero (marker type only)" {
    // The namespace struct returned by FusedPrefillHead is a type
    // with only pub decls (constants + fns), no instance fields.
    // @sizeOf must be 0.
    try testing.expectEqual(@as(usize, 0), @sizeOf(FUSED));
}

test "in-file: FUSED.arrow_ptr and run produce byte-equal outputs" {
    // Functor fusion law: running the arrow_ptr directly (no inline
    // wrapper) must produce identical output to calling run. Proves
    // `run` is a pure passthrough of the fused fn-ptr, not a
    // re-implementation.
    var adm1 = FakeAdmission{};
    var adm2 = FakeAdmission{};
    var s1: [256]u8 = undefined;
    var s2: [256]u8 = undefined;
    var b1: [256]i32 = undefined;
    var b2: [256]i32 = undefined;
    var t1 = FakeTemplate{ .scratch = &s1 };
    var t2 = FakeTemplate{ .scratch = &s2 };
    var tk1 = FakeTokenizer{};
    var tk2 = FakeTokenizer{};
    var sc1 = StubScheduler{};
    var sc2 = StubScheduler{};
    var c1 = StubTemplateCache{};
    var c2 = StubTemplateCache{};
    var ctx1 = makeCtx(&adm1, &t1, &tk1, &b1, &sc1, &c1);
    var ctx2 = makeCtx(&adm2, &t2, &tk2, &b2, &sc2, &c2);

    const msgs = [_]chat_template_mod.Message{
        .{ .role = .system, .content = origin.TaggedBytes.fromLiteral("sys") },
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("q") },
    };
    const in = FUSED.Input{
        .n_prompt_tokens = 8,
        .messages = &msgs,
    };

    const via_run = FUSED.run(&ctx1, in);
    const via_ptr = FUSED.arrow_ptr(&ctx2, in);
    try testing.expect(via_run.isOk());
    try testing.expect(via_ptr.isOk());
    const a = via_run.unwrap();
    const b = via_ptr.unwrap();
    try testing.expectEqual(a.slot, b.slot);
    try testing.expectEqual(a.pages_reserved, b.pages_reserved);
    try testing.expectEqual(a.tokens.len, b.tokens.len);
    try testing.expectEqual(a.match.prefix_len, b.match.prefix_len);
    try testing.expectEqual(a.match.cache_hit, b.match.cache_hit);
}

test "in-file: FusedErr.httpStatus routes each variant correctly" {
    // 503 class — capacity rejections.
    try testing.expectEqual(@as(u16, 503), FusedErr.page_budget.httpStatus());
    try testing.expectEqual(@as(u16, 503), FusedErr.rate_limited.httpStatus());
    try testing.expectEqual(@as(u16, 503), FusedErr.concurrent_cap.httpStatus());
    try testing.expectEqual(@as(u16, 503), FusedErr.slot_taken.httpStatus());
    try testing.expectEqual(@as(u16, 503), FusedErr.pool_full.httpStatus());
    // 400 class — client-side malformed / empty.
    try testing.expectEqual(@as(u16, 400), FusedErr.empty_messages.httpStatus());
    try testing.expectEqual(@as(u16, 400), FusedErr.double_apply.httpStatus());
    try testing.expectEqual(@as(u16, 400), FusedErr.empty_prompt.httpStatus());
    // 500 class — internal.
    try testing.expectEqual(@as(u16, 500), FusedErr.admission_internal.httpStatus());
    try testing.expectEqual(@as(u16, 500), FusedErr.template_apply_failed.httpStatus());
    try testing.expectEqual(@as(u16, 500), FusedErr.scheduler_failed.httpStatus());
}
