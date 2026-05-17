// prefix_match.zig — HTTP arrow T4 of the setupConnection pipeline.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis C (Arrow pipeline) × axis D
// (Linear SessionHandle) × axis E (Refinement boundary).
//
// Position in the pipeline:
//
//   RequestParse → AdmissionGate → ChatTemplateApply →
//   >>> PrefixMatch <<< → GrammarResolve → ResponseEmit
//
// Contract:
//
//   Arrow(Ctx, TokenArr, MatchedSession, PrefixErr)
//
// where
//   TokenArr        = []const Token  (post chat-template)
//   MatchedSession  = { handle: SessionHandle, match: MatchResult }
//   MatchResult     = { prefix_len: u32, cache_hit: bool }
//   PrefixErr       = error union (PoolFull, PromptTooLong, EmptyPrompt, ...)
//
// Two foundations this arrow exercises:
//
//   axis D — uses `Scheduler.acquireSessionWithPrefix` (the handle-
//     returning API), NOT raw `createSessionWithPrefix`. This keeps
//     the SessionHandle linear-capability discipline flowing through
//     the arrow pipeline. Downstream arrows (Grammar, ResponseEmit)
//     get a handle whose `.destroy()` nulls the id on use.
//
//   axis E — builds the prefix via `EffectivePrefix.fromMatch(matched,
//     total)` which saturates when `matched >= total` (full-match
//     case). Without saturation the scheduler's `n_past == n_tokens`
//     race fires, prefill batch collapses to 0, and llama_decode
//     returns rc=-1 / BatchFull (fixed in commit 3d79cd3).
//
// Why this arrow is isolated (not a helper inlined in setupConnection):
//
//   Even though matching is one TemplateCache call + one scheduler
//   call, the logic has three branches (hit/miss/full-match) with
//   distinct invariants. Inline, each branch bleeds into the 500-LOC
//   setupConnection state machine — the full-match case got wrong
//   three times historically (commits 3d79cd3, 7f91b88, one unmerged).
//   A dedicated arrow with property tests pins the invariants once
//   and the type signature forces correctness at the boundary.
//
// The module is generic over Scheduler + TemplateCache so the
// property tests can wire a stub scheduler without pulling in
// llama.cpp. Production serve.zig instantiates with the real types.

const std = @import("std");

// Wired via build.zig named imports because Zig 0.15 forbids bare
// `@import("../x.zig")` across module-root boundaries. In the
// production build (serve.zig path) these same named imports are
// provided against the real modules. See
// reference_zig_0_15_module_patterns memory.
const arrow_mod = @import("arrow");
const boundaries = @import("boundaries");
pub const EffectivePrefix = boundaries.EffectivePrefix;

pub const Arrow = arrow_mod.Arrow;
pub const Result = arrow_mod.Result;

/// Structural result of a prefix-match attempt. `cache_hit == false`
/// means the match fell below TemplateCache's 16-token cutoff or
/// no templates matched; `prefix_len == 0` in that case and the
/// session was created via the no-prefix path.
///
/// When `cache_hit == true`, `prefix_len` is the `EffectivePrefix.pos`
/// actually handed to the scheduler — i.e., AFTER `fromMatch`
/// saturation. The invariant `prefix_len < tokens.len` always holds
/// here, even if the template matched the prompt 100%.
pub const MatchResult = struct {
    prefix_len: u32,
    cache_hit: bool,
};

/// The output of the arrow — paired handle + diagnostic. Downstream
/// arrows consume the handle; `match` is retained for tracing /
/// metrics / retention-guard accounting. The handle is linear: caller
/// owns exactly one `.destroy()` call along any path through the rest
/// of the pipeline (success OR error).
pub fn MatchedSession(comptime Handle: type) type {
    return struct {
        handle: Handle,
        match: MatchResult,
    };
}

/// Error domain for this arrow. Deliberately small — most scheduler
/// failures are "can't acquire" in disguise. The arrow framework's
/// `Result(.err = ...)` short-circuits the rest of the pipeline.
pub const PrefixErr = error{
    PoolFull,
    PromptTooLong,
    EmptyPrompt,
    SchedulerFailed,
};

/// Build a prefix-match arrow specialised to concrete `Scheduler`,
/// `TemplateCache`, `Token`, and `Ctx` types.
///
///   - Scheduler must expose:
///       fn acquireSession(*Scheduler, []const Token) !Handle
///       fn acquireSessionWithPrefix(*Scheduler, []const Token,
///                                   SeqId, EffectivePrefix) !Handle
///   - TemplateCache must expose:
///       fn match(*TemplateCache, []const Token) ?Match
///       where Match has `.template_seq: SeqId` and `.matched_tokens: u32`.
///   - Ctx must expose:
///       scheduler:       *Scheduler
///       template_cache:  *TemplateCache
///       prefix_cache_hits: u64    (counter bumped on each hit)
///
/// This contract is enforced by duck-typing at comptime — any
/// missing method surfaces as a compile error at the arrow call
/// site, not a runtime nil deref.
pub fn prefixMatchArrow(
    comptime Ctx: type,
    comptime Token: type,
    comptime Handle: type,
) Arrow(Ctx, []const Token, MatchedSession(Handle), PrefixErr) {
    const MS = MatchedSession(Handle);

    return struct {
        fn run(ctx: *Ctx, tokens: []const Token) Result(MS, PrefixErr) {
            if (tokens.len == 0) return .{ .err = error.EmptyPrompt };

            const total: u32 = @intCast(tokens.len);

            if (ctx.template_cache.match(tokens)) |m| {
                // axis E: saturate at total-1 so at least one suffix
                // token remains for the first-logit decode step.
                const prefix = EffectivePrefix.fromMatch(m.matched_tokens, total);
                // Invariant check — refinement type should have
                // handled this, but we assert for audit/debug.
                std.debug.assert(prefix.pos < total);

                // axis D: handle-returning acquire.
                const handle = ctx.scheduler.acquireSessionWithPrefix(
                    tokens,
                    m.template_seq,
                    prefix,
                ) catch |e| return .{ .err = mapSchedErr(e) };

                ctx.prefix_cache_hits += 1;
                return .{ .ok = .{
                    .handle = handle,
                    .match = .{ .prefix_len = prefix.pos, .cache_hit = true },
                } };
            }

            // Miss — no eligible template. Create a session with
            // no prefix. Still axis D: handle-returning acquire.
            const handle = ctx.scheduler.acquireSession(tokens) catch |e|
                return .{ .err = mapSchedErr(e) };
            return .{ .ok = .{
                .handle = handle,
                .match = .{ .prefix_len = 0, .cache_hit = false },
            } };
        }
    }.run;
}

/// Map scheduler's errors to our closed PrefixErr set. Unknown errors
/// fold to SchedulerFailed so this arrow never leaks an unbounded
/// error type into the pipeline. If a new scheduler error should
/// have distinct handling, add a variant here AND in serve.zig's
/// error-response switch.
fn mapSchedErr(e: anyerror) PrefixErr {
    return switch (e) {
        error.PoolFull => error.PoolFull,
        error.PromptTooLong => error.PromptTooLong,
        error.EmptyPrompt => error.EmptyPrompt,
        else => error.SchedulerFailed,
    };
}

// ---------------------------------------------------------------
// Tests — exercise full-match / partial-match / no-match /
// saturation invariant / cache-hit counter.
// ---------------------------------------------------------------

const testing = std.testing;

const TestToken = i32;
const TestSeqId = i32;

/// Minimal stub for the match record that TemplateCache.match returns.
const StubMatch = struct {
    template_seq: TestSeqId,
    matched_tokens: u32,
};

/// Fake TemplateCache that returns a pre-canned match (or null).
const StubCache = struct {
    canned: ?StubMatch,

    pub fn match(self: *StubCache, tokens: []const TestToken) ?StubMatch {
        _ = tokens;
        return self.canned;
    }
};

/// Fake Handle that records the scheduler call it came from. The real
/// `Handle(Scheduler)` wraps a SessionId + scheduler back-pointer;
/// for property tests we only need to assert which acquire path ran.
const StubHandle = struct {
    session_id: u32,
    via_prefix: bool,
    prefix_pos: u32, // 0 if via no-prefix path
    template_seq: TestSeqId, // -1 if no prefix
};

/// Fake Scheduler that implements the two acquire methods. Tracks
/// call counts + the EffectivePrefix it was handed, so tests can
/// assert the saturation invariant at the API boundary.
const StubScheduler = struct {
    next_id: u32 = 1,
    acquire_count: u32 = 0,
    acquire_with_prefix_count: u32 = 0,
    last_prefix_pos: u32 = std.math.maxInt(u32),
    last_template_seq: TestSeqId = -1,

    pub fn acquireSession(self: *StubScheduler, tokens: []const TestToken) !StubHandle {
        _ = tokens;
        self.acquire_count += 1;
        const id = self.next_id;
        self.next_id += 1;
        return .{
            .session_id = id,
            .via_prefix = false,
            .prefix_pos = 0,
            .template_seq = -1,
        };
    }

    pub fn acquireSessionWithPrefix(
        self: *StubScheduler,
        tokens: []const TestToken,
        template_seq: TestSeqId,
        prefix: EffectivePrefix,
    ) !StubHandle {
        _ = tokens;
        self.acquire_with_prefix_count += 1;
        self.last_prefix_pos = prefix.pos;
        self.last_template_seq = template_seq;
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

const TestCtx = struct {
    scheduler: *StubScheduler,
    template_cache: *StubCache,
    prefix_cache_hits: u64 = 0,
};

const TestArrow = prefixMatchArrow(TestCtx, TestToken, StubHandle);

test "partial-match: cache_hit=true, prefix_len = matched, counter bumps" {
    var sched = StubScheduler{};
    var cache = StubCache{ .canned = .{ .template_seq = 3, .matched_tokens = 20 } };
    var ctx = TestCtx{ .scheduler = &sched, .template_cache = &cache };

    const tokens = [_]TestToken{0} ** 64; // 64 total, 20 matched → partial
    const r = TestArrow(&ctx, &tokens);

    try testing.expect(r.isOk());
    const ms = r.unwrap();
    try testing.expect(ms.match.cache_hit);
    try testing.expectEqual(@as(u32, 20), ms.match.prefix_len);
    try testing.expect(ms.handle.via_prefix);
    try testing.expectEqual(@as(u32, 20), ms.handle.prefix_pos);
    try testing.expectEqual(@as(TestSeqId, 3), ms.handle.template_seq);
    try testing.expectEqual(@as(u32, 1), sched.acquire_with_prefix_count);
    try testing.expectEqual(@as(u32, 0), sched.acquire_count);
    try testing.expectEqual(@as(u64, 1), ctx.prefix_cache_hits);
}

test "no-match: cache_hit=false, prefix_len=0, no counter bump" {
    var sched = StubScheduler{};
    var cache = StubCache{ .canned = null };
    var ctx = TestCtx{ .scheduler = &sched, .template_cache = &cache };

    const tokens = [_]TestToken{0} ** 32;
    const r = TestArrow(&ctx, &tokens);

    try testing.expect(r.isOk());
    const ms = r.unwrap();
    try testing.expect(!ms.match.cache_hit);
    try testing.expectEqual(@as(u32, 0), ms.match.prefix_len);
    try testing.expect(!ms.handle.via_prefix);
    try testing.expectEqual(@as(u32, 0), sched.acquire_with_prefix_count);
    try testing.expectEqual(@as(u32, 1), sched.acquire_count);
    try testing.expectEqual(@as(u64, 0), ctx.prefix_cache_hits);
}

test "full-match: axis E saturates prefix.pos < tokens.len" {
    // This is THE invariant axis E was built to protect. A template
    // that matches the full prompt (matched_tokens == tokens.len)
    // must NOT produce prefix.pos == tokens.len — the scheduler
    // would claim 100% cached, prefill batch would collapse to 0,
    // and llama_decode would fail with rc=-1 / BatchFull.
    var sched = StubScheduler{};
    var cache = StubCache{ .canned = .{ .template_seq = 5, .matched_tokens = 50 } };
    var ctx = TestCtx{ .scheduler = &sched, .template_cache = &cache };

    const tokens = [_]TestToken{0} ** 50; // matched == total
    const r = TestArrow(&ctx, &tokens);

    try testing.expect(r.isOk());
    const ms = r.unwrap();
    try testing.expect(ms.match.cache_hit);
    // Saturated: prefix.pos == total - 1 == 49, NOT 50.
    try testing.expectEqual(@as(u32, 49), ms.match.prefix_len);
    try testing.expect(ms.match.prefix_len < tokens.len);
    // Scheduler was handed the refined prefix, not the raw match.
    try testing.expectEqual(@as(u32, 49), sched.last_prefix_pos);
    try testing.expect(sched.last_prefix_pos < tokens.len);
    try testing.expectEqual(@as(u64, 1), ctx.prefix_cache_hits);
}

test "match exceeding tokens.len also saturates (defense in depth)" {
    // Shouldn't happen in practice (TemplateCache caps at min(n_tokens,
    // tokens.len)) but if it ever did — e.g., a buggy cache returning
    // matched_tokens > tokens.len — the refinement still saturates.
    var sched = StubScheduler{};
    var cache = StubCache{ .canned = .{ .template_seq = 2, .matched_tokens = 100 } };
    var ctx = TestCtx{ .scheduler = &sched, .template_cache = &cache };

    const tokens = [_]TestToken{0} ** 40; // matched > total
    const r = TestArrow(&ctx, &tokens);

    try testing.expect(r.isOk());
    const ms = r.unwrap();
    try testing.expectEqual(@as(u32, 39), ms.match.prefix_len);
    try testing.expect(ms.match.prefix_len < tokens.len);
}

test "cache-hit counter increments across multiple calls" {
    var sched = StubScheduler{};
    var cache = StubCache{ .canned = .{ .template_seq = 1, .matched_tokens = 18 } };
    var ctx = TestCtx{ .scheduler = &sched, .template_cache = &cache };

    const tokens = [_]TestToken{0} ** 32;
    _ = TestArrow(&ctx, &tokens);
    _ = TestArrow(&ctx, &tokens);
    _ = TestArrow(&ctx, &tokens);

    try testing.expectEqual(@as(u64, 3), ctx.prefix_cache_hits);
    try testing.expectEqual(@as(u32, 3), sched.acquire_with_prefix_count);
    try testing.expectEqual(@as(u32, 0), sched.acquire_count);

    // Now flip to miss — counter should NOT increment further.
    cache.canned = null;
    _ = TestArrow(&ctx, &tokens);
    try testing.expectEqual(@as(u64, 3), ctx.prefix_cache_hits);
    try testing.expectEqual(@as(u32, 1), sched.acquire_count);
}

test "empty prompt returns EmptyPrompt error without touching scheduler" {
    var sched = StubScheduler{};
    var cache = StubCache{ .canned = null };
    var ctx = TestCtx{ .scheduler = &sched, .template_cache = &cache };

    const tokens = [_]TestToken{};
    const r = TestArrow(&ctx, &tokens);

    try testing.expect(!r.isOk());
    try testing.expectEqual(@as(u32, 0), sched.acquire_count);
    try testing.expectEqual(@as(u32, 0), sched.acquire_with_prefix_count);
    try testing.expectEqual(@as(u64, 0), ctx.prefix_cache_hits);
}
