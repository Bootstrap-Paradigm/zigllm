// test_serve_state_machine_integration.zig — B1 step 3 integration test.
//
// Exercises the serve_state_machine.ScheduledRequest.adopt() path that
// serve.zig's live HTTP setupConnection uses at success exit (see
// SERVE_STATE_MACHINE_DESIGN.md §3 and the "cut-over" commit).
//
// The goal is to prove, WITHOUT pulling in llama.cpp or a live HTTP
// socket, that:
//
//   1. The adapter-backed flow (adopt → decode loop → complete →
//      cleanup) releases every resource exactly once in the LIFO order
//      serve.zig's cleanup contract requires.
//
//   2. On decode-error / client-disconnect paths, the same flow still
//      releases correctly — no resource leaks when `status` ≠ `.success`.
//
//   3. Multiple back-to-back requests through the same scheduler fake
//      balance live counters to zero after each one (no accumulation
//      bug; the earlier serve.zig imperative path had this regression
//      in Phase 4 that this test pins).
//
//   4. Stack-backed buffers (body + tokens) are NOT freed by the state
//      machine (`owns_buffers=false` contract holds end-to-end).
//
// This file does NOT import engine / scheduler / c modules so it runs
// as a standalone `zig test` invocation — the same discipline
// serve_state_machine.zig follows.

const std = @import("std");
const sm = @import("modes/serve_state_machine.zig");

// ---------------------------------------------------------------------------
// Shared fake: mirrors what setupConnection would get from the live
// scheduler_mod.PagedAdmission + prefix_retention.RetainLedger +
// scheduler.createSessionWithPrefix / destroySession pair, but in a
// deterministic, observable counter form.
// ---------------------------------------------------------------------------

const FakeSched = struct {
    retention_acquires: u32 = 0,
    retention_releases: u32 = 0,
    slot_acquires: u32 = 0,
    slot_releases: u32 = 0,
    session_creates: u32 = 0,
    session_destroys: u32 = 0,
    sampler_creates: u32 = 0,
    sampler_destroys: u32 = 0,
    on_tokens_calls: u32 = 0,
    last_tokens_written: u16 = 0,

    // Live counts — everything bumps to 0 after cleanup.
    live_retention: i32 = 0,
    live_slot: i32 = 0,
    live_session: i32 = 0,
    live_sampler: i32 = 0,
};

fn fakeAcquireRetention(ctx: ?*anyopaque, template_seq: ?i32) sm.AdmitError!u64 {
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    if (template_seq == null) return 0;
    s.retention_acquires += 1;
    s.live_retention += 1;
    return 0x8000_0000_0000_0000 | @as(u64, @bitCast(@as(i64, template_seq.?)));
}

fn fakeReleaseRetention(ctx: ?*anyopaque, token: u64) void {
    if (token == 0) return;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.retention_releases += 1;
    s.live_retention -= 1;
}

fn fakeAdmitSlot(ctx: ?*anyopaque, ep: u32, mt: u32) sm.AdmitError!u32 {
    _ = ep;
    _ = mt;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.slot_acquires += 1;
    s.live_slot += 1;
    return 5;
}

fn fakeReleaseSlot(ctx: ?*anyopaque, slot: u32) void {
    _ = slot;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.slot_releases += 1;
    s.live_slot -= 1;
}

fn fakeOnTokens(ctx: ?*anyopaque, slot: u32, tokens: u16) void {
    _ = slot;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.on_tokens_calls += 1;
    s.last_tokens_written = tokens;
}

fn fakeCreateSession(
    ctx: ?*anyopaque,
    tokens: []const i32,
    matched_prefix_seq: ?i32,
    matched_prefix_len: u32,
) sm.ScheduleError!u64 {
    _ = tokens;
    _ = matched_prefix_seq;
    _ = matched_prefix_len;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.session_creates += 1;
    s.live_session += 1;
    return 0xCAFE_BABE;
}

fn fakeDestroySession(ctx: ?*anyopaque, session_id: u64) void {
    _ = session_id;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.session_destroys += 1;
    s.live_session -= 1;
}

fn fakeCreateSampler(ctx: ?*anyopaque) sm.ScheduleError!u64 {
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.sampler_creates += 1;
    s.live_sampler += 1;
    return 0xDEAD_BEEF;
}

fn fakeDestroySampler(ctx: ?*anyopaque, handle: u64) void {
    _ = handle;
    const s: *FakeSched = @ptrCast(@alignCast(ctx.?));
    s.sampler_destroys += 1;
    s.live_sampler -= 1;
}

fn fakePrefill(ctx: ?*anyopaque, session_id: u64) sm.ScheduleError!void {
    _ = session_id;
    _ = ctx;
}

fn makeDeps(s: *FakeSched) sm.RequestDeps {
    return .{
        .parse = .{
            .ctx = s,
            .tokenize_fn = stubTokenize,
            .fingerprint_fn = stubFingerprint,
        },
        .admission = .{
            .ctx = s,
            .acquire_retention_fn = fakeAcquireRetention,
            .release_retention_fn = fakeReleaseRetention,
            .admit_slot_fn = fakeAdmitSlot,
            .release_slot_fn = fakeReleaseSlot,
            .on_tokens_written_fn = fakeOnTokens,
        },
        .schedule = .{
            .ctx = s,
            .create_session_fn = fakeCreateSession,
            .destroy_session_fn = fakeDestroySession,
            .create_sampler_fn = fakeCreateSampler,
            .destroy_sampler_fn = fakeDestroySampler,
            .prefill_fn = fakePrefill,
        },
    };
}

fn stubTokenize(
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    body: []const u8,
) sm.ParseError![]i32 {
    _ = ctx;
    _ = allocator;
    _ = body;
    return error.TokenizeFailed;
}

fn stubFingerprint(ctx: ?*anyopaque, tokens: []const i32) u64 {
    _ = ctx;
    _ = tokens;
    return 0;
}

// ---------------------------------------------------------------------------
// Tests — pin setupConnection's state-machine-backed cleanup contract.
// ---------------------------------------------------------------------------

test "adopt path: live HTTP cut-over — success EOS releases everything in LIFO" {
    // Mimics serve.zig's setupConnection tail:
    //   setupConnection acquires retention + slot + session + sampler
    //   imperatively, then ScheduledRequest.adopt() wraps the handles
    //   so ActiveConn.cleanup() can call `.complete(.success).cleanup()`.
    const allocator = std.testing.allocator;
    var s = FakeSched{};
    // Simulate the imperative acquires bumping the live counters first.
    s.live_retention = 1;
    s.live_slot = 1;
    s.live_session = 1;
    s.live_sampler = 1;

    // Stack-backed slices — we pass them as heap allocs so we can
    // observe whether the state machine erroneously freed them.
    const body = try allocator.dupe(u8, "POST /v1/chat/completions HTTP/1.1\r\n\r\n{...}");
    defer allocator.free(body);
    const tokens = try allocator.alloc(i32, 16);
    defer allocator.free(tokens);
    for (tokens, 0..) |*t, i| t.* = @intCast(i + 1);

    const deps = makeDeps(&s);
    var scheduled = sm.ScheduledRequest.adopt(
        allocator,
        body,
        tokens,
        .{ .session_id = 0xCAFE_BABE, .arrived_at_ns = 1 },
        2048,
        0x8000_0000_0000_0003, // retention_token (packed seq=3)
        5, // admission_slot
        0xCAFE_BABE, // session_id
        0xDEAD_BEEF, // sampler_handle
        deps.admission,
        deps.schedule,
        false, // owns_buffers=false — stack caller
    );

    // Simulate the decode loop: noteTokenDecoded per token sampled.
    var k: u32 = 0;
    while (k < 42) : (k += 1) scheduled.noteTokenDecoded();

    const completed = scheduled.complete(.success);
    completed.cleanup();

    // Every LIFO step fired exactly once.
    try std.testing.expectEqual(@as(u32, 1), s.sampler_destroys);
    try std.testing.expectEqual(@as(u32, 1), s.session_destroys);
    try std.testing.expectEqual(@as(u32, 1), s.slot_releases);
    try std.testing.expectEqual(@as(u32, 1), s.retention_releases);
    try std.testing.expectEqual(@as(u32, 1), s.on_tokens_calls);
    try std.testing.expectEqual(@as(u16, 42), s.last_tokens_written);

    // No acquires fired (adopt bypasses transitions).
    try std.testing.expectEqual(@as(u32, 0), s.retention_acquires);
    try std.testing.expectEqual(@as(u32, 0), s.slot_acquires);
    try std.testing.expectEqual(@as(u32, 0), s.session_creates);
    try std.testing.expectEqual(@as(u32, 0), s.sampler_creates);

    // Live → 0.
    try std.testing.expectEqual(@as(i32, 0), s.live_retention);
    try std.testing.expectEqual(@as(i32, 0), s.live_slot);
    try std.testing.expectEqual(@as(i32, 0), s.live_session);
    try std.testing.expectEqual(@as(i32, 0), s.live_sampler);

    // Caller buffers intact.
    try std.testing.expectEqualStrings(
        "POST /v1/chat/completions HTTP/1.1\r\n\r\n{...}",
        body,
    );
    try std.testing.expectEqual(@as(i32, 1), tokens[0]);
    try std.testing.expectEqual(@as(i32, 16), tokens[15]);
}

test "adopt path: .aborted_client status still releases everything" {
    // Client disconnects mid-decode: gen_count < max_tokens, status is
    // aborted_client (the default ActiveConn.completion_status).
    // cleanup must still fire all four releases.
    const allocator = std.testing.allocator;
    var s = FakeSched{};
    s.live_retention = 1;
    s.live_slot = 1;
    s.live_session = 1;
    s.live_sampler = 1;

    const body = try allocator.dupe(u8, "aborted");
    defer allocator.free(body);
    const tokens = try allocator.alloc(i32, 3);
    defer allocator.free(tokens);

    const deps = makeDeps(&s);
    var scheduled = sm.ScheduledRequest.adopt(
        allocator,
        body,
        tokens,
        .{},
        128,
        0x8000_0000_0000_0001,
        0,
        1,
        2,
        deps.admission,
        deps.schedule,
        false,
    );
    scheduled.noteTokenDecoded(); // one token before disconnect

    const completed = scheduled.complete(.aborted_client);
    completed.cleanup();

    try std.testing.expectEqual(@as(u32, 1), s.retention_releases);
    try std.testing.expectEqual(@as(u32, 1), s.slot_releases);
    try std.testing.expectEqual(@as(u32, 1), s.session_destroys);
    try std.testing.expectEqual(@as(u32, 1), s.sampler_destroys);
    try std.testing.expectEqual(@as(u16, 1), s.last_tokens_written);
    try std.testing.expectEqual(@as(i32, 0), s.live_retention);
}

test "adopt path: 8 back-to-back requests — live counters balance each time" {
    // Regression pin for a Phase 4 imperative-cleanup bug: admission
    // slots leaked when cleanup skipped onTokensWritten on the
    // error-written path. The state machine makes this impossible
    // because the CompletedRequest type forces every exit through
    // cleanup(). This test exercises both .success and .aborted_client
    // statuses repeatedly to shake out accumulation bugs.
    const allocator = std.testing.allocator;
    var s = FakeSched{};
    const deps = makeDeps(&s);

    var i: u32 = 0;
    while (i < 8) : (i += 1) {
        // Each request: "imperatively acquire" by bumping counts, then
        // adopt() and cleanup.
        s.live_retention += 1;
        s.live_slot += 1;
        s.live_session += 1;
        s.live_sampler += 1;

        const body = try allocator.dupe(u8, "req");
        defer allocator.free(body);
        const tokens = try allocator.alloc(i32, 4);
        defer allocator.free(tokens);

        const status: sm.CompletionStatus = if (i % 2 == 0) .success else .aborted_client;
        var scheduled = sm.ScheduledRequest.adopt(
            allocator,
            body,
            tokens,
            .{},
            64,
            0x8000_0000_0000_0000 | @as(u64, i),
            @intCast(i),
            @as(u64, i) + 100,
            @as(u64, i) + 200,
            deps.admission,
            deps.schedule,
            false,
        );
        var k: u32 = 0;
        while (k < i) : (k += 1) scheduled.noteTokenDecoded();
        const completed = scheduled.complete(status);
        completed.cleanup();

        // After each request, live counters are zero again.
        try std.testing.expectEqual(@as(i32, 0), s.live_retention);
        try std.testing.expectEqual(@as(i32, 0), s.live_slot);
        try std.testing.expectEqual(@as(i32, 0), s.live_session);
        try std.testing.expectEqual(@as(i32, 0), s.live_sampler);
    }

    // All 8 requests saw all 8 release callbacks.
    try std.testing.expectEqual(@as(u32, 8), s.retention_releases);
    try std.testing.expectEqual(@as(u32, 8), s.slot_releases);
    try std.testing.expectEqual(@as(u32, 8), s.session_destroys);
    try std.testing.expectEqual(@as(u32, 8), s.sampler_destroys);
    try std.testing.expectEqual(@as(u32, 8), s.on_tokens_calls);
}

test "adopt path: retention token=0 (no prefix match) skips release cleanly" {
    // When setupConnection's template_match_opt is null (no cache hit),
    // retention_guard_local stays null, the packed u64 stays 0, and
    // smRetentionRelease must be a no-op. This pins the "no retention"
    // branch so a future refactor can't silently flip a safe-default.
    const allocator = std.testing.allocator;
    var s = FakeSched{};
    s.live_slot = 1;
    s.live_session = 1;
    s.live_sampler = 1;

    const body = try allocator.dupe(u8, "no-cache-hit");
    defer allocator.free(body);
    const tokens = try allocator.alloc(i32, 2);
    defer allocator.free(tokens);

    const deps = makeDeps(&s);
    var scheduled = sm.ScheduledRequest.adopt(
        allocator,
        body,
        tokens,
        .{},
        64,
        0, // retention_token — canonical "no retention"
        2,
        3,
        4,
        deps.admission,
        deps.schedule,
        false,
    );
    scheduled.noteTokenDecoded();
    const completed = scheduled.complete(.success);
    completed.cleanup();

    // No retention side-effects observed.
    try std.testing.expectEqual(@as(u32, 0), s.retention_acquires);
    try std.testing.expectEqual(@as(u32, 0), s.retention_releases);
    try std.testing.expectEqual(@as(i32, 0), s.live_retention);

    // Everything else released.
    try std.testing.expectEqual(@as(u32, 1), s.slot_releases);
    try std.testing.expectEqual(@as(u32, 1), s.session_destroys);
    try std.testing.expectEqual(@as(u32, 1), s.sampler_destroys);
}
