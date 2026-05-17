// test_m2_lease_constraint_prefix_integration.zig — M2 Phase 2-d
// precondition test.
//
// Before we touch src/modes/serve.zig (2725 LOC, high blast radius),
// confirm that the three M2 modules COMPOSE correctly as a single
// request flow. This is the "non-invasive integration test" step:
// exercises the happy path + abort path + prefix-hit path without
// depending on llama.cpp / HTTP / scheduler.
//
// If any of these tests fail, the Phase 2-d serve wiring is premature.
// If all pass, serve wiring becomes a mechanical refactor.
//
// Plane: Resource + Boundary composition smoke test.

const std = @import("std");

const lease = @import("runtime/execution_lease.zig");
const cr = @import("spec/constraint_registry.zig");
const ps = @import("scheduler/prefix_store.zig");

// ---------------------------------------------------------------------------
// Happy path: full walkthrough with grammar constraint + prefix hit.
// ---------------------------------------------------------------------------

test "M2 integration: happy path (grammar + prefix hit)" {
    const allocator = std.testing.allocator;

    // 1. ConstraintRegistry: JSON mode + jump-forward.
    const registry = cr.fromRequest(.{
        .json_mode = true,
        .jump_forward_allowed = true,
    });
    try std.testing.expect(registry.hasAnyConstraint());
    try std.testing.expect(registry.effectiveGrammar().len > 0);
    try std.testing.expectEqual(cr.GrammarPreset.json, registry.preset);

    // 2. PrefixStore: pre-register a long shared system prompt.
    var store = ps.PrefixStore.init(allocator, .{ .min_match_tokens = 8 });
    defer store.deinit();

    const system_prompt = [_]ps.Token{
        100, 101, 102, 103, 104, 105, 106, 107,
        108, 109, 110, 111, 112, 113, 114, 115,
    };
    const system_pages = [_]ps.PageId{ 10, 11, 12 };
    try store.insert(0x5051525354555657, &system_prompt, &system_pages);

    // 3. Incoming request shares the 16-token system prefix then diverges.
    const incoming = [_]ps.Token{
        100, 101, 102, 103, 104, 105, 106, 107,
        108, 109, 110, 111, 112, 113, 114, 115, // prefix
        200, 201, 202, // user query
    };
    const residency = store.lookup(&incoming);
    try std.testing.expect(residency.isHit());
    try std.testing.expectEqual(@as(u32, 16), residency.matched_tokens);

    // 4. Open a lease and walk all four states.
    var raw = try lease.RawRequest.init(allocator, "POST /v1/chat/completions body");
    const fingerprint: u64 = 0xDEADBEEFCAFE;
    const prepared = raw.prepare(fingerprint, .launch);

    try std.testing.expectEqual(fingerprint, prepared.id.fingerprint_hash);
    try std.testing.expectEqual(lease.DecisionKind.launch, prepared.id.decision_kind);

    // Pretend admission assigned slot 0 and we retained the matched pages.
    const scheduled = prepared.schedule(0, residency.matched_tokens);
    try std.testing.expectEqual(@as(u32, 0), scheduled.admission_slot);
    try std.testing.expectEqual(@as(u32, 16), scheduled.prefix_pages_retained);

    const completed = scheduled.complete(.success);
    try std.testing.expectEqual(lease.CompletionStatus.success, completed.status);
    completed.close();
}

// ---------------------------------------------------------------------------
// Abort path: admission reject → PreparedRequest.abort → 503-equivalent.
// ---------------------------------------------------------------------------

test "M2 integration: admission denied routes through PreparedRequest.abort" {
    const allocator = std.testing.allocator;

    const registry = cr.fromRequest(.{});
    try std.testing.expect(!registry.hasAnyConstraint());

    var raw = try lease.RawRequest.init(allocator, "rejected body");
    const prepared = raw.prepare(42, .reject);

    // Admission said no — short-circuit to CompletedRequest without
    // ever reaching Scheduled.
    const completed = prepared.abort(.oom);
    try std.testing.expectEqual(lease.CompletionStatus.oom, completed.status);
    try std.testing.expectEqual(@as(?u32, null), completed.admission_slot);
    try std.testing.expectEqual(@as(u32, 0), completed.prefix_pages_retained);
    completed.close();
}

// ---------------------------------------------------------------------------
// Cleanup ordering: LIFO hooks mirror the "defer sampler_free /
// defer admission.release / defer session.release" pattern serve.zig
// currently has, but now enforced by the lease type.
// ---------------------------------------------------------------------------

test "M2 integration: LIFO cleanup mirrors serve.zig defer order" {
    const Order = struct {
        events: std.ArrayListUnmanaged(u8),
        alloc: std.mem.Allocator,
    };
    const allocator = std.testing.allocator;
    var state = try allocator.create(Order);
    defer allocator.destroy(state);
    state.* = .{ .events = .empty, .alloc = allocator };
    defer state.events.deinit(allocator);

    const Fns = struct {
        fn freeSampler(ctx: ?*anyopaque) void {
            const s: *Order = @ptrCast(@alignCast(ctx.?));
            s.events.append(s.alloc, 'S') catch {};
        }
        fn releaseAdmission(ctx: ?*anyopaque) void {
            const s: *Order = @ptrCast(@alignCast(ctx.?));
            s.events.append(s.alloc, 'A') catch {};
        }
        fn releaseSession(ctx: ?*anyopaque) void {
            const s: *Order = @ptrCast(@alignCast(ctx.?));
            s.events.append(s.alloc, 'X') catch {};
        }
    };

    var raw = try lease.RawRequest.init(allocator, "body");
    const prepared = raw.prepare(1, .launch);
    var scheduled = prepared.schedule(0, 0);

    // Serve's historical defer order: defer sampler_free, then
    // admission.release, then session.release. Lease LIFO inverts,
    // so we register in the OPPOSITE order to reproduce it.
    try scheduled.onCleanup(.{ .ctx = state, .func = Fns.freeSampler });
    try scheduled.onCleanup(.{ .ctx = state, .func = Fns.releaseAdmission });
    try scheduled.onCleanup(.{ .ctx = state, .func = Fns.releaseSession });

    const completed = scheduled.complete(.success);
    completed.close();

    // Fired in LIFO: session, admission, sampler — matches
    // `defer session.release(); defer admission.release(); defer
    // sampler_free();` stack unwind.
    try std.testing.expectEqualSlices(u8, "XAS", state.events.items);
}

// ---------------------------------------------------------------------------
// Prefix mis-hit: short match below threshold → admission sees full
// effective_prompt (no pages retained, full prefill required).
// ---------------------------------------------------------------------------

test "M2 integration: prefix below threshold → zero residency" {
    const allocator = std.testing.allocator;
    var store = ps.PrefixStore.init(allocator, .{ .min_match_tokens = 32 });
    defer store.deinit();

    const tmpl = [_]ps.Token{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const pages = [_]ps.PageId{1};
    try store.insert(0, &tmpl, &pages);

    const req = [_]ps.Token{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const r = store.lookup(&req);
    try std.testing.expect(!r.isHit());

    // Lease pipeline reflects this: Scheduled.prefix_pages_retained = 0.
    var raw = try lease.RawRequest.init(allocator, "body");
    const prepared = raw.prepare(0, .launch);
    const scheduled = prepared.schedule(0, r.matched_tokens);
    try std.testing.expectEqual(@as(u32, 0), scheduled.prefix_pages_retained);
    const completed = scheduled.complete(.success);
    completed.close();
}

// ---------------------------------------------------------------------------
// Multi-request concurrency smoke: 100 concurrent leases through a
// shared PrefixStore do not leak. Catches allocator ownership bugs
// in the page-list copy path.
// ---------------------------------------------------------------------------

test "M2 integration: 100 concurrent lease+prefix cycles leak-free" {
    const allocator = std.testing.allocator;
    var store = ps.PrefixStore.init(allocator, .{ .min_match_tokens = 3, .max_entries = 32 });
    defer store.deinit();

    // Seed 10 templates with overlapping prefixes.
    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        const tmpl = [_]ps.Token{ @intCast(i), @intCast(i + 1), @intCast(i + 2), @intCast(i + 3) };
        const pages = [_]ps.PageId{@intCast(i)};
        try store.insert(@intCast(i), &tmpl, &pages);
    }

    // Run 100 lease cycles.
    var j: u32 = 0;
    while (j < 100) : (j += 1) {
        const needle = [_]ps.Token{ @intCast(j % 10), @intCast((j % 10) + 1), @intCast((j % 10) + 2), @intCast((j % 10) + 3) };
        const residency = store.lookup(&needle);
        const registry = cr.fromRequest(.{ .json_mode = true });
        _ = registry;

        var raw = try lease.RawRequest.init(allocator, "body");
        const prepared = raw.prepare(@intCast(j), .launch);
        const scheduled = prepared.schedule(@intCast(j % 16), residency.matched_tokens);
        const completed = scheduled.complete(.success);
        completed.close();
    }
}
