//! test_constraint_state_session_cache.zig — U7 foundation property suite.
//!
//! Covers:
//!   C1 hit idempotence               two identical calls return same value
//!   C2 same-input hit does not recompute (counter invariant via shim spec)
//!   C3 different-input miss recomputes on every axis
//!   C4 invalidate then getOrMerge recomputes even with identical inputs
//!   C5 hash-pair asymmetry           hashPair(a,b) != hashPair(b,a) when a != b
//!   C6 Monoid law preserved          getOrMerge(a,b).payload == State.merge(a,b).payload
//!   C7 hot-path shape (smoke)        no-error-return on built-in spec hit path
//!
//! Runs as its own step: `zig build test-constraint-state-session-cache`.

const std = @import("std");
const cs = @import("constraint_state");
const cache_mod = @import("constraint_state_session_cache");

const BuiltInState = cs.BuiltInState;
const SessionCache = cache_mod.SessionCache;
const hashPair = cache_mod.hashPair;

const testing = std.testing;

// ===========================================================================
// Corpus — mirror of test_constraint_state.zig shape; 10 payloads across
// every axis. O(N²) pair coverage = 100 iterations per sweep = fast.
// ===========================================================================

fn p(args: struct {
    grammar: []const u8 = "",
    preset: cs.PresetTag = cs.PRESET_NONE,
    response_format: cs.ResponseFormatTag = cs.RESPONSE_FORMAT_TEXT,
    pld_session: []const u8 = "",
    jump_forward: bool = false,
    grammar_cache: bool = false,
}) BuiltInState {
    return BuiltInState.fromPayload(.{
        .grammar = args.grammar,
        .preset = args.preset,
        .response_format = args.response_format,
        .pld_session = args.pld_session,
        .jump_forward = args.jump_forward,
        .grammar_cache = args.grammar_cache,
    });
}

fn corpus() [10]BuiltInState {
    // Note on identities (see `src/runtime/constraint_state.zig` §BuiltIn*):
    //   `BuiltInState.empty()` sets `jump_forward=true` (AND-monoid top) and
    //   `grammar_cache=false` (OR-monoid top). So the *non-identity* values
    //   on those two bool axes are `false` and `true` respectively — that's
    //   what we vary in corpus entries 7/8 so each entry is genuinely
    //   distinct from `empty()` (entry 0). Picking the identity value on
    //   a bool axis silently aliases back to entry 0.
    return .{
        BuiltInState.empty(), // 0 · { jf=true, gc=false, rest=identities }
        p(.{ .grammar = "root ::= \"a\"" }),
        p(.{ .grammar = "root ::= \"b\"" }),
        p(.{ .preset = cs.PRESET_JSON }),
        p(.{ .response_format = cs.RESPONSE_FORMAT_JSON_OBJECT }),
        p(.{ .pld_session = "sess-1" }),
        p(.{ .pld_session = "sess-2" }),
        // Entry 7: flip jump_forward off the identity. `p(.{})` defaults
        // to jump_forward=false, which is already non-identity → entry 7
        // is BuiltInState with jf=false + gc=false (distinct from
        // empty's jf=true + gc=false).
        p(.{ .jump_forward = false, .grammar_cache = false }),
        // Entry 8: grammar_cache=true (non-identity on gc axis). Kept
        // jump_forward=false so it stays distinct from both empty() and
        // entry 7.
        p(.{ .grammar_cache = true }),
        p(.{
            .grammar = "root ::= \"z\"",
            .preset = cs.PRESET_JSON,
            .response_format = cs.RESPONSE_FORMAT_JSON_OBJECT,
            .pld_session = "sess-3",
            .jump_forward = true,
            .grammar_cache = true,
        }),
    };
}

/// Structural payload equality across all 6 axes. Preferable to
/// `std.meta.eql` here because two of the axes are `[]const u8` whose
/// slice headers (ptr+len) may differ even when the bytes agree —
/// `std.meta.eql` compares slice headers, not bytes.
fn payloadBytesEq(a: BuiltInState.Payload, b: BuiltInState.Payload) bool {
    if (!std.mem.eql(u8, a.grammar, b.grammar)) return false;
    if (a.preset != b.preset) return false;
    if (a.response_format != b.response_format) return false;
    if (!std.mem.eql(u8, a.pld_session, b.pld_session)) return false;
    if (a.jump_forward != b.jump_forward) return false;
    if (a.grammar_cache != b.grammar_cache) return false;
    return true;
}

// ===========================================================================
// C1 · hit idempotence
// ===========================================================================

test "C1 · hit idempotence: repeat call with identical inputs returns same value" {
    const states = corpus();
    for (states) |u| {
        for (states) |d| {
            var c = SessionCache(BuiltInState){};
            const m1 = try c.getOrMerge(u, d);
            const m2 = try c.getOrMerge(u, d);
            const m3 = try c.getOrMerge(u, d);
            try testing.expect(payloadBytesEq(m1.payload, m2.payload));
            try testing.expect(payloadBytesEq(m2.payload, m3.payload));
        }
    }
}

// ===========================================================================
// C2 · same-input hit does NOT recompute
//
// We cannot instrument State.merge directly (it's a comptime-unrolled
// inline for over typed fn-ptrs). Instead we build a private spec with a
// counting-meet for one scalar axis and thread the counter through a
// thread-local global. On a second getOrMerge with identical inputs the
// counter must NOT advance.
// ===========================================================================

threadlocal var meet_counter: u32 = 0;

fn countingMeet(a: u32, b: u32) u32 {
    meet_counter += 1;
    return a + b;
}

fn isZeroU32(v: u32) bool {
    return v == 0;
}

const CountingSpec = .{
    cs.ConstraintInterpreter(u32).init(.{
        .kind_tag = "ctr",
        .identity = 0,
        .meet = countingMeet,
        .isIdentity = isZeroU32,
    }),
};

const CountingState = cs.ConstraintState(CountingSpec);

test "C2 · same-input hit does not recompute (counting-meet invariant)" {
    meet_counter = 0;
    var c = SessionCache(CountingState){};
    const u = CountingState.fromPayload(.{ .ctr = 3 });
    const d = CountingState.fromPayload(.{ .ctr = 5 });

    _ = try c.getOrMerge(u, d);
    try testing.expectEqual(@as(u32, 1), meet_counter);

    _ = try c.getOrMerge(u, d);
    _ = try c.getOrMerge(u, d);
    _ = try c.getOrMerge(u, d);
    // Still 1 — three hits did not advance the counter.
    try testing.expectEqual(@as(u32, 1), meet_counter);
}

test "C2.b · different input DOES recompute (counter advances)" {
    meet_counter = 0;
    var c = SessionCache(CountingState){};
    const a = CountingState.fromPayload(.{ .ctr = 1 });
    const b = CountingState.fromPayload(.{ .ctr = 2 });
    const d = CountingState.fromPayload(.{ .ctr = 10 });

    _ = try c.getOrMerge(a, d);
    _ = try c.getOrMerge(b, d); // miss → recompute
    _ = try c.getOrMerge(a, d); // miss → recompute (slot now held b,d)
    try testing.expectEqual(@as(u32, 3), meet_counter);
}

// ===========================================================================
// C3 · changing any single axis triggers a miss (recomputes)
// ===========================================================================

test "C3 · differing grammar bytes trigger a miss" {
    var c = SessionCache(BuiltInState){};
    const user1 = p(.{ .grammar = "root ::= \"a\"" });
    const user2 = p(.{ .grammar = "root ::= \"b\"" });
    const d = BuiltInState.empty();

    const m1 = try c.getOrMerge(user1, d);
    const m2 = try c.getOrMerge(user2, d);
    try testing.expect(!std.mem.eql(u8, m1.payload.grammar, m2.payload.grammar));
}

test "C3.b · differing preset triggers a miss" {
    var c = SessionCache(BuiltInState){};
    const user1 = p(.{ .preset = cs.PRESET_NONE });
    const user2 = p(.{ .preset = cs.PRESET_JSON });
    const d = BuiltInState.empty();
    const m1 = try c.getOrMerge(user1, d);
    const m2 = try c.getOrMerge(user2, d);
    try testing.expect(m1.payload.preset != m2.payload.preset);
}

test "C3.c · differing response_format triggers a miss" {
    var c = SessionCache(BuiltInState){};
    const user1 = p(.{ .response_format = cs.RESPONSE_FORMAT_TEXT });
    const user2 = p(.{ .response_format = cs.RESPONSE_FORMAT_JSON_OBJECT });
    const d = BuiltInState.empty();
    const m1 = try c.getOrMerge(user1, d);
    const m2 = try c.getOrMerge(user2, d);
    try testing.expect(m1.payload.response_format != m2.payload.response_format);
}

test "C3.d · differing jump_forward triggers a miss (bool axis)" {
    var c = SessionCache(BuiltInState){};
    const user1 = p(.{ .jump_forward = false });
    const user2 = p(.{ .jump_forward = true });
    const d = BuiltInState.empty();
    // jump_forward axis: identity=true, meet=AND; d.jf=true so merge = u.jf
    const m1 = try c.getOrMerge(user1, d);
    const m2 = try c.getOrMerge(user2, d);
    try testing.expect(m1.payload.jump_forward != m2.payload.jump_forward);
}

test "C3.e · differing defaults operand also triggers a miss" {
    var c = SessionCache(BuiltInState){};
    const u = BuiltInState.empty();
    const d1 = p(.{ .grammar = "root ::= \"x\"" });
    const d2 = p(.{ .grammar = "root ::= \"y\"" });
    const m1 = try c.getOrMerge(u, d1);
    const m2 = try c.getOrMerge(u, d2);
    try testing.expect(!std.mem.eql(u8, m1.payload.grammar, m2.payload.grammar));
}

// ===========================================================================
// C4 · invalidate then getOrMerge recomputes
// ===========================================================================

test "C4 · invalidate forces recompute on next call" {
    meet_counter = 0;
    var c = SessionCache(CountingState){};
    const u = CountingState.fromPayload(.{ .ctr = 7 });
    const d = CountingState.fromPayload(.{ .ctr = 11 });

    _ = try c.getOrMerge(u, d);
    try testing.expectEqual(@as(u32, 1), meet_counter);

    _ = try c.getOrMerge(u, d); // hit
    try testing.expectEqual(@as(u32, 1), meet_counter);

    c.invalidate();
    try testing.expect(!c.isWarm());

    _ = try c.getOrMerge(u, d); // miss again
    try testing.expectEqual(@as(u32, 2), meet_counter);
}

// ===========================================================================
// C5 · hash-pair asymmetry (ordered pair distinguishable)
//
// Required because the built-in grammar meet is first-wins, not
// commutative on two distinct non-empty strings. Symmetric hash would
// break the cache on (a, b) followed by (b, a).
// ===========================================================================

test "C5 · hashPair(a,b) != hashPair(b,a) for distinct a,b corpus" {
    const states = corpus();
    var distinct_count: u32 = 0;
    var same_pair_count: u32 = 0;
    for (states, 0..) |a, i| {
        for (states, 0..) |b, j| {
            if (i == j) continue; // a == b: both orderings genuinely hash equal
            const h_ab = hashPair(BuiltInState, a, b);
            const h_ba = hashPair(BuiltInState, b, a);
            if (h_ab != h_ba) {
                distinct_count += 1;
            } else {
                same_pair_count += 1;
            }
        }
    }
    // 10×10 minus 10 diagonal = 90 off-diagonal pairs. All must hash
    // asymmetrically — a bit-for-bit-symmetric result would be a
    // Wyhash anomaly and also a correctness bug for us.
    try testing.expectEqual(@as(u32, 90), distinct_count);
    try testing.expectEqual(@as(u32, 0), same_pair_count);
}

test "C5.b · hashPair(a, a) is deterministic across calls" {
    const a = p(.{ .grammar = "root ::= \"x\"", .preset = cs.PRESET_JSON });
    const h1 = hashPair(BuiltInState, a, a);
    const h2 = hashPair(BuiltInState, a, a);
    try testing.expectEqual(h1, h2);
}

test "C5.c · string-shift pair does not collide" {
    // Separator byte guard: (grammar="xy", pld="") vs (grammar="x", pld="y").
    const a = p(.{ .grammar = "xy", .pld_session = "" });
    const b = p(.{ .grammar = "x", .pld_session = "y" });
    const d = BuiltInState.empty();
    const h_a = hashPair(BuiltInState, a, d);
    const h_b = hashPair(BuiltInState, b, d);
    try testing.expect(h_a != h_b);
}

// ===========================================================================
// C6 · Monoid law preserved — cache does not change merge semantics
// ===========================================================================

test "C6 · getOrMerge agrees with State.merge on 10×10 corpus" {
    const states = corpus();
    for (states) |u| {
        for (states) |d| {
            var c = SessionCache(BuiltInState){};
            const cached = try c.getOrMerge(u, d);
            const direct = try BuiltInState.merge(u, d);
            try testing.expect(payloadBytesEq(cached.payload, direct.payload));
        }
    }
}

test "C6.b · after invalidate + recompute, result still equals State.merge" {
    const states = corpus();
    for (states) |u| {
        for (states) |d| {
            var c = SessionCache(BuiltInState){};
            _ = try c.getOrMerge(u, d);
            c.invalidate();
            const after = try c.getOrMerge(u, d);
            const direct = try BuiltInState.merge(u, d);
            try testing.expect(payloadBytesEq(after.payload, direct.payload));
        }
    }
}

// ===========================================================================
// C7 · hot-path shape — smoke-test that cache is default-initializable
//     with zero allocator, and the returned type matches the underlying
//     State. These are ultimately comptime claims (no alloc in the body,
//     returns `anyerror!State`); the test documents intent.
// ===========================================================================

test "C7 · cache is default-initializable (no allocator needed)" {
    var c = SessionCache(BuiltInState){};
    try testing.expect(!c.isWarm());
    try testing.expectEqual(@as(u64, 0), c.cached_input_hash);
}

test "C7.b · getOrMerge returns the BuiltInState type (no wrapping)" {
    var c = SessionCache(BuiltInState){};
    const u = BuiltInState.empty();
    const d = BuiltInState.empty();
    const m = try c.getOrMerge(u, d);
    try testing.expectEqual(BuiltInState, @TypeOf(m));
}

test "C7.c · SessionCache(S).StateType aliases back to S" {
    try testing.expectEqual(BuiltInState, SessionCache(BuiltInState).StateType);
}
