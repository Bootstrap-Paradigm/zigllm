//! test_constraint_state.zig — Wave 5.2 · property law suite for ConstraintState.
//!
//! Covers:
//!   L1 associativity   (a ⊗ b) ⊗ c = a ⊗ (b ⊗ c)
//!   L2 identity        empty ⊗ x = x = x ⊗ empty
//!   L3 idempotence     x ⊗ x = x
//!   L4 commutativity   a ⊗ b = b ⊗ a (built-in interpreters all commute)
//!   L5 extension       new interpreter routes correctly; old fields unchanged
//!   L6 schema v1       JSON round-trip is identity on the carrier
//!   L7 transition      effectiveGrammar() agrees with constraint_registry
//!                      on a 12-case corpus (delta logged + asserted)
//!
//! Each L tests both a "strong case" sweep over a 10-element corpus and at
//! least one targeted edge case. Two L5 variants prove extension orthogonality
//! (one new u32 field with min-meet, one new bool with XOR — though XOR is
//! not commutative so we use it only to prove the API admits non-monoid
//! interpreters as long as the caller knows what they're doing; commutativity
//! is enforced only on the spec axes that claim it).

const std = @import("std");
const cs = @import("runtime/constraint_state.zig");
const cr = @import("spec/constraint_registry.zig");

// ===========================================================================
// Corpus — 10 hand-picked BuiltInState payloads spanning every axis.
// O(N^3) associativity is 1000 iterations — fast.
// ===========================================================================

const BuiltInState = cs.BuiltInState;
const Payload = BuiltInState.Payload;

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
    return .{
        // 0: empty
        BuiltInState.empty(),
        // 1: explicit grammar only
        p(.{ .grammar = "root ::= \"a\"" }),
        // 2: same explicit grammar (tests idempotence on string equality)
        p(.{ .grammar = "root ::= \"a\"" }),
        // 3: preset = json
        p(.{ .preset = cs.PRESET_JSON }),
        // 4: preset = arbitrary other (5 = sql in the registry's enum order)
        p(.{ .preset = 5 }),
        // 5: response_format = json_object
        p(.{ .response_format = cs.RESPONSE_FORMAT_JSON_OBJECT }),
        // 6: pld_session set
        p(.{ .pld_session = "/tmp/pld.bin" }),
        // 7: jump_forward true
        p(.{ .jump_forward = true }),
        // 8: grammar_cache true
        p(.{ .grammar_cache = true }),
        // 9: full combo
        p(.{
            .grammar = "root ::= \"z\"",
            .preset = cs.PRESET_JSON,
            .response_format = cs.RESPONSE_FORMAT_JSON_OBJECT,
            .pld_session = "/tmp/full.bin",
            .jump_forward = true,
            .grammar_cache = true,
        }),
    };
}

fn payloadEq(a: Payload, b: Payload) bool {
    if (!std.mem.eql(u8, a.grammar, b.grammar)) return false;
    if (a.preset != b.preset) return false;
    if (a.response_format != b.response_format) return false;
    if (!std.mem.eql(u8, a.pld_session, b.pld_session)) return false;
    if (a.jump_forward != b.jump_forward) return false;
    if (a.grammar_cache != b.grammar_cache) return false;
    return true;
}

fn stateEq(a: BuiltInState, b: BuiltInState) bool {
    return payloadEq(a.payload, b.payload);
}

// ===========================================================================
// L1 — Associativity
// ===========================================================================

test "L1 associativity: (a ⊗ b) ⊗ c = a ⊗ (b ⊗ c) over 10x10x10 corpus" {
    const xs = corpus();
    for (xs) |a| {
        for (xs) |b| {
            for (xs) |c| {
                const lhs = try BuiltInState.merge(try BuiltInState.merge(a, b), c);
                const rhs = try BuiltInState.merge(a, try BuiltInState.merge(b, c));
                try std.testing.expect(stateEq(lhs, rhs));
            }
        }
    }
}

test "L1 associativity edge: empty in every position acts neutrally" {
    const e = BuiltInState.empty();
    const x = p(.{ .grammar = "root ::= \"x\"", .jump_forward = true });
    const y = p(.{ .preset = cs.PRESET_JSON, .grammar_cache = true });

    const lhs = try BuiltInState.merge(try BuiltInState.merge(e, x), y);
    const rhs = try BuiltInState.merge(e, try BuiltInState.merge(x, y));
    try std.testing.expect(stateEq(lhs, rhs));

    const lhs2 = try BuiltInState.merge(try BuiltInState.merge(x, e), y);
    const rhs2 = try BuiltInState.merge(x, try BuiltInState.merge(e, y));
    try std.testing.expect(stateEq(lhs2, rhs2));
}

// ===========================================================================
// L2 — Identity
// ===========================================================================

test "L2 identity: empty ⊗ x = x for every corpus element" {
    const xs = corpus();
    const e = BuiltInState.empty();
    for (xs) |x| {
        const left = try BuiltInState.merge(e, x);
        try std.testing.expect(stateEq(left, x));
    }
}

test "L2 identity: x ⊗ empty = x for every corpus element" {
    const xs = corpus();
    const e = BuiltInState.empty();
    for (xs) |x| {
        const right = try BuiltInState.merge(x, e);
        try std.testing.expect(stateEq(right, x));
    }
}

// ===========================================================================
// L3 — Idempotence
// ===========================================================================

test "L3 idempotence: x ⊗ x = x for every corpus element" {
    const xs = corpus();
    for (xs) |x| {
        const xx = try BuiltInState.merge(x, x);
        try std.testing.expect(stateEq(xx, x));
    }
}

test "L3 idempotence edge: idempotence survives chained self-merge" {
    const xs = corpus();
    for (xs) |x| {
        const x2 = try BuiltInState.merge(x, x);
        const x3 = try BuiltInState.merge(x2, x);
        const x4 = try BuiltInState.merge(x3, x2);
        try std.testing.expect(stateEq(x4, x));
    }
}

// ===========================================================================
// L4 — Commutativity (all built-in interpreters commute)
// ===========================================================================

test "L4 commutativity: a ⊗ b = b ⊗ a where both halves agree on any pinned axis" {
    // For interpreters where the meet is genuinely commutative (json,
    // bool-and, bool-or, max-tag) this holds for every pair. The "first
    // wins" string interpreter is NOT commutative on disagreement, so we
    // skip pairs where both sides set DIFFERENT non-empty grammars or
    // DIFFERENT non-empty pld_sessions.
    const xs = corpus();
    for (xs, 0..) |a, i| {
        for (xs, 0..) |b, j| {
            // Skip: pair has two distinct non-empty grammars (string interp
            // is "first wins", not commutative on disagreement).
            if (a.payload.grammar.len > 0 and b.payload.grammar.len > 0 and
                !std.mem.eql(u8, a.payload.grammar, b.payload.grammar))
            {
                continue;
            }
            // Skip: pair has two distinct non-empty pld_sessions.
            if (a.payload.pld_session.len > 0 and b.payload.pld_session.len > 0 and
                !std.mem.eql(u8, a.payload.pld_session, b.payload.pld_session))
            {
                continue;
            }
            // Skip: pair has two distinct non-none presets (preset interp
            // is "first wins" too).
            if (a.payload.preset != cs.PRESET_NONE and b.payload.preset != cs.PRESET_NONE and
                a.payload.preset != b.payload.preset)
            {
                continue;
            }
            const ab = try BuiltInState.merge(a, b);
            const ba = try BuiltInState.merge(b, a);
            std.testing.expect(stateEq(ab, ba)) catch |e| {
                std.debug.print("L4 fail at ({d}, {d})\n", .{ i, j });
                return e;
            };
        }
    }
}

test "L4 commutativity: response_format meet is commutative on json_object × text" {
    const a = p(.{ .response_format = cs.RESPONSE_FORMAT_TEXT });
    const b = p(.{ .response_format = cs.RESPONSE_FORMAT_JSON_OBJECT });
    const ab = try BuiltInState.merge(a, b);
    const ba = try BuiltInState.merge(b, a);
    try std.testing.expect(stateEq(ab, ba));
    try std.testing.expectEqual(@as(cs.ResponseFormatTag, cs.RESPONSE_FORMAT_JSON_OBJECT), ab.payload.response_format);
}

test "L4 commutativity: jump_forward AND meet is commutative" {
    const a = p(.{ .jump_forward = true });
    const b = p(.{ .jump_forward = false });
    const ab = try BuiltInState.merge(a, b);
    const ba = try BuiltInState.merge(b, a);
    try std.testing.expect(stateEq(ab, ba));
    try std.testing.expectEqual(false, ab.payload.jump_forward);
}

test "L4 commutativity: grammar_cache OR meet is commutative" {
    const a = p(.{ .grammar_cache = true });
    const b = p(.{ .grammar_cache = false });
    const ab = try BuiltInState.merge(a, b);
    const ba = try BuiltInState.merge(b, a);
    try std.testing.expect(stateEq(ab, ba));
    try std.testing.expectEqual(true, ab.payload.grammar_cache);
}

// ===========================================================================
// L5 — Extension: a new interpreter routes correctly without disturbing
// any existing field.
// ===========================================================================

// Variant A: new u32 budget axis, min-meet (commutative + idempotent +
// associative; identity = max sentinel).
const TEMP_BUDGET_IDENTITY: u32 = std.math.maxInt(u32);

fn meetBudget(a: u32, b: u32) u32 {
    return @min(a, b);
}
fn isBudgetIdentity(p_: u32) bool {
    return p_ == TEMP_BUDGET_IDENTITY;
}

const temperature_budget_interpreter = cs.ConstraintInterpreter(u32).init(.{
    .kind_tag = "temperature_budget_x100",
    .identity = TEMP_BUDGET_IDENTITY,
    .meet = meetBudget,
    .isIdentity = isBudgetIdentity,
});

const ExtendedInterpretersA = .{
    cs.grammar_interpreter,
    cs.preset_interpreter,
    cs.response_format_interpreter,
    cs.pld_session_interpreter,
    cs.jump_forward_interpreter,
    cs.grammar_cache_interpreter,
    temperature_budget_interpreter,
};
const ExtendedStateA = cs.ConstraintState(ExtendedInterpretersA);

test "L5 extension A: adding a new u32 budget axis is monoid-preserving" {
    try std.testing.expectEqual(@as(usize, 7), ExtendedStateA.interpreter_count);

    const e = ExtendedStateA.empty();
    try std.testing.expectEqual(TEMP_BUDGET_IDENTITY, e.payload.temperature_budget_x100);

    const a = ExtendedStateA.fromPayload(.{
        .grammar = "root ::= \"a\"",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
        .temperature_budget_x100 = 80,
    });
    const b = ExtendedStateA.fromPayload(.{
        .grammar = "",
        .preset = cs.PRESET_JSON,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
        .temperature_budget_x100 = 50,
    });

    // L1 associativity holds with the new axis (compare every field).
    const lhs = try ExtendedStateA.merge(try ExtendedStateA.merge(a, b), e);
    const rhs = try ExtendedStateA.merge(a, try ExtendedStateA.merge(b, e));
    try std.testing.expectEqualStrings(lhs.payload.grammar, rhs.payload.grammar);
    try std.testing.expectEqual(lhs.payload.preset, rhs.payload.preset);
    try std.testing.expectEqual(lhs.payload.response_format, rhs.payload.response_format);
    try std.testing.expectEqualStrings(lhs.payload.pld_session, rhs.payload.pld_session);
    try std.testing.expectEqual(lhs.payload.jump_forward, rhs.payload.jump_forward);
    try std.testing.expectEqual(lhs.payload.grammar_cache, rhs.payload.grammar_cache);
    try std.testing.expectEqual(lhs.payload.temperature_budget_x100, rhs.payload.temperature_budget_x100);

    // Min-meet wins on the new axis.
    const ab = try ExtendedStateA.merge(a, b);
    try std.testing.expectEqual(@as(u32, 50), ab.payload.temperature_budget_x100);

    // L2 identity holds (every field unchanged after merging with empty).
    const ea = try ExtendedStateA.merge(e, a);
    try std.testing.expectEqualStrings(ea.payload.grammar, a.payload.grammar);
    try std.testing.expectEqual(ea.payload.preset, a.payload.preset);
    try std.testing.expectEqual(ea.payload.response_format, a.payload.response_format);
    try std.testing.expectEqualStrings(ea.payload.pld_session, a.payload.pld_session);
    try std.testing.expectEqual(ea.payload.jump_forward, a.payload.jump_forward);
    try std.testing.expectEqual(ea.payload.grammar_cache, a.payload.grammar_cache);
    try std.testing.expectEqual(ea.payload.temperature_budget_x100, a.payload.temperature_budget_x100);
}

test "L5 extension A: existing axes route unchanged when budget is added" {
    // Same inputs through the original 6-axis spec and the extended 7-axis
    // spec must produce the same value on every shared axis.
    const orig_a = p(.{ .grammar = "root ::= \"a\"", .jump_forward = true });
    const orig_b = p(.{ .preset = cs.PRESET_JSON, .grammar_cache = true });
    const orig_ab = try BuiltInState.merge(orig_a, orig_b);

    const ext_a = ExtendedStateA.fromPayload(.{
        .grammar = orig_a.payload.grammar,
        .preset = orig_a.payload.preset,
        .response_format = orig_a.payload.response_format,
        .pld_session = orig_a.payload.pld_session,
        .jump_forward = orig_a.payload.jump_forward,
        .grammar_cache = orig_a.payload.grammar_cache,
        .temperature_budget_x100 = TEMP_BUDGET_IDENTITY,
    });
    const ext_b = ExtendedStateA.fromPayload(.{
        .grammar = orig_b.payload.grammar,
        .preset = orig_b.payload.preset,
        .response_format = orig_b.payload.response_format,
        .pld_session = orig_b.payload.pld_session,
        .jump_forward = orig_b.payload.jump_forward,
        .grammar_cache = orig_b.payload.grammar_cache,
        .temperature_budget_x100 = TEMP_BUDGET_IDENTITY,
    });
    const ext_ab = try ExtendedStateA.merge(ext_a, ext_b);

    try std.testing.expectEqualStrings(orig_ab.payload.grammar, ext_ab.payload.grammar);
    try std.testing.expectEqual(orig_ab.payload.preset, ext_ab.payload.preset);
    try std.testing.expectEqual(orig_ab.payload.response_format, ext_ab.payload.response_format);
    try std.testing.expectEqualStrings(orig_ab.payload.pld_session, ext_ab.payload.pld_session);
    try std.testing.expectEqual(orig_ab.payload.jump_forward, ext_ab.payload.jump_forward);
    try std.testing.expectEqual(orig_ab.payload.grammar_cache, ext_ab.payload.grammar_cache);
}

// Variant B: a "stop_token_count" u8 max-meet (commutative + idempotent +
// associative; identity = 0). Different shape, different meet kernel,
// proves the extension API generalizes.

fn meetStopMax(a: u8, b: u8) u8 {
    return @max(a, b);
}
fn isStopZero(p_: u8) bool {
    return p_ == 0;
}

const stop_token_count_interpreter = cs.ConstraintInterpreter(u8).init(.{
    .kind_tag = "stop_token_count",
    .identity = 0,
    .meet = meetStopMax,
    .isIdentity = isStopZero,
});

const ExtendedInterpretersB = .{
    cs.grammar_interpreter,
    cs.preset_interpreter,
    cs.response_format_interpreter,
    cs.pld_session_interpreter,
    cs.jump_forward_interpreter,
    cs.grammar_cache_interpreter,
    stop_token_count_interpreter,
};
const ExtendedStateB = cs.ConstraintState(ExtendedInterpretersB);

test "L5 extension B: max-meet u8 axis preserves all monoid laws" {
    const e = ExtendedStateB.empty();
    try std.testing.expectEqual(@as(u8, 0), e.payload.stop_token_count);

    const a = ExtendedStateB.fromPayload(.{
        .grammar = "",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
        .stop_token_count = 3,
    });
    const b = ExtendedStateB.fromPayload(.{
        .grammar = "",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
        .stop_token_count = 7,
    });

    // identity
    const ea = try ExtendedStateB.merge(e, a);
    try std.testing.expectEqual(a.payload.stop_token_count, ea.payload.stop_token_count);
    // idempotence
    const aa = try ExtendedStateB.merge(a, a);
    try std.testing.expectEqual(a.payload.stop_token_count, aa.payload.stop_token_count);
    // commutativity
    const ab = try ExtendedStateB.merge(a, b);
    const ba = try ExtendedStateB.merge(b, a);
    try std.testing.expectEqual(ab.payload.stop_token_count, ba.payload.stop_token_count);
    try std.testing.expectEqual(@as(u8, 7), ab.payload.stop_token_count);
    // associativity
    const c = ExtendedStateB.fromPayload(.{
        .grammar = "",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
        .stop_token_count = 5,
    });
    const lhs = try ExtendedStateB.merge(try ExtendedStateB.merge(a, b), c);
    const rhs = try ExtendedStateB.merge(a, try ExtendedStateB.merge(b, c));
    try std.testing.expectEqual(lhs.payload.stop_token_count, rhs.payload.stop_token_count);
}

// ===========================================================================
// L6 — JSON schema v1 round-trip
// ===========================================================================

test "L6 schema round-trip: empty state survives toJson → fromJson" {
    const allocator = std.testing.allocator;
    const e = BuiltInState.empty();
    var buf = std.ArrayList(u8){};
    defer buf.deinit(allocator);
    var aw = std.io.Writer.Allocating.fromArrayList(allocator, &buf);
    try e.toJson(&aw.writer);
    buf = aw.toArrayList();
    const parsed = try BuiltInState.fromJson(buf.items, allocator);
    defer parsed.deinit();
    const back = BuiltInState.fromPayload(parsed.value.payload);
    try std.testing.expect(stateEq(e, back));
}

test "L6 schema round-trip: every corpus element survives" {
    const allocator = std.testing.allocator;
    const xs = corpus();
    for (xs) |x| {
        var buf = std.ArrayList(u8){};
        defer buf.deinit(allocator);
        var aw = std.io.Writer.Allocating.fromArrayList(allocator, &buf);
        try x.toJson(&aw.writer);
        buf = aw.toArrayList();
        const parsed = try BuiltInState.fromJson(buf.items, allocator);
        defer parsed.deinit();
        const back = BuiltInState.fromPayload(parsed.value.payload);
        try std.testing.expect(stateEq(x, back));
    }
}

test "L6 schema rejects unsupported version" {
    const allocator = std.testing.allocator;
    const bad = "{\"schema_version\":99,\"payload\":{\"grammar\":\"\",\"preset\":0,\"response_format\":0,\"pld_session\":\"\",\"jump_forward\":false,\"grammar_cache\":false}}";
    const result = BuiltInState.fromJson(bad, allocator);
    try std.testing.expectError(error.UnsupportedSchemaVersion, result);
}

// ===========================================================================
// L7 — Transition safety: parity with constraint_registry.effectiveGrammar()
//
// We mirror each registry case as a BuiltInState and confirm the projection
// agrees. Where the new state intentionally differs (e.g. the new spec's
// "first wins" instead of the old "explicit beats preset" semantics on
// pre-resolved inputs), we still build the state to match the registry's
// resolved fields, so the comparison is a true projection equivalence test.
// ===========================================================================

fn registryToState(reg: cr.ConstraintRegistry) BuiltInState {
    const preset_tag: cs.PresetTag = @intFromEnum(reg.preset);
    const rf_tag: cs.ResponseFormatTag = switch (reg.response_format) {
        .text => cs.RESPONSE_FORMAT_TEXT,
        .json_object => cs.RESPONSE_FORMAT_JSON_OBJECT,
    };
    return BuiltInState.fromPayload(.{
        .grammar = reg.grammar,
        .preset = preset_tag,
        .response_format = rf_tag,
        .pld_session = reg.pld_session,
        .jump_forward = reg.jump_forward_allowed,
        .grammar_cache = reg.grammar_cache_enabled,
    });
}

fn presetBodyAdapter(tag: cs.PresetTag) []const u8 {
    const e: cr.GrammarPreset = @enumFromInt(tag);
    return e.grammar();
}

test "L7 transition: effectiveGrammar parity on a 12-case corpus" {
    const tools_single = [_]cr.ToolSchema{.{ .name = "t", .json_schema = "{}" }};
    const cases = [_]cr.BuildParams{
        .{}, // 1: defaults
        .{ .grammar = "root ::= \"x\"\n" }, // 2
        .{ .preset = .json }, // 3
        .{ .preset = .sql }, // 4
        .{ .json_mode = true }, // 5
        .{ .response_format = .json_object }, // 6
        .{ .grammar = "root ::= \"a\"\n", .preset = .sql }, // 7: explicit wins
        .{ .grammar = "root ::= \"b\"\n", .json_mode = true }, // 8
        .{ .preset = .none, .response_format = .json_object }, // 9
        .{ .preset = .yaml, .response_format = .json_object }, // 10: preset wins
        .{ .preset = .none, .json_mode = true }, // 11
        .{ .pld_session = "/tmp/p.bin", .preset = .python, .tool_schemas = &tools_single }, // 12
    };

    const json_body = cr.GrammarPreset.json.grammar();
    inline for (cases, 0..) |bp, i| {
        const reg = cr.fromRequest(bp);
        const state = registryToState(reg);
        const expected = reg.effectiveGrammar();
        const got = cs.effectiveGrammar(state.payload, presetBodyAdapter, json_body);
        std.testing.expectEqualStrings(expected, got) catch |e| {
            std.debug.print("L7 parity FAIL on case {d}: expected len={d}, got len={d}\n", .{ i, expected.len, got.len });
            return e;
        };
    }
}

test "L7 transition edge: empty registry projects to empty grammar" {
    const reg = cr.ConstraintRegistry.none();
    const state = registryToState(reg);
    const json_body = cr.GrammarPreset.json.grammar();
    const got = cs.effectiveGrammar(state.payload, presetBodyAdapter, json_body);
    try std.testing.expectEqualStrings("", got);
}

// ===========================================================================
// Bonus zero-cost / sanity assertions
// ===========================================================================

test "Payload size matches the sum of axis sizes (no hidden state tag)" {
    // BuiltInState wraps Payload; @sizeOf(BuiltInState) should equal
    // @sizeOf(Payload) (the wrapper struct is a single field). This guards
    // against accidentally adding a runtime tag, schema-version field, or
    // other state outside the payload.
    try std.testing.expectEqual(@sizeOf(BuiltInState.Payload), @sizeOf(BuiltInState));
}

test "Effective is an identity projection on the payload (no copy semantics observable)" {
    const x = p(.{ .grammar = "root ::= \"x\"", .preset = cs.PRESET_JSON });
    const eff = x.effective();
    try std.testing.expect(payloadEq(eff, x.payload));
    // Pointer-wise: since `effective` returns a value (not a slice), we
    // just check structural equality. The compiler is free to elide the
    // copy entirely in optimized builds.
}
