// constraint_lattice.zig — Per-axis lattices for ConstraintRegistry.
//
// Contract (abstraction discipline, 2026-04-18 · A2 of BACKLOG):
//   Each field on a ConstraintRegistry is itself a bounded lattice. The
//   overall ConstraintRegistry is the **product** lattice — pointwise
//   meet. Composing two registries becomes `a ⊗ b = stricter(a, b)`
//   field-by-field, with laws verified by property tests:
//
//     idempotent:     a ⊗ a = a
//     commutative:    a ⊗ b = b ⊗ a
//     associative:    (a ⊗ b) ⊗ c = a ⊗ (b ⊗ c)
//     top identity:   a ⊗ ⊤ = a   (⊤ = "no constraint at all")
//     bot absorbing:  a ⊗ ⊥ = ⊥   (⊥ = "impossible constraint")
//
// Axis catalogue (see constraint_registry.zig for the struct):
//
//   grammar (explicit string)   → StringField (flat lattice)
//   preset  (GrammarPreset)     → PresetField (flat lattice over presets)
//   response_format             → ResponseFmtField (two-valued chain)
//   tool_schemas                → ToolSchemaSet (union monoid, alloc opt.)
//   pld_session (string)        → StringField (flat lattice)
//   jump_forward_allowed        → BoolAnd  (meet = AND)
//   grammar_cache_enabled       → BoolOr   (meet = OR; hint axis)
//
// Honesty note — not every axis is a "stricter wins" lattice in the
// ordinary constraint sense:
//
//   • jump_forward_allowed: AND is a classical meet — `false ⊑ true`
//     with top = true (permissive). "Don't allow" is strictly more
//     constrained.
//
//   • grammar_cache_enabled is a performance hint, not a generation
//     constraint. The spec says `OR (either enables cache)`. That's
//     still a valid bounded lattice — `(Bool, OR)` with top = false,
//     bot = true. "Stricter" doesn't fit; the axis composes under
//     "union of caching intent" which is what callers expect. Flagged
//     explicitly so nobody is surprised the two bool axes use opposite
//     meets.
//
//   • grammar + preset + response_format are three REDUNDANT encodings
//     of "which GBNF body". The product lattice keeps them orthogonal
//     on each axis, then `effectiveGrammarFromProduct` is a projection
//     functor picking the most-refined non-identity axis (explicit >
//     preset > response_format). The priority is the **language
//     functor** from (grammar × preset × response_format) → grammar
//     body, NOT ad-hoc if/else — identical rule verified by the 20+
//     corpus cases in the registry test file.
//
// Conflict handling — when two non-identity values collide on an axis
// (e.g. two different explicit grammars, or .sql vs .yaml presets),
// the meet lands on `.conflict` = the axis-level ⊥. A registry whose
// ANY axis is ⊥ is the registry-level ⊥ (`ConstraintRegistry.isBot`).
//
// Plane: Boundary (spec). Pure — no side effects, no allocation on
// the fast path.

const std = @import("std");
const cr = @import("constraint_registry.zig");

// ============================================================================
// Axis 1 · StringField — flat lattice on optional strings.
//
//     ⊤ (absent)
//       |
//     present(x)   present(y)   ...   (pairwise incomparable atoms)
//       \            /
//        \_________/
//           ⊥ (conflict)
//
// Semantics: absent = "no assertion on this axis" (identity). Two
// different present values have no common refinement — that's ⊥.
// ============================================================================

pub const StringField = union(enum) {
    /// Identity — the axis is unconstrained.
    absent,
    /// Axis pinned to a specific value. Non-owning slice; caller keeps the
    /// storage alive (this module matches the registry's value-semantics
    /// discipline).
    present: []const u8,
    /// Two incompatible values were combined — the product is unsatisfiable
    /// on this axis.
    conflict,

    pub fn top() StringField {
        return .absent;
    }

    pub fn bot() StringField {
        return .conflict;
    }

    /// Promote a raw string into a StringField — empty string = absent.
    pub fn of(s: []const u8) StringField {
        if (s.len == 0) return .absent;
        return .{ .present = s };
    }

    /// Collapse a StringField back to a raw slice — conflict reported as
    /// empty too; callers that care must check `isBot()` first.
    pub fn toSlice(self: StringField) []const u8 {
        return switch (self) {
            .absent, .conflict => "",
            .present => |s| s,
        };
    }

    pub fn isBot(self: StringField) bool {
        return self == .conflict;
    }

    pub fn eql(a: StringField, b: StringField) bool {
        if (@as(std.meta.Tag(StringField), a) != @as(std.meta.Tag(StringField), b)) return false;
        return switch (a) {
            .absent, .conflict => true,
            .present => |sa| std.mem.eql(u8, sa, b.present),
        };
    }

    pub fn meet(a: StringField, b: StringField) StringField {
        if (a == .conflict or b == .conflict) return .conflict;
        if (a == .absent) return b;
        if (b == .absent) return a;
        // Both present.
        if (std.mem.eql(u8, a.present, b.present)) return a;
        return .conflict;
    }
};

// ============================================================================
// Axis 2 · PresetField — flat lattice over GrammarPreset.
//
//     ⊤ (.none — identity)
//       |
//     .json  .sql  .yaml  ...  (pairwise incomparable atoms)
//       \_________________/
//               ⊥ (conflict)
//
// `.none` is the identity because "no preset" never refines anything.
// Any two distinct non-none presets have no common refinement.
// ============================================================================

pub const PresetField = union(enum) {
    /// .none → identity; any specific preset → present(p); incompatible
    /// combination → conflict.
    present: cr.GrammarPreset,
    conflict,

    pub fn top() PresetField {
        return .{ .present = .none };
    }

    pub fn bot() PresetField {
        return .conflict;
    }

    pub fn of(p: cr.GrammarPreset) PresetField {
        return .{ .present = p };
    }

    pub fn toPreset(self: PresetField) cr.GrammarPreset {
        return switch (self) {
            .present => |p| p,
            .conflict => .none, // caller must check isBot() first if it matters
        };
    }

    pub fn isBot(self: PresetField) bool {
        return self == .conflict;
    }

    pub fn eql(a: PresetField, b: PresetField) bool {
        return switch (a) {
            .conflict => b == .conflict,
            .present => |pa| switch (b) {
                .conflict => false,
                .present => |pb| pa == pb,
            },
        };
    }

    pub fn meet(a: PresetField, b: PresetField) PresetField {
        if (a == .conflict or b == .conflict) return .conflict;
        const pa = a.present;
        const pb = b.present;
        if (pa == .none) return b;
        if (pb == .none) return a;
        if (pa == pb) return a;
        return .conflict;
    }
};

// ============================================================================
// Axis 3 · ResponseFmtField — two-valued chain (.text ⊑ .json_object is
// REVERSED here — "stricter" means more refined, so .json_object is below
// .text). Equivalently: top = .text (no format assertion); bot-for-this-
// axis = .json_object (constrained to JSON).
//
// Note: this axis never produces `conflict`; it's a total order with 2
// elements.
// ============================================================================

pub const ResponseFmtField = enum {
    /// Identity — no assertion on response format.
    text,
    /// Constrained: response must be JSON.
    json_object,

    pub fn top() ResponseFmtField {
        return .text;
    }

    /// No absorbing ⊥ — this axis is a 2-chain, meet is just min-ish.
    /// For symmetry with the other axes, `bot()` returns the more-
    /// constrained element.
    pub fn bot() ResponseFmtField {
        return .json_object;
    }

    pub fn of(rf: cr.ResponseFormat) ResponseFmtField {
        return switch (rf) {
            .text => .text,
            .json_object => .json_object,
        };
    }

    pub fn toResponseFormat(self: ResponseFmtField) cr.ResponseFormat {
        return switch (self) {
            .text => .text,
            .json_object => .json_object,
        };
    }

    pub fn isBot(_: ResponseFmtField) bool {
        return false; // no unsatisfiable element on this axis
    }

    pub fn eql(a: ResponseFmtField, b: ResponseFmtField) bool {
        return a == b;
    }

    /// Meet: stricter wins. json_object is stricter than text.
    pub fn meet(a: ResponseFmtField, b: ResponseFmtField) ResponseFmtField {
        if (a == .json_object or b == .json_object) return .json_object;
        return .text;
    }
};

// ============================================================================
// Axis 4 · ToolSchemaSet — union monoid.
//
// Stricter = larger set of tools available. Identity (top) = empty set
// (no tools asserted). Two sets combine by union; entries deduped by
// `.name` (first occurrence wins for the schema body).
//
// Two modes:
//   • `meetConcatPtrEq(a, b)` — non-allocating fast path. Returns one
//     side when one is empty or both share pointer identity; otherwise
//     returns `.conflict` forcing the caller to either provide an
//     allocator or accept the failure.
//   • `meetAlloc(allocator, a, b)` — proper union-with-dedup. Allocates
//     a fresh slice owned by the caller.
//
// The non-alloc path is enough to verify the lattice laws over pointer-
// equal corpora; the alloc path is tested separately.
// ============================================================================

pub const ToolSchemaMeetResult = union(enum) {
    /// Resulting set (may alias one of the inputs for zero-alloc cases).
    set: []const cr.ToolSchema,
    /// Non-alloc fast path encountered distinct non-empty sets — caller
    /// must retry with an allocator.
    needs_alloc,
};

pub fn toolSchemasTop() []const cr.ToolSchema {
    return &.{};
}

/// Non-allocating meet: union when one side is empty or both share
/// ptr+len. Otherwise signals `needs_alloc`. Commutative in both
/// branches — the empty-side branch uses length comparison (not pointer
/// identity) so `meet(empty, x) = meet(x, empty)` regardless of which
/// empty slice literal was used on either side.
pub fn meetToolSchemasPtrEq(a: []const cr.ToolSchema, b: []const cr.ToolSchema) ToolSchemaMeetResult {
    if (a.len == 0 and b.len == 0) return .{ .set = a }; // both empty → empty (ptr-stable aliasing irrelevant)
    if (a.len == 0) return .{ .set = b };
    if (b.len == 0) return .{ .set = a };
    if (a.ptr == b.ptr and a.len == b.len) return .{ .set = a };
    return .needs_alloc;
}

/// Allocating meet: full union by `.name` dedup. Caller owns the
/// returned slice (free with the same allocator).
pub fn meetToolSchemasAlloc(
    allocator: std.mem.Allocator,
    a: []const cr.ToolSchema,
    b: []const cr.ToolSchema,
) ![]cr.ToolSchema {
    var out = try std.ArrayList(cr.ToolSchema).initCapacity(allocator, a.len + b.len);
    errdefer out.deinit(allocator);
    for (a) |s| try out.append(allocator, s);
    outer: for (b) |s| {
        for (a) |existing| {
            if (std.mem.eql(u8, existing.name, s.name)) continue :outer;
        }
        try out.append(allocator, s);
    }
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Axis 5 · BoolAnd — meet = AND.  (used for jump_forward_allowed)
//
//   top = true   (permissive, identity under AND)
//   bot = false  (restrictive)
//
// Idempotent / commutative / associative — standard Boolean algebra.
// ============================================================================

pub const BoolAnd = struct {
    pub fn top() bool {
        return true;
    }
    pub fn bot() bool {
        return false;
    }
    pub fn meet(a: bool, b: bool) bool {
        return a and b;
    }
};

// ============================================================================
// Axis 6 · BoolOr — meet = OR.  (used for grammar_cache_enabled)
//
//   top = false  (identity under OR — "no cache opinion")
//   bot = true   (most caching) ... note this axis is a hint, not a
//                constraint; "stricter" doesn't apply but lattice laws
//                still hold.
// ============================================================================

pub const BoolOr = struct {
    pub fn top() bool {
        return false;
    }
    pub fn bot() bool {
        return true;
    }
    pub fn meet(a: bool, b: bool) bool {
        return a or b;
    }
};

// ---------------------------------------------------------------------------
// Per-axis lattice-law property tests. Exhaustive over the finite axes;
// corpus-based over strings.
// ---------------------------------------------------------------------------

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

// ------- StringField -------

fn allStringFieldSamples() [6]StringField {
    return .{
        .absent,
        .{ .present = "" }, // note: `of("")` normalizes away; direct construction used to stress the eql branch
        .{ .present = "alpha" },
        .{ .present = "beta" },
        .{ .present = "gamma" },
        .conflict,
    };
}

test "StringField: meet idempotent" {
    const xs = allStringFieldSamples();
    for (xs) |a| {
        try expect(StringField.eql(a, StringField.meet(a, a)));
    }
}

test "StringField: meet commutative" {
    const xs = allStringFieldSamples();
    for (xs) |a| {
        for (xs) |b| {
            try expect(StringField.eql(StringField.meet(a, b), StringField.meet(b, a)));
        }
    }
}

test "StringField: meet associative" {
    const xs = allStringFieldSamples();
    for (xs) |a| {
        for (xs) |b| {
            for (xs) |c| {
                const lhs = StringField.meet(StringField.meet(a, b), c);
                const rhs = StringField.meet(a, StringField.meet(b, c));
                try expect(StringField.eql(lhs, rhs));
            }
        }
    }
}

test "StringField: top is identity, bot absorbs" {
    const xs = allStringFieldSamples();
    for (xs) |a| {
        try expect(StringField.eql(a, StringField.meet(a, StringField.top())));
        try expect(StringField.eql(a, StringField.meet(StringField.top(), a)));
        try expect(StringField.eql(StringField.bot(), StringField.meet(a, StringField.bot())));
        try expect(StringField.eql(StringField.bot(), StringField.meet(StringField.bot(), a)));
    }
}

test "StringField: two distinct present values meet to conflict" {
    const a = StringField{ .present = "foo" };
    const b = StringField{ .present = "bar" };
    try expect(StringField.meet(a, b) == .conflict);
}

test "StringField: equal present values meet to themselves" {
    const a = StringField{ .present = "foo" };
    const b = StringField{ .present = "foo" };
    try expect(StringField.eql(a, StringField.meet(a, b)));
}

// ------- PresetField -------

fn allPresetFieldSamples() [13]PresetField {
    return .{
        PresetField.of(.none),
        PresetField.of(.json),
        PresetField.of(.sql),
        PresetField.of(.yaml),
        PresetField.of(.regex),
        PresetField.of(.markdown_table),
        PresetField.of(.python),
        PresetField.of(.bash),
        PresetField.of(.html),
        PresetField.of(.toml),
        PresetField.of(.ini),
        PresetField.of(.csv),
        .conflict,
    };
}

test "PresetField: meet idempotent / commutative / associative / bounds" {
    const xs = allPresetFieldSamples();
    for (xs) |a| {
        try expect(PresetField.eql(a, PresetField.meet(a, a)));
        try expect(PresetField.eql(a, PresetField.meet(a, PresetField.top())));
        try expect(PresetField.eql(PresetField.bot(), PresetField.meet(a, PresetField.bot())));
        for (xs) |b| {
            try expect(PresetField.eql(PresetField.meet(a, b), PresetField.meet(b, a)));
            for (xs) |c| {
                const lhs = PresetField.meet(PresetField.meet(a, b), c);
                const rhs = PresetField.meet(a, PresetField.meet(b, c));
                try expect(PresetField.eql(lhs, rhs));
            }
        }
    }
}

test "PresetField: two distinct non-none presets meet to conflict" {
    const a = PresetField.of(.json);
    const b = PresetField.of(.sql);
    try expect(PresetField.meet(a, b) == .conflict);
}

test "PresetField: .none is top (identity)" {
    const n = PresetField.of(.none);
    const j = PresetField.of(.json);
    try expect(PresetField.eql(j, PresetField.meet(n, j)));
    try expect(PresetField.eql(j, PresetField.meet(j, n)));
}

// ------- ResponseFmtField -------

test "ResponseFmtField: lattice laws (exhaustive 2-chain)" {
    const xs = [_]ResponseFmtField{ .text, .json_object };
    for (xs) |a| {
        try expectEqual(a, ResponseFmtField.meet(a, a));
        try expectEqual(a, ResponseFmtField.meet(a, ResponseFmtField.top()));
        try expectEqual(ResponseFmtField.bot(), ResponseFmtField.meet(a, ResponseFmtField.bot()));
        for (xs) |b| {
            try expectEqual(ResponseFmtField.meet(a, b), ResponseFmtField.meet(b, a));
            for (xs) |c| {
                try expectEqual(
                    ResponseFmtField.meet(ResponseFmtField.meet(a, b), c),
                    ResponseFmtField.meet(a, ResponseFmtField.meet(b, c)),
                );
            }
        }
    }
    // Concrete: json_object is stricter than text.
    try expectEqual(ResponseFmtField.json_object, ResponseFmtField.meet(.text, .json_object));
}

// ------- BoolAnd / BoolOr -------

test "BoolAnd: lattice laws" {
    const xs = [_]bool{ false, true };
    for (xs) |a| {
        try expectEqual(a, BoolAnd.meet(a, a));
        try expectEqual(a, BoolAnd.meet(a, BoolAnd.top()));
        try expectEqual(BoolAnd.bot(), BoolAnd.meet(a, BoolAnd.bot()));
        for (xs) |b| {
            try expectEqual(BoolAnd.meet(a, b), BoolAnd.meet(b, a));
            for (xs) |c| {
                try expectEqual(
                    BoolAnd.meet(BoolAnd.meet(a, b), c),
                    BoolAnd.meet(a, BoolAnd.meet(b, c)),
                );
            }
        }
    }
}

test "BoolOr: lattice laws" {
    const xs = [_]bool{ false, true };
    for (xs) |a| {
        try expectEqual(a, BoolOr.meet(a, a));
        try expectEqual(a, BoolOr.meet(a, BoolOr.top()));
        try expectEqual(BoolOr.bot(), BoolOr.meet(a, BoolOr.bot()));
        for (xs) |b| {
            try expectEqual(BoolOr.meet(a, b), BoolOr.meet(b, a));
            for (xs) |c| {
                try expectEqual(
                    BoolOr.meet(BoolOr.meet(a, b), c),
                    BoolOr.meet(a, BoolOr.meet(b, c)),
                );
            }
        }
    }
}

// ------- ToolSchemaSet -------

test "ToolSchemaSet: empty is top identity, pointer equality short-circuits" {
    const schemas = [_]cr.ToolSchema{
        .{ .name = "get_weather", .json_schema = "{\"type\":\"object\"}" },
        .{ .name = "send_email", .json_schema = "{\"type\":\"object\"}" },
    };
    const top: []const cr.ToolSchema = &.{};
    const s: []const cr.ToolSchema = &schemas;

    // top ⊗ s = s
    switch (meetToolSchemasPtrEq(top, s)) {
        .set => |out| try expectEqual(@as(usize, 2), out.len),
        .needs_alloc => try expect(false),
    }
    // s ⊗ top = s
    switch (meetToolSchemasPtrEq(s, top)) {
        .set => |out| try expectEqual(@as(usize, 2), out.len),
        .needs_alloc => try expect(false),
    }
    // s ⊗ s (same ptr+len) = s
    switch (meetToolSchemasPtrEq(s, s)) {
        .set => |out| try expectEqual(@as(usize, 2), out.len),
        .needs_alloc => try expect(false),
    }
}

test "ToolSchemaSet: meetAlloc unions and dedups by name" {
    const allocator = std.testing.allocator;
    const left = [_]cr.ToolSchema{
        .{ .name = "a", .json_schema = "{}" },
        .{ .name = "b", .json_schema = "{}" },
    };
    const right = [_]cr.ToolSchema{
        .{ .name = "b", .json_schema = "{\"ver\":2}" }, // dedup: name collides
        .{ .name = "c", .json_schema = "{}" },
    };
    const merged = try meetToolSchemasAlloc(allocator, &left, &right);
    defer allocator.free(merged);
    try expectEqual(@as(usize, 3), merged.len);
    try expect(std.mem.eql(u8, merged[0].name, "a"));
    try expect(std.mem.eql(u8, merged[1].name, "b"));
    try expect(std.mem.eql(u8, merged[2].name, "c"));
    // First-occurrence wins for schema body: b keeps the left definition.
    try expect(std.mem.eql(u8, merged[1].json_schema, "{}"));
}

test "ToolSchemaSet: meetAlloc idempotent (a ⊗ a = a up to set equality)" {
    const allocator = std.testing.allocator;
    const left = [_]cr.ToolSchema{
        .{ .name = "a", .json_schema = "{}" },
        .{ .name = "b", .json_schema = "{}" },
    };
    const merged = try meetToolSchemasAlloc(allocator, &left, &left);
    defer allocator.free(merged);
    try expectEqual(@as(usize, 2), merged.len);
}

test "ToolSchemaSet: meetAlloc commutative up to set equality" {
    const allocator = std.testing.allocator;
    const left = [_]cr.ToolSchema{ .{ .name = "a", .json_schema = "{}" } };
    const right = [_]cr.ToolSchema{ .{ .name = "b", .json_schema = "{}" } };
    const ab = try meetToolSchemasAlloc(allocator, &left, &right);
    defer allocator.free(ab);
    const ba = try meetToolSchemasAlloc(allocator, &right, &left);
    defer allocator.free(ba);
    try expectEqual(ab.len, ba.len);
    // Different orderings yield same SET (names present on both sides).
    var seen_a_ab = false;
    var seen_b_ab = false;
    for (ab) |s| {
        if (std.mem.eql(u8, s.name, "a")) seen_a_ab = true;
        if (std.mem.eql(u8, s.name, "b")) seen_b_ab = true;
    }
    try expect(seen_a_ab and seen_b_ab);
    var seen_a_ba = false;
    var seen_b_ba = false;
    for (ba) |s| {
        if (std.mem.eql(u8, s.name, "a")) seen_a_ba = true;
        if (std.mem.eql(u8, s.name, "b")) seen_b_ba = true;
    }
    try expect(seen_a_ba and seen_b_ba);
}
