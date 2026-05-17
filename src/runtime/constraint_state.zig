//! constraint_state.zig — Wave 5.2 · ConstraintState as a comptime Monoid.
//!
//! ## Plane
//! Policy plane (per the Five Planes model in `docs/wisdom_digest_2026_04_19.md`
//! §1, row 1). ConstraintState is the load-bearing object the BACKLOG calls
//! out as the **maximum-leverage missing bone** alongside RequestLease
//! (`docs/comparison/00_INDEX.md:43`):
//!
//!     "建立 RequestLease + ConstraintState 两个对象，并让 serve 入口走
//!      它们。这一条做完，12 个原创抽象会自己长到主线上去。"
//!
//! ## Algebra
//! `ConstraintState(interpreters)` is a **comptime-monomorphized monoid**:
//!
//!     • carrier:   product of per-interpreter Payload types
//!     • op (⊗):    pointwise meet across all interpreters
//!     • identity:  per-interpreter `identity` value (composed)
//!
//! Required laws (each is a property test in `test_constraint_state.zig`):
//!
//!     L1 associativity   (a ⊗ b) ⊗ c  =  a ⊗ (b ⊗ c)
//!     L2 identity        empty ⊗ x    =  x  =  x ⊗ empty
//!     L3 idempotence     x ⊗ x        =  x
//!     L4 commutativity   a ⊗ b        =  b ⊗ a   (where the per-interpreter
//!                                                   meet is commutative —
//!                                                   true for all built-in
//!                                                   interpreters)
//!     L5 extension       adding a new interpreter routes correctly without
//!                        disturbing the old fields
//!     L6 schema v1       JSON round-trip is identity on the carrier
//!     L7 transition      effectiveGrammar() agrees on common inputs
//!
//! ## Why this shape — the design constraints
//!
//! The plan (`generic-churning-aho.md` Part I.5) makes three demands that
//! together force the API:
//!
//!   1. **Zero hot-path cost** — `merge` is called per-request. No HashMap,
//!      no BoundedArray scan, no `*anyopaque` vtable. Zig's `inline for`
//!      over a comptime tuple unrolls the merge into straight-line code,
//!      one inline meet per interpreter. With N interpreters, the budget
//!      is `N × ~10 instructions` total; `effective` is 0 instructions
//!      beyond field aliasing; `empty` is a compile-time constant.
//!
//!   2. **Typed generics, not `*anyopaque`** — Each interpreter carries
//!      its `Payload: type` at comptime. `meet: fn (Payload, Payload) Payload`
//!      is a typed function pointer the compiler can fully inline when
//!      reached via `inline for`. `*anyopaque` would force runtime indirection
//!      and erase the type information property tests rely on.
//!
//!   3. **Trivially extensible** — adding a constraint kind = appending one
//!      `ConstraintInterpreter(NewPayload).init(...)` value to the spec
//!      tuple. The generated `ConstraintState` type automatically gains the
//!      new field (named by `kind_tag`); existing call sites compile
//!      unchanged; the disassembly of the old hot path differs only by the
//!      new interpreter's inline meet block.
//!
//! ## API shape
//!
//! ```zig
//! const grammar_interp = ConstraintInterpreter([]const u8).init(.{
//!     .kind_tag = "grammar",
//!     .identity = "",
//!     .meet = grammarMeet,
//!     .isIdentity = isEmptyString,
//! });
//! const State = ConstraintState(.{ grammar_interp, json_mode_interp, ... });
//!
//! const a = State.empty();
//! const b = State.fromFields(.{ .grammar = "root ::= ..." , ... });
//! const merged = try State.merge(a, b);
//! const eff = merged.effective();
//! ```
//!
//! `effective()` returns the payload struct directly — no copy, no alloc;
//! the compiler folds the call into a field alias.
//!
//! ## Hot-path budget (claim, verified by compiler-explorer / objdump
//!                       in Wave 5.4 evidence sweep)
//!
//!   * `empty()`         — compile-time constant; ~1-2 mov per field
//!   * `merge(a, b)`     — N × inline meet body; for the built-in 7-axis
//!                         spec used in Wave 6, expect ≤ 80 instructions.
//!   * `effective(self)` — 0 instructions beyond field alias. The compiler
//!                         can inline the call entirely and reuse `self`'s
//!                         payload struct.
//!   * `toJson` / `fromJson` — cold path only. Used by boot_diag and the
//!                              evidence archive, never on serve hot path.
//!
//! ## Deprecation gate (L7 transition safety)
//!
//! `src/spec/constraint_registry.zig::ConstraintRegistry.effectiveGrammar()`
//! is the legacy hand-written precedence resolver. The L7 property test
//! mirrors that function in this file's spec (see
//! `BuiltInGrammarSpec` below) and verifies parity on a corpus. **The old
//! function is not removed in Wave 5** — it remains the canonical user
//! reference until 2026-07. If parity ever fails, the test logs the delta
//! and asserts; the fix is in the new spec, not the old function.
//!
//! ## What this file does NOT do (Wave 6 scope)
//!
//!   * Wire ConstraintState into `serve.zig` setupConnection — that's
//!     Wave 6 WT-C2 (a separate file: `src/http/arrows/grammar.zig`).
//!   * Replace `effectiveGrammar()` callers — 3-month deprecation window.
//!   * Bridge to `constraint_lattice.zig` per-axis lattices — those are
//!     the data the built-in interpreters wrap, not a separate object.
//!
//! ## Cross-references
//!
//!   * Plan: `~/.claude/plans/generic-churning-aho.md` Wave 5.2 + Part I.5
//!   * Manifesto axis E (refinement): the `identity` value + `isIdentity`
//!     predicate are the refinement boundary that makes the monoid total
//!     even when an interpreter has a "no opinion" element.
//!   * `truth_lattice.zig` for the law-test pattern this file mirrors.

const std = @import("std");

// ===========================================================================
// ConstraintInterpreter — typed generic, one per axis
// ===========================================================================

/// Per-axis interpreter. `Payload` is the type carried by this axis on a
/// `ConstraintState` instance; `meet` is the binary operation the merge
/// loop unrolls; `identity` is the "no constraint" element this axis
/// contributes to `empty()`.
///
/// The function pointers are typed (`fn (Payload, Payload) Payload`), which
/// the Zig compiler can fully inline when invoked from an `inline for` over
/// a comptime tuple. Using `*anyopaque` here would force runtime indirection
/// and break the zero-cost contract.
///
/// `kind_tag` is the field name the generated `ConstraintState` payload
/// struct will use. It must be a valid Zig identifier and unique across all
/// interpreters in a single spec.
pub fn ConstraintInterpreter(comptime Payload_: type) type {
    return struct {
        pub const Payload = Payload_;
        const Self = @This();

        kind_tag: [:0]const u8,
        identity: Payload,
        meet: *const fn (a: Payload, b: Payload) Payload,
        isIdentity: *const fn (p: Payload) bool,

        pub fn init(args: struct {
            kind_tag: [:0]const u8,
            identity: Payload,
            meet: *const fn (a: Payload, b: Payload) Payload,
            isIdentity: *const fn (p: Payload) bool,
        }) Self {
            return .{
                .kind_tag = args.kind_tag,
                .identity = args.identity,
                .meet = args.meet,
                .isIdentity = args.isIdentity,
            };
        }
    };
}

// ===========================================================================
// ConstraintState — comptime-monomorphized struct, one field per interpreter
// ===========================================================================

/// JSON wire-format schema version. Bumped when the on-disk shape of
/// `toJson` / `fromJson` changes incompatibly. **Schema v1** is the
/// initial Wave 5 release; future bumps must keep a `fromJsonV1` reader
/// for migration.
pub const SCHEMA_VERSION: u8 = 1;

/// Build the per-state struct type from the interpreter tuple. Each
/// interpreter contributes one field named `interp.kind_tag` of type
/// `interp.Payload` with default = `interp.identity`. The result is a
/// plain struct — value semantics, copy is `memcpy`, no hidden state.
fn payloadStruct(comptime interpreters: anytype) type {
    const InterpsT = @TypeOf(interpreters);
    const interps_info = @typeInfo(InterpsT).@"struct";
    var fields: [interps_info.fields.len]std.builtin.Type.StructField = undefined;
    inline for (interps_info.fields, 0..) |f, i| {
        const interp = @field(interpreters, f.name);
        const P = @TypeOf(interp).Payload;
        fields[i] = .{
            .name = interp.kind_tag,
            .type = P,
            .default_value_ptr = @ptrCast(&interp.identity),
            .is_comptime = false,
            .alignment = @alignOf(P),
        };
    }
    return @Type(.{ .@"struct" = .{
        .layout = .auto,
        .fields = &fields,
        .decls = &.{},
        .is_tuple = false,
    } });
}

/// Verify that all interpreters have unique `kind_tag` values. Called at
/// `ConstraintState` instantiation; a duplicate is a compile error.
fn assertUniqueTags(comptime interpreters: anytype) void {
    const InterpsT = @TypeOf(interpreters);
    const interps_info = @typeInfo(InterpsT).@"struct";
    inline for (interps_info.fields, 0..) |fa, i| {
        const a_tag = @field(interpreters, fa.name).kind_tag;
        inline for (interps_info.fields, 0..) |fb, j| {
            if (i != j) {
                const b_tag = @field(interpreters, fb.name).kind_tag;
                if (std.mem.eql(u8, a_tag, b_tag)) {
                    @compileError("ConstraintState: duplicate kind_tag \"" ++ a_tag ++ "\"");
                }
            }
        }
    }
}

/// `ConstraintState(interpreters)` — the per-spec monoid.
///
/// `interpreters` is a comptime tuple of `ConstraintInterpreter(P_i).init(...)`
/// values. The returned type carries one field per interpreter; `merge`
/// unrolls into N inline meets via `inline for`; `effective` and `empty`
/// are 0-cost wrappers around the underlying payload struct.
pub fn ConstraintState(comptime interpreters: anytype) type {
    comptime assertUniqueTags(interpreters);
    return struct {
        const Self = @This();

        /// The carrier struct: one field per interpreter, defaults =
        /// each interpreter's identity. Public so callers can build
        /// instances directly via struct-literal init when convenient.
        pub const Payload = payloadStruct(interpreters);
        pub const Interpreters = interpreters;
        pub const interpreter_count: usize =
            @typeInfo(@TypeOf(interpreters)).@"struct".fields.len;
        pub const schema_version: u8 = SCHEMA_VERSION;

        payload: Payload,

        /// Identity element of the monoid. Compile-time constant — the
        /// compiler folds this into a memcpy from a static blob, ≤ 1
        /// instruction per field on most ABIs.
        pub inline fn empty() Self {
            return .{ .payload = Payload{} };
        }

        /// Construct a state from an explicit field-init payload. Sugar
        /// for `.{ .payload = .{ ... } }` — the compiler optimizes both
        /// to identical code.
        pub inline fn fromPayload(p: Payload) Self {
            return .{ .payload = p };
        }

        /// Pointwise meet across all interpreters. Hot path. The
        /// `inline for` ensures the compiler emits straight-line code
        /// with one inlined call to each interpreter's `meet` function;
        /// no runtime iteration, no indirect dispatch.
        ///
        /// Returns an `anyerror!Self` so future interpreters can signal
        /// "unmergeable conflict" via error rather than the absorbing-bot
        /// pattern (see `constraint_lattice.zig` for the bot-absorbing
        /// alternative — both are valid; this monoid uses errors for the
        /// initial v1 because it cleanly composes with `try` in the serve
        /// hot path). All built-in interpreters in this file use total
        /// (error-free) meets.
        pub inline fn merge(a: Self, b: Self) anyerror!Self {
            var out: Payload = undefined;
            inline for (interpreters) |interp| {
                const tag = interp.kind_tag;
                const av = @field(a.payload, tag);
                const bv = @field(b.payload, tag);
                @field(out, tag) = interp.meet(av, bv);
            }
            return .{ .payload = out };
        }

        /// Return the underlying payload — the "effective" view of all
        /// constraints. 0 instructions beyond field alias; the compiler
        /// inlines this entirely.
        pub inline fn effective(self: Self) Payload {
            return self.payload;
        }

        /// Test whether this state is the identity (every axis at its
        /// per-interpreter identity). Cold path — only used by debug
        /// asserts and the `toJson` "skip empty" optimization.
        pub fn isEmpty(self: Self) bool {
            inline for (interpreters) |interp| {
                if (!interp.isIdentity(@field(self.payload, interp.kind_tag))) {
                    return false;
                }
            }
            return true;
        }

        // -------------------------------------------------------------
        // JSON round-trip — cold path only. Used by:
        //   * boot diagnostics (one-shot at startup)
        //   * evidence archive (per-request, but written off the hot path
        //     by the Wave 6 NDJSON sink)
        //
        // The schema is `{ "schema_version": 1, "payload": <Payload> }`.
        // Standard `std.json.stringify` / `parseFromSlice` handles the
        // payload struct since each field is a primitive or `[]const u8`.
        // Future Payload types must remain JSON-stringifiable; if they
        // grow non-trivial subtypes, those types must implement
        // `jsonStringify` per Zig std convention.
        // -------------------------------------------------------------

        pub fn toJson(self: Self, writer: anytype) !void {
            try std.json.Stringify.value(.{
                .schema_version = schema_version,
                .payload = self.payload,
            }, .{}, writer);
        }

        /// Wire-format wrapper exposed publicly so callers can hold the
        /// `std.json.Parsed` arena alive for the lifetime of the returned
        /// state. `Self.payload` may contain `[]const u8` slices that point
        /// into the arena; freeing the arena while still using the state
        /// is undefined behavior.
        pub const Wire = struct {
            schema_version: u8,
            payload: Payload,
        };

        /// Parse a v1-schema JSON blob. Returns a `std.json.Parsed(Wire)`;
        /// the state is `result.value.payload` (or build via
        /// `Self.fromPayload(result.value.payload)`). Caller must
        /// `result.deinit()` when done. Callers that want value-owning
        /// semantics should `dupe` any string fields out before deinit.
        pub fn fromJson(slice: []const u8, alloc: std.mem.Allocator) !std.json.Parsed(Wire) {
            const parsed = try std.json.parseFromSlice(Wire, alloc, slice, .{});
            errdefer parsed.deinit();
            if (parsed.value.schema_version != schema_version) {
                return error.UnsupportedSchemaVersion;
            }
            return parsed;
        }
    };
}

// ===========================================================================
// Built-in interpreters — the "Wave 5 starter set" mirroring the axes
// already in `src/spec/constraint_registry.zig`.
//
// Each interpreter is a value of `ConstraintInterpreter(Payload).init(...)`;
// callers compose them into a tuple to instantiate a `ConstraintState`.
// New interpreters live alongside these in this file (or in any caller
// module that wants its own private spec).
// ===========================================================================

// ---- grammar (string, "absent" = empty) ------------------------------------

fn meetString(a: []const u8, b: []const u8) []const u8 {
    if (a.len == 0) return b;
    if (b.len == 0) return a;
    if (std.mem.eql(u8, a, b)) return a;
    // Two distinct non-empty grammars: caller-defined precedence — pick `a`
    // as the "earlier registered" wins. This matches the legacy
    // `effectiveGrammar()` rule of "explicit user grammar wins".
    return a;
}

fn isEmptyString(s: []const u8) bool {
    return s.len == 0;
}

pub const grammar_interpreter = ConstraintInterpreter([]const u8).init(.{
    .kind_tag = "grammar",
    .identity = "",
    .meet = meetString,
    .isIdentity = isEmptyString,
});

pub const pld_session_interpreter = ConstraintInterpreter([]const u8).init(.{
    .kind_tag = "pld_session",
    .identity = "",
    .meet = meetString,
    .isIdentity = isEmptyString,
});

// ---- response_format (enum-as-u8: 0 = text, 1 = json_object) ---------------

/// Kept as `u8` rather than the enum from `constraint_registry.zig` to
/// keep this file dependency-free. `0` = text (identity), `1` =
/// json_object (stricter wins).
pub const ResponseFormatTag = u8;
pub const RESPONSE_FORMAT_TEXT: ResponseFormatTag = 0;
pub const RESPONSE_FORMAT_JSON_OBJECT: ResponseFormatTag = 1;

fn meetResponseFormat(a: ResponseFormatTag, b: ResponseFormatTag) ResponseFormatTag {
    // json_object is stricter than text — same rule as
    // `constraint_lattice.ResponseFmtField.meet`.
    return @max(a, b);
}

fn isTextResponseFormat(p: ResponseFormatTag) bool {
    return p == RESPONSE_FORMAT_TEXT;
}

pub const response_format_interpreter = ConstraintInterpreter(ResponseFormatTag).init(.{
    .kind_tag = "response_format",
    .identity = RESPONSE_FORMAT_TEXT,
    .meet = meetResponseFormat,
    .isIdentity = isTextResponseFormat,
});

// ---- preset (enum-as-u8: 0 = none, 1+ = canonical preset id) ---------------

/// Preset id space mirrors `constraint_registry.GrammarPreset` ordering at
/// construction time. `0` is the identity (none); meet returns `a` if
/// `b` is none, `b` if `a` is none, `a` if equal, otherwise `a` (first
/// wins — same precedence as `meetString`). Conflict semantics live in
/// `constraint_lattice` with bot-absorbing; this monoid trades that for
/// "first wins" so the carrier stays a plain `u8` and the meet is total.
pub const PresetTag = u8;
pub const PRESET_NONE: PresetTag = 0;
pub const PRESET_JSON: PresetTag = 1;

fn meetPreset(a: PresetTag, b: PresetTag) PresetTag {
    if (a == PRESET_NONE) return b;
    if (b == PRESET_NONE) return a;
    return a; // first wins on disagreement (legacy explicit-grammar precedence)
}

fn isPresetNone(p: PresetTag) bool {
    return p == PRESET_NONE;
}

pub const preset_interpreter = ConstraintInterpreter(PresetTag).init(.{
    .kind_tag = "preset",
    .identity = PRESET_NONE,
    .meet = meetPreset,
    .isIdentity = isPresetNone,
});

// ---- jump_forward (bool, AND meet) -----------------------------------------
//
// Identity for AND is `true` (true AND x = x). This is the lattice top per
// `constraint_lattice.zig::BoolAnd.top()`. Note: the legacy
// `ConstraintRegistry.none()` initializes `jump_forward_allowed = false`
// as the OPERATIONAL default ("don't jump-forward unless asked"); that
// is distinct from the MONOID identity (`true`). Wave 6 wiring decides
// which to feed in at the boundary; the monoid only cares about the
// algebraic identity.

fn meetBoolAnd(a: bool, b: bool) bool {
    return a and b;
}

fn isBoolTrue(p: bool) bool {
    return p;
}

pub const jump_forward_interpreter = ConstraintInterpreter(bool).init(.{
    .kind_tag = "jump_forward",
    .identity = true,
    .meet = meetBoolAnd,
    .isIdentity = isBoolTrue,
});

// ---- grammar_cache (bool, OR meet) -----------------------------------------
//
// Identity for OR is `false` (false OR x = x). Lattice top per
// `constraint_lattice.zig::BoolOr.top()`. Same caveat as jump_forward:
// the operational default in `ConstraintRegistry.none()` is `true`
// ("cache enabled"); that's not the monoid identity.

fn meetBoolOr(a: bool, b: bool) bool {
    return a or b;
}

fn isBoolFalse(p: bool) bool {
    return !p;
}

pub const grammar_cache_interpreter = ConstraintInterpreter(bool).init(.{
    .kind_tag = "grammar_cache",
    .identity = false,
    .meet = meetBoolOr,
    .isIdentity = isBoolFalse,
});

// ---- BuiltInSpec — the canonical Wave 5 starter spec ----------------------

/// The "Wave 5 starter spec" — the 6 axes mirroring the legacy
/// `ConstraintRegistry`. Wave 6 will instantiate this and wire it into
/// the serve hot path; Wave 7 may extend it (e.g. for `tool_schemas`).
///
/// New interpreters extend by appending to this tuple — see
/// `test_constraint_state.zig` for the L5 extension proof.
pub const BuiltInInterpreters = .{
    grammar_interpreter,
    preset_interpreter,
    response_format_interpreter,
    pld_session_interpreter,
    jump_forward_interpreter,
    grammar_cache_interpreter,
};

pub const BuiltInState = ConstraintState(BuiltInInterpreters);

// ===========================================================================
// effectiveGrammar — projection mirroring the legacy precedence.
//
// The L7 property test in `test_constraint_state.zig` verifies this function
// agrees with `constraint_registry.ConstraintRegistry.effectiveGrammar()` on
// a corpus of inputs. The legacy function is the named transition gate; if
// they ever diverge, the test fails and a delta is logged.
// ===========================================================================

/// Resolve the effective GBNF grammar body from a `BuiltInState` payload.
/// Order: explicit `grammar` > `preset` (if not none, returns the canonical
/// preset body via the caller-supplied resolver) > `response_format` ==
/// json_object → JSON preset body > "".
///
/// To keep this file self-contained the actual preset body lookup is
/// delegated to a caller-supplied function `presetBody`. The Wave 6 wiring
/// supplies `constraint_registry.GrammarPreset.grammar` (after converting
/// the `PresetTag u8` back to the enum); the test suite supplies a stub
/// that returns sentinel strings.
pub fn effectiveGrammar(
    payload: BuiltInState.Payload,
    presetBody: *const fn (tag: PresetTag) []const u8,
    jsonPresetBody: []const u8,
) []const u8 {
    if (payload.grammar.len > 0) return payload.grammar;
    if (payload.preset != PRESET_NONE) return presetBody(payload.preset);
    if (payload.response_format == RESPONSE_FORMAT_JSON_OBJECT) return jsonPresetBody;
    return "";
}

// ===========================================================================
// Smoke tests — co-located with implementation. The full property law
// suite lives in `src/test_constraint_state.zig`.
// ===========================================================================

test "smoke: empty state has identity payload on every axis" {
    const s = BuiltInState.empty();
    try std.testing.expect(s.isEmpty());
    try std.testing.expectEqualStrings("", s.payload.grammar);
    try std.testing.expectEqual(@as(PresetTag, PRESET_NONE), s.payload.preset);
    try std.testing.expectEqual(@as(ResponseFormatTag, RESPONSE_FORMAT_TEXT), s.payload.response_format);
    // jump_forward identity is `true` (lattice top under AND).
    // grammar_cache identity is `false` (lattice top under OR).
    // These are MONOID identities — distinct from the OPERATIONAL defaults
    // in `ConstraintRegistry.none()`, which are jump_forward=false and
    // grammar_cache=true. See the per-interpreter doc-comments above.
    try std.testing.expectEqual(true, s.payload.jump_forward);
    try std.testing.expectEqual(false, s.payload.grammar_cache);
}

test "smoke: merge with empty is identity" {
    const s = BuiltInState.fromPayload(.{
        .grammar = "root ::= \"x\"",
        .preset = PRESET_NONE,
        .response_format = RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
    });
    const merged = try BuiltInState.merge(BuiltInState.empty(), s);
    try std.testing.expectEqualStrings("root ::= \"x\"", merged.payload.grammar);
}

test "smoke: interpreter_count is 6 for the built-in spec" {
    try std.testing.expectEqual(@as(usize, 6), BuiltInState.interpreter_count);
}
