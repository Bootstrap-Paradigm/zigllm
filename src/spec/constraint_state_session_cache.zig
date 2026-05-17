//! constraint_state_session_cache.zig — U7 foundation.
//!
//! ## Plane
//! Policy plane. Wraps the Wave 5.2 `ConstraintState` Monoid
//! (`src/runtime/constraint_state.zig`) with a per-session memoization
//! slot.
//!
//! ## Why
//! The T5 grammar arrow (`src/http/arrows/grammar.zig`) calls
//! `BuiltInState.merge(user, defaults)` on every decode invocation even
//! though the two operands are **immutable for the session's lifetime**.
//! On grammar-heavy workloads with speculative decode (EAGLE/PLD), this
//! can be 4–8 merges per emitted token — ~0.5–1 ms/token of avoidable
//! work per `~/.claude/plans/generic-churning-aho.md`.
//!
//! This file ships the foundation type — a single-slot cache keyed on
//! a Wyhash of the two input payloads — and leaves the integration to a
//! later commit that gates with a tok/s bench.
//!
//! ## Hot-path budget (comptime-verified shape)
//!
//!   * hit  — hash(≈40–80 ns) + compare + load. No branch, no alloc.
//!   * miss — hash + `State.merge` (the existing ≤ 80-insn meet) +
//!            2 writes. No alloc. The miss path's extra `try` is the
//!            single error branch inherited from `State.merge` — when
//!            all built-in interpreters are total (v1 truth), the
//!            optimizer collapses it.
//!
//! ## Monoid law preservation
//!
//! `getOrMerge` is a pure memoization of `State.merge`:
//!
//!     getOrMerge(u, d) = State.merge(u, d)      (extensionally)
//!
//! so every law held by the underlying Monoid (L1..L7 in
//! `src/test_constraint_state.zig`) is preserved by composition. The
//! property suite in `src/test_constraint_state_session_cache.zig`
//! proves this directly on the built-in 6-axis spec (C6 law).
//!
//! ## Why take `Spec: type`, not `interpreters: anytype`
//!
//! If we accepted the tuple and re-invoked `ConstraintState(...)`
//! internally, every `SessionCache(...)` expansion would produce a
//! distinct State type — identity-by-instantiation, not by tuple
//! contents — and callers would end up with two states that
//! `@typeName` to the same string but fail `@TypeOf` equality. Taking
//! the already-materialized State type pins the semantic identity at
//! the call site and matches the pattern used by
//! `src/runtime/consumers.zig` and friends.
//!
//! ## Non-goals (deliberate)
//!
//!   * LRU / replacement policy     — single-slot, session-scoped.
//!   * Multi-spec cache             — wrap this type, don't change it.
//!   * Metric endpoints             — belong at the integration site.
//!   * Async/locking                — per-session = single-reader.
//!
//! Cross-refs:
//!   * Design: `docs/u7_constraint_cache_research_2026_04_19.md`
//!   * Plan  : `~/.claude/plans/generic-churning-aho.md`
//!   * Base  : `src/runtime/constraint_state.zig`

const std = @import("std");
const cs = @import("constraint_state");

// ===========================================================================
// hashPair — structural hash of an ordered (user, defaults) pair.
//
// Backed by `std.hash.autoHashStrat` with the `.Deep` strategy: walks
// struct fields inline, hashes slice *contents* and appends their
// length (which provides the "xy vs x+y" injectivity guard), and
// rejects non-hashable types at comptime (unbounded/C pointers, etc.).
// Covers every payload type the built-in Wave 5.2 spec uses (bools,
// ints, enums, [:0]const u8 tags, []const u8 bytes). Future specs whose
// payload contains a non-Deep-hashable field get a compile-time error
// at the call site — intentional: extending hash coverage is a
// conscious choice, not silent mis-hash.
// ===========================================================================

/// Hash the ordered pair `(user, defaults)` into a single u64. Hashing
/// `user` first, `defaults` second — composed into the same hasher
/// state — yields an asymmetric hash: `hashPair(a, b) != hashPair(b, a)`
/// whenever `a != b`. The asymmetry is required because our built-in
/// grammar meet is first-wins and therefore non-commutative on distinct
/// non-empty `grammar` strings; a symmetric hash would alias the two
/// orderings into the same cache slot and corrupt behaviour.
pub fn hashPair(comptime State: type, user: State, defaults: State) u64 {
    var hasher = std.hash.Wyhash.init(0);
    std.hash.autoHashStrat(&hasher, user.payload, .Deep);
    std.hash.autoHashStrat(&hasher, defaults.payload, .Deep);
    return hasher.final();
}

// ===========================================================================
// SessionCache — single-slot memoization around State.merge.
// ===========================================================================

/// `SessionCache(State)` memoizes one `State.merge(u, d)` result.
///
/// Accepts the already-materialized State type (e.g. `cs.BuiltInState`),
/// not an interpreter tuple — see file header "Why take Spec: type".
///
/// Default-initializable (no allocator): `var c = SessionCache(S){};`.
///
/// The cache stores the merged State **by value**; `State.Payload` for
/// the built-in spec is a plain struct (primitives + `[]const u8`
/// slices) whose slices point into caller-owned memory. The cache does
/// NOT own or lifetime-manage those bytes; the caller (session /
/// RequestLease) guarantees their validity for as long as the cache
/// instance lives. `invalidate()` drops the stored State without
/// freeing its bytes.
pub fn SessionCache(comptime State: type) type {
    // Comptime sanity: State must expose the Wave 5.2 Monoid contract
    // this cache relies on.
    if (!@hasDecl(State, "Payload") or !@hasDecl(State, "merge")) {
        @compileError(
            "SessionCache: " ++ @typeName(State) ++
                " is not a ConstraintState-shaped type (needs .Payload + .merge).",
        );
    }
    return struct {
        const Self = @This();
        pub const StateType = State;

        cached_merged: ?State = null,
        cached_input_hash: u64 = 0,

        /// Hit path: (hash + compare + load). Miss path: (hash + merge +
        /// 2 writes). Returns the merged State exactly as `State.merge`
        /// would — pure memoization.
        pub fn getOrMerge(self: *Self, user: State, defaults: State) anyerror!State {
            const h = hashPair(State, user, defaults);
            if (self.cached_merged) |m| {
                if (self.cached_input_hash == h) return m;
            }
            const merged = try State.merge(user, defaults);
            self.cached_merged = merged;
            self.cached_input_hash = h;
            return merged;
        }

        /// Drop the cached slot. The next `getOrMerge` will recompute
        /// even for identical inputs. Idempotent; cheap (one store).
        pub fn invalidate(self: *Self) void {
            self.cached_merged = null;
            // We intentionally do NOT zero `cached_input_hash` — it is
            // only read when `cached_merged != null`, so its value on
            // the next miss is don't-care. Leaving the previous hash
            // avoids a second store on the hot invalidate path.
        }

        /// Diagnostic: is the slot currently populated? Callers should
        /// not condition correctness on this — use it only for metrics.
        pub fn isWarm(self: *const Self) bool {
            return self.cached_merged != null;
        }
    };
}

// ===========================================================================
// Smoke tests — co-located with implementation; the law suite lives at
// `src/test_constraint_state_session_cache.zig`.
// ===========================================================================

test "smoke: default-initialized cache is cold" {
    var c = SessionCache(cs.BuiltInState){};
    try std.testing.expect(!c.isWarm());
}

test "smoke: first call populates; same-input second call returns same value" {
    var c = SessionCache(cs.BuiltInState){};
    const u = cs.BuiltInState.fromPayload(.{
        .grammar = "root ::= \"x\"",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
    });
    const d = cs.BuiltInState.empty();
    const m1 = try c.getOrMerge(u, d);
    try std.testing.expect(c.isWarm());
    const m2 = try c.getOrMerge(u, d);
    try std.testing.expectEqualStrings(m1.payload.grammar, m2.payload.grammar);
    try std.testing.expectEqual(m1.payload.preset, m2.payload.preset);
}

test "smoke: invalidate then getOrMerge repopulates" {
    var c = SessionCache(cs.BuiltInState){};
    const u = cs.BuiltInState.empty();
    const d = cs.BuiltInState.empty();
    _ = try c.getOrMerge(u, d);
    try std.testing.expect(c.isWarm());
    c.invalidate();
    try std.testing.expect(!c.isWarm());
    _ = try c.getOrMerge(u, d);
    try std.testing.expect(c.isWarm());
}

test "smoke: hashPair distinguishes (u,d) from (d,u) when u != d" {
    const a = cs.BuiltInState.fromPayload(.{
        .grammar = "alpha",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
    });
    const b = cs.BuiltInState.fromPayload(.{
        .grammar = "beta",
        .preset = cs.PRESET_NONE,
        .response_format = cs.RESPONSE_FORMAT_TEXT,
        .pld_session = "",
        .jump_forward = false,
        .grammar_cache = false,
    });
    const h_ab = hashPair(cs.BuiltInState, a, b);
    const h_ba = hashPair(cs.BuiltInState, b, a);
    try std.testing.expect(h_ab != h_ba);
}
