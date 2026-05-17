// arrow.zig — typed pipeline primitive for the HTTP request flow.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis C.
//
// This is the foundation for axis C's "arrow-composable HTTP pipeline".
// It lands first as a pure scaffold — no serve.zig call sites are
// migrated yet. The point of landing it in isolation is to nail down
// the composition laws (identity + associativity) with property tests
// so that the later incremental migration of setupConnection has a
// solid substrate.
//
// What this closes (reverse-engineered from serve.zig pain):
//
//   `setupConnection` has 9 inputs and 500 LOC of procedural soup
//   mixing RequestParse → AdmissionGate → ChatTemplateApply →
//   PrefixMatch → GrammarResolve → ResponseEmit. Reordering any two
//   can break a downstream invariant (e.g., grammar resolution
//   reading chat-templated tokens). There is no type signature at
//   each boundary forcing the earlier step's output to match the
//   later step's input.
//
// The contract this module enforces:
//
//   An `Arrow(Ctx, A, B, E)` is a function from A to
//   `Result(B, E)` with access to a shared mutable `Ctx`.
//   Composition `andThen(f, g)` chains them so the output type of f
//   becomes the input type of g. The compiler refuses any reorder
//   that violates the type chain.
//
// Laws verified by `zig build test-properties`:
//
//   identity_left:  andThen(id, f)        ≡ f
//   identity_right: andThen(f, id)        ≡ f
//   associativity:  andThen(andThen(f,g), h) ≡ andThen(f, andThen(g,h))
//
// These laws make it safe to factor a 6-arrow pipeline into
// "RequestParse >>> Admission >>> (ChatApply >>> PrefixMatch) >>>
// Grammar >>> Emit" or any other associative grouping without
// changing semantics — only readability.
//
// Why a fresh primitive and not `std.meta.Tuple` / existing Zig:
//   Zig has no ADT monadic machinery in std. We roll a minimal
//   Result + Arrow + andThen directly. ~40 LOC. Pure comptime.

const std = @import("std");

/// Disjoint sum: `{ ok: T } | { err: E }`. Arrows return this so the
/// error type is explicit at every boundary. Deliberately named
/// `Result` rather than `Try` or `Either` because that matches
/// Rust/Swift intuition and reads well in error-path code.
pub fn Result(comptime T: type, comptime E: type) type {
    return union(enum) {
        ok: T,
        err: E,

        const Self = @This();

        pub fn isOk(self: Self) bool {
            return self == .ok;
        }

        pub fn unwrap(self: Self) T {
            return switch (self) {
                .ok => |v| v,
                .err => @panic("Result.unwrap on err"),
            };
        }
    };
}

/// An arrow `A → Result(B, E)` with access to a shared context.
/// Ctx is passed by pointer so arrows can accumulate state
/// (e.g., log a trace event, bump a metric) — this is where
/// axis F's Kleisli-over-Trace will later plug in.
pub fn Arrow(comptime Ctx: type, comptime A: type, comptime B: type, comptime E: type) type {
    return *const fn (ctx: *Ctx, a: A) Result(B, E);
}

/// The identity arrow. `id(a) = .ok(a)`. Left/right unit of `andThen`.
pub fn identity(comptime Ctx: type, comptime A: type, comptime E: type) Arrow(Ctx, A, A, E) {
    return struct {
        fn id(ctx: *Ctx, a: A) Result(A, E) {
            _ = ctx;
            return .{ .ok = a };
        }
    }.id;
}

/// Kleisli composition: `andThen(f, g)(a) = g(f(a).ok)` short-circuiting
/// on err. The compiler checks that f's output type matches g's input.
pub fn andThen(
    comptime Ctx: type,
    comptime A: type,
    comptime B: type,
    comptime C: type,
    comptime E: type,
    comptime f: Arrow(Ctx, A, B, E),
    comptime g: Arrow(Ctx, B, C, E),
) Arrow(Ctx, A, C, E) {
    return struct {
        fn composed(ctx: *Ctx, a: A) Result(C, E) {
            return switch (f(ctx, a)) {
                .ok => |b| g(ctx, b),
                .err => |e| .{ .err = e },
            };
        }
    }.composed;
}

// ---------------------------------------------------------------
// Tests — composition laws.
// Nested andThen() / identity() calls must be bound via `comptime`
// before being passed to an outer andThen(), because the return value
// of a regular call is not seen as comptime-known by Zig 0.15 even
// though everything in play is comptime.
// ---------------------------------------------------------------

const testing = std.testing;

const TCtx = struct { events: u32 = 0 };

const TErr = enum { boom };

fn tInc(ctx: *TCtx, a: u32) Result(u32, TErr) {
    ctx.events += 1;
    return .{ .ok = a + 1 };
}

fn tDouble(ctx: *TCtx, a: u32) Result(u32, TErr) {
    ctx.events += 1;
    return .{ .ok = a * 2 };
}

fn tFail(ctx: *TCtx, a: u32) Result(u32, TErr) {
    ctx.events += 1;
    _ = a;
    return .{ .err = .boom };
}

fn tToStr(ctx: *TCtx, a: u32) Result([]const u8, TErr) {
    ctx.events += 1;
    return .{ .ok = if (a == 2) "two" else if (a == 4) "four" else "other" };
}

test "identity_left: andThen(id, f) ≡ f" {
    const id = comptime identity(TCtx, u32, TErr);
    const f = tInc;
    const composed = comptime andThen(TCtx, u32, u32, u32, TErr, id, f);
    var ctx = TCtx{};
    const r = composed(&ctx, 5);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 6), r.unwrap());
}

test "identity_right: andThen(f, id) ≡ f" {
    const f = tInc;
    const id = comptime identity(TCtx, u32, TErr);
    const composed = comptime andThen(TCtx, u32, u32, u32, TErr, f, id);
    var ctx = TCtx{};
    const r = composed(&ctx, 5);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 6), r.unwrap());
}

test "associativity: (f >>> g) >>> h ≡ f >>> (g >>> h)" {
    const f = tInc;
    const g = tDouble;
    const h = tToStr;
    const fg = comptime andThen(TCtx, u32, u32, u32, TErr, f, g);
    const gh = comptime andThen(TCtx, u32, u32, []const u8, TErr, g, h);
    const left = comptime andThen(TCtx, u32, u32, []const u8, TErr, fg, h);
    const right = comptime andThen(TCtx, u32, u32, []const u8, TErr, f, gh);
    var c1 = TCtx{};
    var c2 = TCtx{};
    const r1 = left(&c1, 1);
    const r2 = right(&c2, 1);
    try testing.expect(r1.isOk());
    try testing.expect(r2.isOk());
    try testing.expectEqualStrings("four", r1.unwrap());
    try testing.expectEqualStrings("four", r2.unwrap());
    try testing.expectEqual(c1.events, c2.events);
}

test "err short-circuits: andThen(fail, f) never runs f" {
    const fail = tFail;
    const f = tInc;
    const composed = comptime andThen(TCtx, u32, u32, u32, TErr, fail, f);
    var ctx = TCtx{};
    const r = composed(&ctx, 5);
    try testing.expect(!r.isOk());
    try testing.expectEqual(@as(u32, 1), ctx.events); // only fail ran
}

test "Ctx accumulates across arrows (Kleisli-over-state)" {
    const f = tInc;
    const g = tDouble;
    const h = tInc;
    const fg = comptime andThen(TCtx, u32, u32, u32, TErr, f, g);
    const composed = comptime andThen(TCtx, u32, u32, u32, TErr, fg, h);
    var ctx = TCtx{};
    const r = composed(&ctx, 10);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, ((10 + 1) * 2) + 1), r.unwrap()); // 23
    try testing.expectEqual(@as(u32, 3), ctx.events); // 3 arrows ran
}
