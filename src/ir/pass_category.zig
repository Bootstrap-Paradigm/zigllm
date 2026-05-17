// pass_category.zig — Passes as morphisms in a Zig-objects category.
//
// Contract (abstraction discipline, 2026-04-18):
//   Compile-pipeline passes (classify / verify / schedule / place / etc.)
//   today are heterogeneous `fn run(g, alloc) !X` functions glued by
//   hand. Composition is "call f, pass result to g". No compositional
//   guarantee, no type-level pipeline check.
//
//   This module introduces:
//
//     Pass(A, B)        = morphism from A to B
//     identity(T)       = id morphism T → T         (unit of ∘)
//     compose(p, q)     = morphism A → C            (associative ∘)
//     parallel(p, q)    = A × C → B × D             (product category)
//     fanOut(p, q)      = A → B × C                 (diagonal + parallel)
//     Pair(A, B)        = named product type (shared by parallel/fanOut)
//
//   Laws verified by property tests:
//     left identity:   compose(identity, p) = p
//     right identity:  compose(p, identity) = p
//     associativity:   compose(compose(p, q), r) = compose(p, compose(q, r))
//
// Why this matters:
//   - Pipeline assembly becomes math: `classify → verify → schedule`
//     is a single Pass(Graph, DispatchPlan) with compile-time type
//     checks. Wrong order → compile error.
//   - Parallel passes get an explicit combinator — no ad-hoc threading.
//   - Stage type mismatches are caught at comptime, not in test runs.
//
// Implementation note:
//   compose/parallel/fanOut all take their pass arguments as `comptime`
//   so the synthesized Glue struct captures the specific inner passes.
//   This gives re-entrancy + thread safety without runtime allocation.
//   All pipeline assembly must happen with comptime-known passes (the
//   normal case at init). Use `comptime compose(...)` at local scope
//   if Zig won't infer comptime-ness from the surrounding declaration.
//
// Plane: Semantic (pipeline algebra).
// Category role: Pass = morphism in the Kleisli category for the
// `Allocator × anyerror!` monad over Zig types.

const std = @import("std");

// ---------------------------------------------------------------------------
// Core: Pass(A, B)
// ---------------------------------------------------------------------------

/// A single pass from input A to output B. `run` is the morphism;
/// `name` labels the pass for debug dumps + test failures.
///
/// Allocator discipline: `run` owns allocations inside B; when a
/// downstream pass consumes B, it takes ownership. Composition does
/// NOT auto-free intermediate values.
pub fn Pass(comptime A: type, comptime B: type) type {
    return struct {
        pub const In = A;
        pub const Out = B;

        name: []const u8,
        run: *const fn (allocator: std.mem.Allocator, in: A) anyerror!B,
    };
}

/// Named product type, shared between parallel's arg and result, and
/// fanOut's result. Using a named constructor rather than anonymous
/// structs so parallel/fanOut's declared return type matches the
/// runtime value type exactly.
pub fn Pair(comptime A: type, comptime B: type) type {
    return struct { first: A, second: B };
}

// ---------------------------------------------------------------------------
// Identity morphism.
// ---------------------------------------------------------------------------

pub fn identity(comptime T: type) Pass(T, T) {
    const Helper = struct {
        fn run(allocator: std.mem.Allocator, in: T) anyerror!T {
            _ = allocator;
            return in;
        }
    };
    return .{ .name = "identity", .run = Helper.run };
}

// ---------------------------------------------------------------------------
// Composition — the core arrow operation.
// ---------------------------------------------------------------------------

/// `compose(A, B, C, p: A→B, q: B→C) = A→C`.
///
/// `p` and `q` are comptime; each call synthesizes a fresh Glue struct
/// closing over the specific inner passes. Re-entrant + thread-safe.
pub fn compose(
    comptime A: type,
    comptime B: type,
    comptime C: type,
    comptime p: Pass(A, B),
    comptime q: Pass(B, C),
) Pass(A, C) {
    const Glue = struct {
        fn run(allocator: std.mem.Allocator, in: A) anyerror!C {
            const mid = try p.run(allocator, in);
            return try q.run(allocator, mid);
        }
    };
    return .{ .name = "compose", .run = Glue.run };
}

// ---------------------------------------------------------------------------
// Product category: parallel + fanOut
// ---------------------------------------------------------------------------

/// Product of two passes: (p × q) : A × C → B × D. Runs p on `.first`
/// and q on `.second`.
pub fn parallel(
    comptime A: type,
    comptime B: type,
    comptime C: type,
    comptime D: type,
    comptime p: Pass(A, B),
    comptime q: Pass(C, D),
) Pass(Pair(A, C), Pair(B, D)) {
    const InT = Pair(A, C);
    const OutT = Pair(B, D);
    const Glue = struct {
        fn run(allocator: std.mem.Allocator, in: InT) anyerror!OutT {
            const b = try p.run(allocator, in.first);
            const d = try q.run(allocator, in.second);
            return .{ .first = b, .second = d };
        }
    };
    return .{ .name = "parallel", .run = Glue.run };
}

/// FanOut: A → B × C. Runs both passes on the same input.
pub fn fanOut(
    comptime A: type,
    comptime B: type,
    comptime C: type,
    comptime p: Pass(A, B),
    comptime q: Pass(A, C),
) Pass(A, Pair(B, C)) {
    const OutT = Pair(B, C);
    const Glue = struct {
        fn run(allocator: std.mem.Allocator, in: A) anyerror!OutT {
            const b = try p.run(allocator, in);
            const c = try q.run(allocator, in);
            return .{ .first = b, .second = c };
        }
    };
    return .{ .name = "fanOut", .run = Glue.run };
}

// ---------------------------------------------------------------------------
// Tests — category laws + combinator semantics.
// ---------------------------------------------------------------------------

fn incRun(allocator: std.mem.Allocator, in: u64) anyerror!u64 {
    _ = allocator;
    return in + 1;
}
fn doubleRun(allocator: std.mem.Allocator, in: u64) anyerror!u64 {
    _ = allocator;
    return in * 2;
}
fn squareRun(allocator: std.mem.Allocator, in: u64) anyerror!u64 {
    _ = allocator;
    return in * in;
}

const inc_pass: Pass(u64, u64) = .{ .name = "inc", .run = incRun };
const double_pass: Pass(u64, u64) = .{ .name = "double", .run = doubleRun };
const square_pass: Pass(u64, u64) = .{ .name = "square", .run = squareRun };

test "category: left identity — compose(identity, p) ≡ p" {
    const allocator = std.testing.allocator;
    const lhs = comptime compose(u64, u64, u64, identity(u64), double_pass);
    var i: u64 = 0;
    while (i < 20) : (i += 1) {
        try std.testing.expectEqual(
            try double_pass.run(allocator, i),
            try lhs.run(allocator, i),
        );
    }
}

test "category: right identity — compose(p, identity) ≡ p" {
    const allocator = std.testing.allocator;
    const rhs = comptime compose(u64, u64, u64, double_pass, identity(u64));
    var i: u64 = 0;
    while (i < 20) : (i += 1) {
        try std.testing.expectEqual(
            try double_pass.run(allocator, i),
            try rhs.run(allocator, i),
        );
    }
}

test "category: associativity — (p ∘ q) ∘ r ≡ p ∘ (q ∘ r)" {
    const allocator = std.testing.allocator;
    const pq = comptime compose(u64, u64, u64, inc_pass, double_pass);
    const pq_r = comptime compose(u64, u64, u64, pq, square_pass);

    const qr = comptime compose(u64, u64, u64, double_pass, square_pass);
    const p_qr = comptime compose(u64, u64, u64, inc_pass, qr);

    var i: u64 = 0;
    while (i < 10) : (i += 1) {
        try std.testing.expectEqual(
            try pq_r.run(allocator, i),
            try p_qr.run(allocator, i),
        );
    }
}

test "compose: three-pass pipeline runs in order" {
    const allocator = std.testing.allocator;
    const step1 = comptime compose(u64, u64, u64, inc_pass, double_pass);
    const full = comptime compose(u64, u64, u64, step1, square_pass);
    // For x=3: (3+1)*2 = 8, 8*8 = 64.
    try std.testing.expectEqual(@as(u64, 64), try full.run(allocator, 3));
}

test "parallel: product pass runs each half independently" {
    const allocator = std.testing.allocator;
    const both = comptime parallel(u64, u64, u64, u64, inc_pass, double_pass);
    const input: Pair(u64, u64) = .{ .first = 5, .second = 7 };
    const out = try both.run(allocator, input);
    try std.testing.expectEqual(@as(u64, 6), out.first); // 5 + 1
    try std.testing.expectEqual(@as(u64, 14), out.second); // 7 * 2
}

test "fanOut: one input feeds both passes" {
    const allocator = std.testing.allocator;
    const fan = comptime fanOut(u64, u64, u64, inc_pass, square_pass);
    const out = try fan.run(allocator, 5);
    try std.testing.expectEqual(@as(u64, 6), out.first); // 5 + 1
    try std.testing.expectEqual(@as(u64, 25), out.second); // 5 * 5
}

// Heterogeneous pipeline: u64 → []u8 → usize.
fn toStrRun(alloc: std.mem.Allocator, in: u64) anyerror![]u8 {
    return std.fmt.allocPrint(alloc, "{d}", .{in});
}
fn lenRun(alloc: std.mem.Allocator, in: []u8) anyerror!usize {
    defer alloc.free(in);
    return in.len;
}
const to_str: Pass(u64, []u8) = .{ .name = "to_str", .run = toStrRun };
const len_pass: Pass([]u8, usize) = .{ .name = "len", .run = lenRun };

test "heterogeneous pipeline: A → B → C with different types" {
    const allocator = std.testing.allocator;
    const pipeline = comptime compose(u64, []u8, usize, to_str, len_pass);

    try std.testing.expectEqual(@as(usize, 1), try pipeline.run(allocator, 5));
    try std.testing.expectEqual(@as(usize, 2), try pipeline.run(allocator, 42));
    try std.testing.expectEqual(@as(usize, 4), try pipeline.run(allocator, 1234));
}

// Error propagation.
fn failAt7Run(allocator: std.mem.Allocator, in: u64) anyerror!u64 {
    _ = allocator;
    if (in == 7) return error.UnluckyNumber;
    return in;
}
const fail_at_7: Pass(u64, u64) = .{ .name = "fail7", .run = failAt7Run };

test "composition: error propagates, short-circuits downstream" {
    const allocator = std.testing.allocator;
    const pipeline = comptime compose(u64, u64, u64, fail_at_7, double_pass);

    try std.testing.expectEqual(@as(u64, 12), try pipeline.run(allocator, 6));
    try std.testing.expectError(error.UnluckyNumber, pipeline.run(allocator, 7));
}

test "re-entrancy: two independently composed pipelines do not share state" {
    const allocator = std.testing.allocator;
    const p1 = comptime compose(u64, u64, u64, inc_pass, double_pass); // (x+1)*2
    const p2 = comptime compose(u64, u64, u64, double_pass, inc_pass); // (x*2)+1

    try std.testing.expectEqual(@as(u64, 12), try p1.run(allocator, 5));
    try std.testing.expectEqual(@as(u64, 11), try p2.run(allocator, 5));
    try std.testing.expectEqual(@as(u64, 14), try p1.run(allocator, 6));
    try std.testing.expectEqual(@as(u64, 13), try p2.run(allocator, 6));
    try std.testing.expectEqual(@as(u64, 12), try p1.run(allocator, 5));
}
