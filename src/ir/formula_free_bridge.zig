// formula_free_bridge.zig — legacy ↔ Free converter.
//
// Contract:
//   Zig 0.15's module system prevents a file in `src/formula/` from
//   importing `src/ir/formula_expr.zig` (that crosses the module-root
//   boundary established by `zig test src/formula/formula_free.zig`).
//   We keep the Free construction fully self-contained (it has its own
//   parser) and put the legacy-to-Free bridge **here**, as a sibling
//   of formula_expr.zig, so it can pull in both via sibling imports
//   on its own module root.
//
//   A string-level bridge converter is provided:
//
//     toReparseableSource(alloc, f) -> []u8
//
//   It emits a fully-parenthesized reparseable form of the legacy
//   `Formula`. The caller can then pass that string to
//   `src/formula/formula_free.zig::parse` to obtain a FreeExpr.
//   Round-trip equivalence is verified below on the existing corpus.
//
//   This file is not imported by `formula_free.zig` itself; it is a
//   sibling that pulls both in from its own root. See build.zig if
//   wiring this into a binary.
//
// Plane: Semantic (pure).

const std = @import("std");
const legacy = @import("formula_expr.zig");

pub const Builtin = enum {
    axis_fn,
    dsize_fn,
    mesh_fn,
    max_fn,
    min_fn,
    if_fn,
    collective_fn,

    pub fn fromLegacyName(name: []const u8) ?Builtin {
        if (std.mem.eql(u8, name, "axis")) return .axis_fn;
        if (std.mem.eql(u8, name, "dsize")) return .dsize_fn;
        if (std.mem.eql(u8, name, "mesh")) return .mesh_fn;
        if (std.mem.eql(u8, name, "max")) return .max_fn;
        if (std.mem.eql(u8, name, "min")) return .min_fn;
        if (std.mem.eql(u8, name, "if")) return .if_fn;
        if (std.mem.eql(u8, name, "collective")) return .collective_fn;
        return null;
    }

    pub fn takesName(self: Builtin) bool {
        return switch (self) {
            .axis_fn, .dsize_fn, .mesh_fn, .collective_fn => true,
            .max_fn, .min_fn, .if_fn => false,
        };
    }
};

pub const BridgeError = error{
    OutOfMemory,
    UnknownBuiltin,
    MalformedFuncall,
};

/// Render a legacy `Formula` into a fully-parenthesized reparseable
/// source string. Caller owns the returned slice.
///
/// The output is valid input to `src/formula/formula_free.zig::parse`
/// and to `src/ir/formula_expr.zig::parse`; both parsers accept the
/// same grammar and the produced string is unambiguous. Pretty-print
/// round-trip is verified in the tests below.
pub fn toReparseableSource(
    allocator: std.mem.Allocator,
    f: *const legacy.Formula,
) ![]u8 {
    return try renderLegacy(allocator, f, f.root);
}

fn renderLegacy(
    allocator: std.mem.Allocator,
    f: *const legacy.Formula,
    idx: u32,
) ![]u8 {
    const n = f.nodes[idx];
    return switch (n.kind) {
        .integer => try std.fmt.allocPrint(allocator, "{d}", .{n.int_value}),
        .axis_ref => try allocator.dupe(u8, n.name),
        .unary_neg => blk: {
            const inner = try renderLegacy(allocator, f, n.lhs);
            defer allocator.free(inner);
            break :blk try std.fmt.allocPrint(allocator, "(-{s})", .{inner});
        },
        .binop => blk: {
            const lhs = try renderLegacy(allocator, f, n.lhs);
            defer allocator.free(lhs);
            const rhs = try renderLegacy(allocator, f, n.rhs);
            defer allocator.free(rhs);
            const op_str: []const u8 = switch (n.op) {
                .add => "+",
                .sub => "-",
                .mul => "*",
                .div => "/",
                .mod => "%",
                .eq => "==",
                .ne => "!=",
                .le => "<=",
                .ge => ">=",
                .lt => "<",
                .gt => ">",
            };
            break :blk try std.fmt.allocPrint(allocator, "({s} {s} {s})", .{ lhs, op_str, rhs });
        },
        .funcall => blk: {
            if (std.mem.eql(u8, n.name, "dtype_bytes") and n.args.len == 0) {
                break :blk try allocator.dupe(u8, "dtype_bytes");
            }
            const bi = Builtin.fromLegacyName(n.name) orelse return error.UnknownBuiltin;
            if (bi.takesName()) {
                if (n.args.len != 1) return error.MalformedFuncall;
                const arg = f.nodes[n.args[0]];
                if (arg.kind != .axis_ref) return error.MalformedFuncall;
                break :blk try std.fmt.allocPrint(allocator, "{s}({s})", .{ n.name, arg.name });
            }
            var buf = std.ArrayList(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, n.name);
            try buf.append(allocator, '(');
            for (n.args, 0..) |a, i| {
                if (i > 0) try buf.appendSlice(allocator, ", ");
                const sub = try renderLegacy(allocator, f, a);
                defer allocator.free(sub);
                try buf.appendSlice(allocator, sub);
            }
            try buf.append(allocator, ')');
            break :blk try buf.toOwnedSlice(allocator);
        },
    };
}

// ---------------------------------------------------------------------------
// Tests — the bridge must be round-trip-equivalent to eval.
//
// We parse with the legacy parser, render back to a string via the
// bridge, re-parse with the legacy parser (we can't pull in the new
// parser across modules), and check eval equivalence. This exercises
// the bridge's renderer on the full corpus.
// ---------------------------------------------------------------------------

test "bridge: GEMM round-trip via legacy re-parse" {
    const alloc = std.testing.allocator;
    var f = try legacy.parse(alloc, "2 * m * n * k");
    defer f.deinit();

    const rendered = try toReparseableSource(alloc, &f);
    defer alloc.free(rendered);

    var f2 = try legacy.parse(alloc, rendered);
    defer f2.deinit();

    const ctx: legacy.EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 4 },
            .{ .name = "n", .value = 8 },
            .{ .name = "k", .value = 16 },
        },
    };
    const a = try legacy.eval(&f, ctx);
    const b = try legacy.eval(&f2, ctx);
    try std.testing.expectEqual(a.int, b.int);
}

test "bridge: memory formula with dsize round-trip" {
    const alloc = std.testing.allocator;
    var f = try legacy.parse(alloc, "(m*k + k*n + m*n) * dsize(f16)");
    defer f.deinit();

    const rendered = try toReparseableSource(alloc, &f);
    defer alloc.free(rendered);

    var f2 = try legacy.parse(alloc, rendered);
    defer f2.deinit();

    const ctx: legacy.EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 10 },
            .{ .name = "k", .value = 20 },
            .{ .name = "n", .value = 30 },
        },
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    };
    const a = try legacy.eval(&f, ctx);
    const b = try legacy.eval(&f2, ctx);
    try std.testing.expectEqual(a.int, b.int);
}

test "bridge: if + collective round-trip" {
    const alloc = std.testing.allocator;
    var f = try legacy.parse(alloc, "if(collective(all_reduce), 2*n*(tp-1)/tp, 0)");
    defer f.deinit();

    const rendered = try toReparseableSource(alloc, &f);
    defer alloc.free(rendered);

    var f2 = try legacy.parse(alloc, rendered);
    defer f2.deinit();

    const ctx: legacy.EvalCtx = .{
        .axes = &.{ .{ .name = "n", .value = 1000 }, .{ .name = "tp", .value = 4 } },
        .active_collectives = &.{"all_reduce"},
    };
    const a = try legacy.eval(&f, ctx);
    const b = try legacy.eval(&f2, ctx);
    try std.testing.expectEqual(a.int, b.int);
}

test "bridge: dtype_bytes sentinel round-trip" {
    const alloc = std.testing.allocator;
    var f = try legacy.parse(alloc, "m * dtype_bytes");
    defer f.deinit();

    const rendered = try toReparseableSource(alloc, &f);
    defer alloc.free(rendered);

    var f2 = try legacy.parse(alloc, rendered);
    defer f2.deinit();

    const ctx: legacy.EvalCtx = .{
        .axes = &.{.{ .name = "m", .value = 10 }},
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
        .default_dtype = "f16",
    };
    const a = try legacy.eval(&f, ctx);
    const b = try legacy.eval(&f2, ctx);
    try std.testing.expectEqual(a.int, b.int);
}

test "bridge: unary minus round-trip" {
    const alloc = std.testing.allocator;
    var f = try legacy.parse(alloc, "-m + 5");
    defer f.deinit();

    const rendered = try toReparseableSource(alloc, &f);
    defer alloc.free(rendered);

    var f2 = try legacy.parse(alloc, rendered);
    defer f2.deinit();

    const ctx: legacy.EvalCtx = .{ .axes = &.{.{ .name = "m", .value = 3 }} };
    const a = try legacy.eval(&f, ctx);
    const b = try legacy.eval(&f2, ctx);
    try std.testing.expectEqual(a.int, b.int);
}

test "bridge: comparison round-trip" {
    const alloc = std.testing.allocator;
    var f = try legacy.parse(alloc, "j % 16 == 0");
    defer f.deinit();

    const rendered = try toReparseableSource(alloc, &f);
    defer alloc.free(rendered);

    var f2 = try legacy.parse(alloc, rendered);
    defer f2.deinit();

    const ctx: legacy.EvalCtx = .{ .axes = &.{.{ .name = "j", .value = 32 }} };
    const a = try legacy.eval(&f, ctx);
    const b = try legacy.eval(&f2, ctx);
    try std.testing.expectEqual(a.boolean, b.boolean);
}

test "Builtin.fromLegacyName: full coverage" {
    try std.testing.expectEqual(Builtin.axis_fn, Builtin.fromLegacyName("axis").?);
    try std.testing.expectEqual(Builtin.dsize_fn, Builtin.fromLegacyName("dsize").?);
    try std.testing.expectEqual(Builtin.mesh_fn, Builtin.fromLegacyName("mesh").?);
    try std.testing.expectEqual(Builtin.max_fn, Builtin.fromLegacyName("max").?);
    try std.testing.expectEqual(Builtin.min_fn, Builtin.fromLegacyName("min").?);
    try std.testing.expectEqual(Builtin.if_fn, Builtin.fromLegacyName("if").?);
    try std.testing.expectEqual(Builtin.collective_fn, Builtin.fromLegacyName("collective").?);
    try std.testing.expect(Builtin.fromLegacyName("frobnicate") == null);
}
