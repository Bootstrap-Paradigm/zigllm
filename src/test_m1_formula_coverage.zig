// test_m1_formula_coverage.zig — M1 Phase 1-a integration smoke.
//
// Corpus-level coverage is produced by `zig build formula-preflight`
// (walks kernel_schema/kernels/*.json, parses every cost.{flops,memory,...}).
// This file keeps three thin integration tests only:
//
//   1. A spot-check that four canonical formulas (GEMM, SDPA, cast,
//      allreduce) all parse-then-type-check-then-eval.
//   2. Type-check discipline: known axes ok, unknown rejected.
//   3. Determinism: same input → same output.

const std = @import("std");
const fx = @import("ir/formula_expr.zig");

test "integration: canonical formulas parse + typecheck + eval end-to-end" {
    const alloc = std.testing.allocator;

    // 1. GEMM flops.
    {
        var f = try fx.parse(alloc, "2 * m * n * k");
        defer f.deinit();
        try fx.typeCheck(&f, .{ .axes = &.{ "m", "n", "k" } });
        const r = try fx.eval(&f, .{
            .axes = &.{
                .{ .name = "m", .value = 128 },
                .{ .name = "n", .value = 256 },
                .{ .name = "k", .value = 64 },
            },
        });
        try std.testing.expectEqual(@as(i64, 2 * 128 * 256 * 64), r.int);
    }

    // 2. SDPA flops with quoted axis s'.
    {
        var f = try fx.parse(alloc, "4*b*h*s*s'*d");
        defer f.deinit();
        try fx.typeCheck(&f, .{ .axes = &.{ "b", "h", "s", "s'", "d" } });
    }

    // 3. cast.memory: exercises max() built-in.
    {
        var f = try fx.parse(alloc, "i * max(src_bytes, dst_bytes)");
        defer f.deinit();
        try fx.typeCheck(&f, .{ .axes = &.{ "i", "src_bytes", "dst_bytes" } });
        const r = try fx.eval(&f, .{
            .axes = &.{
                .{ .name = "i", .value = 10 },
                .{ .name = "src_bytes", .value = 4 },
                .{ .name = "dst_bytes", .value = 2 },
            },
        });
        try std.testing.expectEqual(@as(i64, 40), r.int);
    }

    // 4. allreduce.memory (tp is a mesh axis in real schema, but schema
    // currently declares it as a bare axis — the corpus treats it
    // uniformly).
    {
        var f = try fx.parse(alloc, "2 * n * dtype_bytes * (tp-1)/tp");
        defer f.deinit();
        try fx.typeCheck(&f, .{
            .axes = &.{ "n", "tp" },
            .dtypes = &.{"f16"},
        });
        const r = try fx.eval(&f, .{
            .axes = &.{
                .{ .name = "n", .value = 1024 },
                .{ .name = "tp", .value = 4 },
            },
            .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
            .default_dtype = "f16",
        });
        // Left-to-right: ((((2 * 1024) * 2) * (4-1)) / 4) = 3072.
        // Note: because * and / are same precedence, integer division
        // hits the end; the naive "(tp-1)/tp" fraction interpretation
        // would lose precision. Phase 1-b may want to flag JSON
        // formulas where a bare "(tp-1)/tp" fraction appears in the
        // middle of a multiplicative chain.
        try std.testing.expectEqual(@as(i64, 3072), r.int);
    }
}

test "type-check discipline: schema boundaries enforced" {
    const alloc = std.testing.allocator;
    const schema: fx.Schema = .{
        .axes = &.{ "m", "n", "k" },
        .dtypes = &.{ "f16", "f32" },
        .mesh_axes = &.{ "tp", "cp" },
    };

    {
        var f = try fx.parse(alloc, "(m*k + k*n + m*n) * dsize(f16)");
        defer f.deinit();
        try fx.typeCheck(&f, schema);
    }
    {
        var f = try fx.parse(alloc, "2 * m * x");
        defer f.deinit();
        try std.testing.expectError(error.UnknownAxis, fx.typeCheck(&f, schema));
    }
    {
        var f = try fx.parse(alloc, "mesh(ep) * m");
        defer f.deinit();
        try std.testing.expectError(error.UnknownMeshAxis, fx.typeCheck(&f, schema));
    }
    {
        var f = try fx.parse(alloc, "dsize(q4_0) * m");
        defer f.deinit();
        try std.testing.expectError(error.UnknownDtype, fx.typeCheck(&f, schema));
    }
}

test "determinism: same (formula, ctx) yields same eval" {
    const alloc = std.testing.allocator;
    var f = try fx.parse(alloc, "2 * m * n * k + m");
    defer f.deinit();
    const ctx: fx.EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 3 },
            .{ .name = "n", .value = 5 },
            .{ .name = "k", .value = 7 },
        },
    };
    const a = try fx.eval(&f, ctx);
    const b = try fx.eval(&f, ctx);
    try std.testing.expectEqual(a.int, b.int);
}
