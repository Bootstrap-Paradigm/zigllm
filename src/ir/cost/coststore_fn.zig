// coststore_fn.zig — Bridge algebra_match.CostFn → runtime.CostStore.
//
// Glue that lets the Layer 2 selector consume real measured μs from
// CostStore (exp 64 / calibration passes), falling back to span length when
// no measurement exists for a (kernel, backend, bs) key.
//
// Smell #5 + T_L final: cost formulas were strings; now they're pluggable
// fn pointers + measured data. Preference order:
//   1. CostStore.findByLabel(kernel_name, label="", bs)  ← measured μs
//   2. ResourceContract.flops_formula via cost_registry  ← theoretical
//   3. span_len * 1.0                                     ← fallback (favor fusion)

const std = @import("std");
const registry_mod = @import("../../kernel_registry.zig");
const coststore_mod = @import("../../runtime/coststore.zig");
const cost_registry_mod = @import("cost_registry.zig");
const formula_expr = @import("../formula_expr.zig");

pub const KernelId = registry_mod.KernelId;

pub const CostStoreCtx = struct {
    registry: *const registry_mod.Registry,
    store: *const coststore_mod.CostStore,
    /// Backend string used as CostStore partition key ("metal-m1max", etc.)
    backend: []const u8,
    /// Batch size used to disambiguate per-bs entries.
    bs: u32,
    /// Optional: fall through to formula-based cost when CostStore misses.
    fallback_registry: ?*const cost_registry_mod.CostRegistry = null,
    fallback_dims: cost_registry_mod.CostDims = .{},
    /// Optional: formula_expr EvalCtx for math-expression flops strings
    /// (smell #5 resolution). If both `fallback_registry` AND this are set,
    /// fn-ptr registry wins (faster). If only this is set, formulas like
    /// "2*m*n*k" are parsed + evaluated live.
    expr_ctx: ?formula_expr.EvalCtx = null,
    /// Arena allocator used to parse formulas when expr_ctx is set. If null,
    /// uses a throwaway GPA — callers that hit this path frequently should
    /// provide an arena for better perf.
    expr_arena: ?std.mem.Allocator = null,
};

/// CostFn-compatible wrapper. `context` is `*const CostStoreCtx`.
pub fn costStoreFn(kernel: KernelId, span_len: usize, context: ?*anyopaque) f64 {
    const ctx_ptr = context orelse return @floatFromInt(span_len);
    const ctx: *const CostStoreCtx = @ptrCast(@alignCast(ctx_ptr));

    if (kernel >= ctx.registry.entries.len) return @floatFromInt(span_len);
    const entry = ctx.registry.entries[kernel];

    // 1. Measured μs via CostStore. findByLabel is a coarse (kernel_name, label, bs)
    //    lookup that ignores shape — works for warm-ready measurements.
    if (ctx.store.findByLabel(entry.name, "", ctx.bs)) |cost_entry| {
        return @as(f64, @floatCast(cost_entry.time_us));
    }

    // 2a. Theoretical via cost_registry fn-ptr NAME lookup
    //     (formula string = "cost_gemm_mnk" etc.).
    if (ctx.fallback_registry) |reg| {
        if (entry.contract.resources.flops_formula) |formula| {
            if (reg.lookup(formula)) |fn_ptr| return fn_ptr(ctx.fallback_dims);
        }
    }

    // 2b. Smell #5 resolution: if formula is a math expression ("2*m*n*k")
    //     and caller provided an expr_ctx with named axes, parse + evaluate
    //     via formula_expr DSL. This makes the human-readable strings in
    //     kernel JSONs LIVE cost functions instead of documentation.
    if (ctx.expr_ctx) |eval_ctx| {
        if (entry.contract.resources.flops_formula) |formula| {
            const arena = ctx.expr_arena orelse std.heap.page_allocator;
            if (formula_expr.parse(arena, formula)) |parsed| {
                var f = parsed;
                defer f.deinit();
                if (formula_expr.eval(&f, eval_ctx)) |result| {
                    switch (result) {
                        .int => |v| return @floatFromInt(v),
                        .boolean => {}, // fall through
                    }
                } else |_| {}
            } else |_| {}
        }
    }

    // 3. Ultimate fallback.
    return @floatFromInt(span_len);
}

// ============================================================================
// Tests
// ============================================================================

test "costStoreFn: measured entry returns time_us" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();

    var store = try coststore_mod.CostStore.init(a);
    defer store.deinit();

    // Seed a synthetic measurement for "gemm" at bs=1.
    try store.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = .{},
            .label = "",
            .bs = 1,
        },
        .time_us = 123.4,
        .source = .native_metal,
    });

    const ctx = CostStoreCtx{
        .registry = &registry,
        .store = &store,
        .backend = "metal-m1max",
        .bs = 1,
    };

    // Find "gemm" kid
    const gemm_kid: KernelId = blk: {
        for (registry.entries, 0..) |e, i| {
            if (std.mem.eql(u8, e.name, "gemm")) break :blk @intCast(i);
        }
        unreachable;
    };

    const cost = costStoreFn(gemm_kid, 1, @ptrCast(@constCast(&ctx)));
    try std.testing.expectApproxEqAbs(@as(f64, 123.4), cost, 0.01);
}

test "costStoreFn: no measurement + no formula fallback → span_len" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var store = try coststore_mod.CostStore.init(a);
    defer store.deinit();

    const ctx = CostStoreCtx{
        .registry = &registry,
        .store = &store,
        .backend = "metal-m1max",
        .bs = 1,
    };
    const gemm_kid: KernelId = blk: {
        for (registry.entries, 0..) |e, i| {
            if (std.mem.eql(u8, e.name, "gemm")) break :blk @intCast(i);
        }
        unreachable;
    };
    const cost = costStoreFn(gemm_kid, 3, @ptrCast(@constCast(&ctx)));
    try std.testing.expectEqual(@as(f64, 3.0), cost);
}

test "costStoreFn: smell #5 — math-expression formula '2*m*n*k' evaluated via formula_expr" {
    const a = std.testing.allocator;

    // Synthetic contract with math-expression flops_formula.
    const contract = @import("../kernel_contract.zig").KernelContract{
        .name = "synth_gemm_math_formula",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y[m,n] = X[m,k] * W[k,n]" },
        .resources = .{ .flops_formula = "2*m*n*k" }, // math expr, not fn-ptr name
    };
    const entries = [_]registry_mod.Entry{.{
        .name = "synth_gemm_math_formula",
        .source_path = "",
        .math_type = .contraction,
        .signature = "C",
        .platforms = .{},
        .has_metal_impl = false,
        .has_cuda_impl = false,
        .has_cpu_impl = false,
        .fuse_count = 0,
        .roles = .{},
        .schema_version = "1.0",
        .content_hash = 0,
        .contract = contract,
    }};
    const reg = registry_mod.Registry{ .allocator = a, .entries = @constCast(&entries) };

    var store = try coststore_mod.CostStore.init(a);
    defer store.deinit();

    const axes = [_]formula_expr.AxisBinding{
        .{ .name = "m", .value = 4 },
        .{ .name = "n", .value = 8 },
        .{ .name = "k", .value = 16 },
    };
    const ctx = CostStoreCtx{
        .registry = &reg,
        .store = &store,
        .backend = "metal-m1max",
        .bs = 1,
        .expr_ctx = .{ .axes = &axes },
    };
    const cost = costStoreFn(0, 1, @ptrCast(@constCast(&ctx)));
    // 2*m*n*k = 2*4*8*16 = 1024
    try std.testing.expectEqual(@as(f64, 1024.0), cost);
}

test "costStoreFn: CostStore miss + formula hit → formula result" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var store = try coststore_mod.CostStore.init(a);
    defer store.deinit();

    // Synthetic registry-indexed "gemm"-like entry with known formula.
    const contract = @import("../kernel_contract.zig").KernelContract{
        .name = "synth_gemm_with_formula",
        .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y=X@W" },
        .resources = .{ .flops_formula = "cost_gemm_mnk" },
    };
    const entries = [_]registry_mod.Entry{.{
        .name = "synth_gemm_with_formula",
        .source_path = "",
        .math_type = .contraction,
        .signature = "C",
        .platforms = .{},
        .has_metal_impl = false,
        .has_cuda_impl = false,
        .has_cpu_impl = false,
        .fuse_count = 0,
        .roles = .{},
        .schema_version = "1.0",
        .content_hash = 0,
        .contract = contract,
    }};
    const synth_registry = registry_mod.Registry{ .allocator = a, .entries = @constCast(&entries) };

    const ctx = CostStoreCtx{
        .registry = &synth_registry,
        .store = &store,
        .backend = "metal-m1max",
        .bs = 1,
        .fallback_registry = &cost_registry_mod.default_registry,
        .fallback_dims = .{ .values = &[_]u32{ 4, 8, 16 } },
    };
    const cost = costStoreFn(0, 1, @ptrCast(@constCast(&ctx)));
    // cost_gemm_mnk = 2*M*N*K = 2*4*8*16 = 1024
    try std.testing.expectEqual(@as(f64, 1024.0), cost);
}
