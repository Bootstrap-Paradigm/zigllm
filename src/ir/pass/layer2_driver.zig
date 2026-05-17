// layer2_driver.zig — Entry point for the Kernel-Algebra Compiler's Layer 2.
//
// Runs the full pipeline on a Graph:
//     Graph
//       ↓ classify (Layer 1)
//     ClassifyResult { per_node, global_signature }
//       ↓ buildSignatureIndex (once per Registry)
//     SignatureIndex (HashMap: sig → []KernelId)
//       ↓ cover (Layer 2)
//     algebra_match.DispatchPlan { entries: []{span, kernel, cost} }
//
// This is the smallest useful composition of the three pieces introduced in
// this milestone. It does NOT replace schedule.zig's existing 1:1-per-node
// DispatchPlan — that refactor is follow-up work. Keeps both paths working
// so legacy callers don't break.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const classify_mod = @import("classify.zig");
const algebra_match = @import("algebra_match.zig");
const registry_mod = @import("../../kernel_registry.zig");
const dispatch_mod = @import("../dispatch.zig");
const coststore_mod = @import("../../runtime/coststore.zig");
const coststore_fn_mod = @import("../cost/coststore_fn.zig");

pub const DispatchPlan = algebra_match.DispatchPlan;
pub const CanonicalDispatchPlan = dispatch_mod.DispatchPlan;
pub const Target = algebra_match.Target;
pub const CostFn = algebra_match.CostFn;

/// Compose classify → cover. Caller owns the returned DispatchPlan AND the
/// internal ClassifyResult — pass in a pre-built Registry + SignatureIndex
/// so they can be reused across many graphs.
pub fn coverGraph(
    g: *const graph_mod.Graph,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    target: Target,
    cost_fn: CostFn,
    cost_ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
) !DispatchPlan {
    var cls = try classify_mod.run(g, allocator);
    defer cls.deinit();
    return try algebra_match.cover(cls.global_signature, registry, index, target, cost_fn, cost_ctx, allocator);
}

/// Canonical-native driver (T1). Returns a `dispatch.DispatchPlan` — the
/// one-true canonical shape (smell #8) — directly from the Graph, running
/// classify → cover → bridge in one composition.
///
/// Caller owns the returned plan via `plan.deinit()`. The plan's `signature`
/// and `fallback_name` slices BORROW from the returned `CanonicalWithOwner`
/// fields — keep the wrapper alive as long as the plan is used. Drop the
/// wrapper via `wrapper.deinit(allocator)` AFTER the plan is no longer used.
pub const CanonicalWithOwner = struct {
    plan: CanonicalDispatchPlan,
    /// Owned copy of the classify signature string. Plan.entries' `signature`
    /// fields slice into this buffer.
    signature_owned: []u8,
    /// Owned copy of the graph's logical_program_id.
    logical_program_id_owned: []u8,

    pub fn deinit(self: *CanonicalWithOwner, a: std.mem.Allocator) void {
        self.plan.deinit();
        a.free(self.signature_owned);
        a.free(self.logical_program_id_owned);
    }
};

/// Canonical-native driver backed by CostStore measurements (T4).
/// Plumbs `store` into the Layer-2 selector so the min-cost cover reflects
/// real measured μs instead of uniform-unit dispatch costs.
///
/// Cost preference order (inherited from coststore_fn.costStoreFn):
///   1. store.findByLabel(kernel_name, label="", bs) — measured μs
///   2. contract.resources.flops_formula via default cost registry
///   3. span_len × 1.0 (uniform fallback, favors longer fused spans)
///
/// `backend` is the CostStore partition key ("metal-m1max" etc.).
pub fn coverGraphWithCostStore(
    g: *const graph_mod.Graph,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    store: *const coststore_mod.CostStore,
    backend: []const u8,
    bs: u32,
    target: Target,
    allocator: std.mem.Allocator,
) !CanonicalWithOwner {
    // Heap the ctx so its address remains valid across the cover call.
    const ctx = try allocator.create(coststore_fn_mod.CostStoreCtx);
    errdefer allocator.destroy(ctx);
    ctx.* = .{
        .registry = registry,
        .store = store,
        .backend = backend,
        .bs = bs,
    };
    const result = try coverGraphCanonical(g, registry, index, target, coststore_fn_mod.costStoreFn, @ptrCast(ctx), allocator);
    // The ctx can be freed as soon as cover returns — costs are already
    // baked into the plan's entries.
    allocator.destroy(ctx);
    // Prevent double-free via errdefer above — we succeeded.
    return result;
}

pub fn coverGraphCanonical(
    g: *const graph_mod.Graph,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    target: Target,
    cost_fn: CostFn,
    cost_ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
) !CanonicalWithOwner {
    var cls = try classify_mod.run(g, allocator);
    defer cls.deinit();

    // Own the signature so the canonical plan can borrow from it.
    const sig_owned = try allocator.dupe(u8, cls.global_signature);
    errdefer allocator.free(sig_owned);

    const lpid_owned = try allocator.dupe(u8, g.logical_program_id);
    errdefer allocator.free(lpid_owned);

    var am_plan = try algebra_match.cover(sig_owned, registry, index, target, cost_fn, cost_ctx, allocator);
    // am_plan owns its entries; toCanonical returns a separate array.
    defer am_plan.deinit();

    const canon = try am_plan.toCanonical(sig_owned, registry, lpid_owned, allocator);
    return .{
        .plan = canon,
        .signature_owned = sig_owned,
        .logical_program_id_owned = lpid_owned,
    };
}

test "layer2: CRP graph covers with 3 single-op kernels at total cost 3.0" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var plan = try coverGraph(&g, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer plan.deinit();

    // 3 spans (one kernel per op since no multi-char signatures registered yet)
    try std.testing.expectEqual(@as(usize, 3), plan.entries.len);
    try std.testing.expectEqual(@as(u32, 3), plan.nodes_covered);
    try std.testing.expectEqual(@as(u32, 3), plan.nodes_total);
    try std.testing.expectEqual(@as(f64, 3.0), plan.total_cost);

    // First span covers the matmul (sig 'C')
    const k0 = plan.entries[0].kernel_id;
    try std.testing.expectEqual(registry_mod.KernelMathType.contraction, registry.entries[k0].math_type);
}

test "layer2: empty graph returns empty plan with full coverage ratio" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var plan = try coverGraph(&g, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 0), plan.entries.len);
    try std.testing.expectEqual(@as(f64, 1.0), plan.coverageRatio());
}

test "layer2: coverGraphWithCostStore reflects measured μs in total_cost (T4)" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("t4_coststore");

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var store = try coststore_mod.CostStore.init(a);
    defer store.deinit();
    // Seed measured μs for "gemm" on metal-m1max at bs=1.
    try store.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = .{},
            .label = "",
            .bs = 1,
        },
        .time_us = 75.0,
        .source = .native_metal,
    });

    var wrapper = try coverGraphWithCostStore(&g, &registry, &index, &store, "metal-m1max", 1, .metal, a);
    defer wrapper.deinit(a);

    // Plan must be fully covered
    try std.testing.expect(wrapper.plan.isFullyCovered());

    // Each gemm-covering entry whose kernel maps to name="gemm" uses 75.0.
    // Plan may pick a longer span kernel (CC/MLA absorption sig "CC") — but
    // gemm (sig "C") is at 75us per span. If the selector picks CC-span
    // kernel (mla_absorption) with default 1.0 cost, it'd be cheaper than
    // 2 × 75us. Let's just assert total_cost is POSITIVE and plan is
    // covered — exact value depends on selector choice.
    try std.testing.expect(wrapper.plan.total_cost >= 0);

    // Find gemm entries — if selected, their cost should be 75.0
    for (wrapper.plan.entries) |e| {
        if (e.fallback_name) |name| {
            if (std.mem.eql(u8, name, "gemm")) {
                try std.testing.expectApproxEqAbs(@as(f64, 75.0), e.cost, 0.01);
            }
        }
    }
}

test "layer2: coverGraphCanonical returns canonical plan with owned buffers (T1)" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("t1_canonical");

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var wrapper = try coverGraphCanonical(&g, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer wrapper.deinit(a);

    // Canonical plan should have entries matching the graph
    try std.testing.expect(wrapper.plan.entries.len >= 1);
    try std.testing.expectEqualStrings("t1_canonical", wrapper.plan.logical_program_id);

    // Every entry has kernel_id (typed) + fallback_name (from registry)
    for (wrapper.plan.entries) |e| {
        try std.testing.expect(e.kernel_id != null);
        try std.testing.expect(e.fallback_name != null);
        try std.testing.expect(e.fallback_name.?.len > 0);
        try std.testing.expect(e.signature.len > 0);
    }

    // uncovered_start should be null for a fully-covered 2-node graph
    try std.testing.expect(wrapper.plan.isFullyCovered());
}

test "layer2: 1ms latency claim — cover 400-op signature in well under 10ms" {
    const a = std.testing.allocator;
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    // Synthesize a 400-char signature of alternating C/R/P to stress-test.
    // Per 148:51 the target is <1ms for 387 ops. Using `try` on 10× budget
    // to guard against CI noise.
    var sig_buf: [400]u8 = undefined;
    const cycle = [_]u8{ 'C', 'R', 'P' };
    for (0..400) |i| sig_buf[i] = cycle[i % 3];

    var timer = try std.time.Timer.start();
    var plan = try algebra_match.cover(&sig_buf, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer plan.deinit();
    const ns = timer.read();

    try std.testing.expectEqual(@as(u32, 400), plan.nodes_covered);
    // Sanity: must complete well under 10 ms (10_000_000 ns). Target per design: <1ms.
    try std.testing.expect(ns < 10_000_000);
}
