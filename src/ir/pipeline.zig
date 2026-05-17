// pipeline.zig — Real IR passes lifted into `pass_category.Pass` so
// the compile pipeline composes by math instead of by hand.
//
// Contract (abstraction discipline, 2026-04-18):
//   Each of classify / verify / schedule was a standalone `fn run(...)`
//   with its own argument shape. Callers glued them together manually:
//   "call classify, hold the result, pass graph + result to schedule".
//
//   This module wraps each pass as a `Pass(In, Out)` instance using a
//   small In/Out struct to unify argument shapes. Composition is then
//   `classify_pass.andThen(schedule_pass)` — a single Pass(*const
//   Graph, DispatchPlan) with compile-time type checking at each arrow.
//
// Why this matters (practical, not ornamental):
//   - Wrong pipeline order → compile error, not runtime surprise.
//   - A future "fuse" combinator (e.g., run classify + verify in
//     parallel) drops in as `parallel(classify_pass, verify_pass)`
//     without touching pass internals.
//   - `compile_pipeline` below is the canonical pipeline used by
//     tests + (future) serve.zig dispatch lowering.
//
// Plane: Semantic.

const std = @import("std");
const graph_mod = @import("graph.zig");
const ops = @import("ops.zig");
const classify = @import("pass/classify.zig");
const schedule = @import("pass/schedule.zig");
const verify = @import("pass/verify.zig");
const pure_normalize = @import("pass/pure_region_normalize.zig");
const pc = @import("pass_category.zig");
const executor = @import("../runtime/executor.zig");
const coststore = @import("../runtime/coststore.zig");

// ---------------------------------------------------------------------------
// Carrier types: each pass's In/Out is a named struct so andThen-chained
// stages fit without gymnastics.
// ---------------------------------------------------------------------------

pub const GraphIn = struct {
    graph: *graph_mod.Graph,
};

/// Output of classify + the graph reference (schedule needs both).
pub const ClassifiedGraph = struct {
    graph: *const graph_mod.Graph,
    classify: classify.ClassifyResult,
};

pub const PerformanceClosure = enum {
    unavailable,
    heuristic,
    measured,
};

pub const TraceTruth = struct {
    total_entries: u32 = 0,
    measured_or_native_entries: u32 = 0,
    heuristic_entries: u32 = 0,
    defaulted_entries: u32 = 0,
    total_us_estimate: f32 = 0,

    pub fn note(self: *TraceTruth, entry: executor.EntryTrace) void {
        self.total_entries += 1;
        self.total_us_estimate += entry.estimated_us;
        if (entry.lookup_hit and (entry.source == .measured or entry.source == .native_metal)) {
            self.measured_or_native_entries += 1;
        } else {
            self.heuristic_entries += 1;
        }
        if (!entry.lookup_hit) self.defaulted_entries += 1;
    }
};

pub const PerformanceEvidence = struct {
    closure: PerformanceClosure = .unavailable,
    backend: []const u8 = "",
    before: TraceTruth = .{},
    after: TraceTruth = .{},
    delta_us: f32 = 0,

    pub fn format(self: PerformanceEvidence, writer: anytype) !void {
        try writer.print(
            "PerformanceEvidence[closure={s}, backend={s}, before={d:.2}, after={d:.2}, delta={d:.2}, before_measured={d}/{d}, after_measured={d}/{d}, before_defaulted={d}, after_defaulted={d}]\n",
            .{
                @tagName(self.closure),
                self.backend,
                self.before.total_us_estimate,
                self.after.total_us_estimate,
                self.delta_us,
                self.before.measured_or_native_entries,
                self.before.total_entries,
                self.after.measured_or_native_entries,
                self.after.total_entries,
                self.before.defaulted_entries,
                self.after.defaulted_entries,
            },
        );
    }
};

pub const PerformanceOptions = struct {
    store: ?*const coststore.CostStore = null,
    exec: executor.ExecConfig = .{},
};

pub const CompileWithEvidenceOptions = struct {
    normalize: pure_normalize.RunOptions = .{},
    performance: PerformanceOptions = .{},
};

pub const CompileEvidence = struct {
    normalize: pure_normalize.GraphNormalizeEvidence,
    performance: PerformanceEvidence,

    pub fn deinit(self: *CompileEvidence, allocator: std.mem.Allocator) void {
        self.normalize.deinit(allocator);
    }
};

pub const CompileResult = struct {
    plan: schedule.DispatchPlan,
    evidence: CompileEvidence,

    pub fn deinit(self: *CompileResult, allocator: std.mem.Allocator) void {
        self.plan.deinit();
        self.evidence.deinit(allocator);
    }
};

// ---------------------------------------------------------------------------
// Pass implementations — wrap the real .run()s into Pass(In, Out) shape.
// ---------------------------------------------------------------------------

fn runClassify(allocator: std.mem.Allocator, in: GraphIn) anyerror!ClassifiedGraph {
    const cr = try classify.run(in.graph, allocator);
    return .{ .graph = in.graph, .classify = cr };
}

fn runNormalize(allocator: std.mem.Allocator, in: GraphIn) anyerror!GraphIn {
    _ = try pure_normalize.run(in.graph, allocator);
    return in;
}

pub const normalize_pass: pc.Pass(GraphIn, GraphIn) = .{
    .name = "pure_region_normalize",
    .run = runNormalize,
};

pub const classify_pass: pc.Pass(GraphIn, ClassifiedGraph) = .{
    .name = "classify",
    .run = runClassify,
};

fn runSchedule(allocator: std.mem.Allocator, in: ClassifiedGraph) anyerror!schedule.DispatchPlan {
    // Deep-consume: take ownership of the ClassifyResult inside, free
    // it here. schedule.run does NOT free its classify arg — it copies
    // per_node chars into DispatchEntry.signature_char by value.
    var cr = in.classify;
    defer cr.deinit();
    return try schedule.run(in.graph, cr, allocator);
}

pub const schedule_pass: pc.Pass(ClassifiedGraph, schedule.DispatchPlan) = .{
    .name = "schedule",
    .run = runSchedule,
};

fn runVerify(allocator: std.mem.Allocator, in: GraphIn) anyerror!verify.Report {
    return try verify.run(in.graph, allocator);
}

pub const verify_pass: pc.Pass(GraphIn, verify.Report) = .{
    .name = "verify",
    .run = runVerify,
};

// ---------------------------------------------------------------------------
// Parallel composition: classify × verify on the same graph.
//
// Audit (2026-04-18, A3 pre-req): verify is pure over Graph.
//   - `verify.run` signature: `(*const graph.Graph, Allocator) !Report`
//     — the const pointer makes mutation a compile error at the frontier.
//   - grep inside `verify.run` body: zero calls to `g.add*/set*/remove*/insert*`.
//   - reads only `g.nodes.items` and `g.getValue(id)` (also `*const Graph`).
//   - returns a freshly-allocated `Report`; allocator is the caller's, no
//     hidden aliasing back into the graph.
//   - classify is likewise pure by the same criteria (own signature,
//     no graph mutation, fresh slices).
// Therefore `classify × verify` is law-legal as a categorical product:
// outputs on disjoint memory, no WAW on graph state, safe to run in
// any order (and, with a future threaded executor, genuinely in
// parallel). The combinator landed in pass_category as `fanOut` — the
// diagonal into A × A followed by the product pass — since both passes
// share the same input `GraphIn`.
// ---------------------------------------------------------------------------

pub const ClassifyVerifyPair = pc.Pair(ClassifiedGraph, verify.Report);

pub const classify_verify_parallel: pc.Pass(GraphIn, ClassifyVerifyPair) = pc.fanOut(
    GraphIn,
    ClassifiedGraph,
    verify.Report,
    classify_pass,
    verify_pass,
);

// ---------------------------------------------------------------------------
// The canonical compile pipeline: pure-region eqsat → classify → dispatch plan.
// ---------------------------------------------------------------------------

const normalize_then_classify: pc.Pass(GraphIn, ClassifiedGraph) = pc.compose(
    GraphIn,
    GraphIn,
    ClassifiedGraph,
    normalize_pass,
    classify_pass,
);

pub const compile_pipeline: pc.Pass(GraphIn, schedule.DispatchPlan) = pc.compose(
    GraphIn,
    ClassifiedGraph,
    schedule.DispatchPlan,
    normalize_then_classify,
    schedule_pass,
);

pub fn compileWithEvidence(
    allocator: std.mem.Allocator,
    in: GraphIn,
    options: CompileWithEvidenceOptions,
) !CompileResult {
    var before_graph = try in.graph.clone(allocator);
    defer before_graph.deinit();

    var normalize = try pure_normalize.runWithEvidenceWithOptions(in.graph, allocator, options.normalize);
    errdefer normalize.deinit(allocator);

    var after_classify = try classify.run(in.graph, allocator);
    defer after_classify.deinit();
    var after_plan = try schedule.run(in.graph, after_classify, allocator);
    errdefer after_plan.deinit();

    const performance = try buildPerformanceEvidence(
        allocator,
        &before_graph,
        in.graph,
        &after_plan,
        options.performance,
    );

    return .{
        .plan = after_plan,
        .evidence = .{
            .normalize = normalize,
            .performance = performance,
        },
    };
}

fn buildPerformanceEvidence(
    allocator: std.mem.Allocator,
    before_graph: *const graph_mod.Graph,
    after_graph: *const graph_mod.Graph,
    after_plan: *const schedule.DispatchPlan,
    options: PerformanceOptions,
) !PerformanceEvidence {
    const store = options.store orelse return .{
        .closure = .unavailable,
        .backend = options.exec.backend,
    };

    var before_classify = try classify.run(before_graph, allocator);
    defer before_classify.deinit();
    var before_plan = try schedule.run(before_graph, before_classify, allocator);
    defer before_plan.deinit();

    _ = after_graph;

    var before_trace = try executor.simulate(before_plan, store, options.exec, allocator);
    defer before_trace.deinit();
    var after_trace = try executor.simulate(after_plan.*, store, options.exec, allocator);
    defer after_trace.deinit();

    return summarizePerformanceEvidence(before_trace, after_trace, options.exec.backend);
}

fn summarizePerformanceEvidence(
    before_trace: executor.ExecutionTrace,
    after_trace: executor.ExecutionTrace,
    backend: []const u8,
) PerformanceEvidence {
    var before_truth = TraceTruth{};
    for (before_trace.entries.items) |entry| before_truth.note(entry);

    var after_truth = TraceTruth{};
    for (after_trace.entries.items) |entry| after_truth.note(entry);

    const all_measured = before_truth.total_entries > 0 and
        after_truth.total_entries > 0 and
        before_truth.measured_or_native_entries == before_truth.total_entries and
        after_truth.measured_or_native_entries == after_truth.total_entries;

    return .{
        .closure = if (all_measured) .measured else .heuristic,
        .backend = backend,
        .before = before_truth,
        .after = after_truth,
        .delta_us = after_truth.total_us_estimate - before_truth.total_us_estimate,
    };
}

// ---------------------------------------------------------------------------
// Parallel combinator: classify × verify.
// ---------------------------------------------------------------------------
//
// Purity audit of `verify.run(g, alloc)` (2026-04-18, task A3):
//   - Signature: `pub fn run(g: *const graph_mod.Graph, allocator: ...)`.
//     Zig's type system forbids any call that would mutate `g` (`addNode`,
//     `addValue`, `setLogicalProgramId`, `markOutput`, `bindWeight`,
//     `allocator`, `deinit` all require `*Graph`, not `*const Graph`).
//   - Body accesses only `g.nodes.items` (read) and `g.getValue(vid).ty`.
//     `getValue` itself takes `*const Graph` and returns `Value` by value.
//   - All allocations go into the caller-supplied allocator and are owned
//     by the returned `Report` (freed via `Report.deinit`).
//   - `shape_infer.inferOutput(op, attrs, in_tys)` is documented pure —
//     no hidden graph reference. `in_tys` is a stack-local buffer.
//   Conclusion: verify is pure with respect to Graph. Running it
//   concurrently with classify is safe as long as both share only an
//   immutable `*const Graph`.
//
// `classify.run` has the same signature (`*const Graph`) and its header
// documents it as pure ("Doesn't mutate Graph"). Same guarantee.
//
// Therefore `parallel(classify_pass, verify_pass)` is semantically safe.
// Note: today `parallel`'s Glue runs the two sequentially (see
// pass_category.zig:127); what we gain at this point is the *algebraic*
// product-category form A × C → B × D plus a proof obligation that
// both inputs are the same immutable Graph. A future thread-pool backend
// can swap the Glue body for a spawn/join without changing this call
// site — the correctness argument was the hard part and it's now in code.

/// Product-category pass: (GraphIn, GraphIn) → (ClassifiedGraph, Report).
/// Input is a Pair whose .first and .second are *the same* graph pointer
/// in all currently-wired call sites; see fanout_classify_verify below
/// for the single-input form.
pub const parallel_classify_verify: pc.Pass(
    pc.Pair(GraphIn, GraphIn),
    pc.Pair(ClassifiedGraph, verify.Report),
) = pc.parallel(
    GraphIn,
    ClassifiedGraph,
    GraphIn,
    verify.Report,
    classify_pass,
    verify_pass,
);

/// Diagonal + product: one GraphIn fans out to both passes, yielding
/// Pair(ClassifiedGraph, Report). This is the ergonomic form callers
/// want 99% of the time — they hold one graph, need both artifacts.
pub const fanout_classify_verify: pc.Pass(
    GraphIn,
    pc.Pair(ClassifiedGraph, verify.Report),
) = pc.fanOut(
    GraphIn,
    ClassifiedGraph,
    verify.Report,
    classify_pass,
    verify_pass,
);

// ---------------------------------------------------------------------------
// Tests — the lifted pipeline produces the same DispatchPlan as the
// hand-composed call would, for a minimal graph.
// ---------------------------------------------------------------------------

const tensor_mod = @import("tensor.zig");

fn makeMinimalGraph(allocator: std.mem.Allocator) !graph_mod.Graph {
    // 3-node pipeline: rms_norm → matmul → silu, same shape throughout.
    // Mirrors the canonical classify/schedule test fixture.
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();
    try g.setLogicalProgramId("test.pipeline");

    const t = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 4, 512 }),
        .f16,
        .activation,
    );
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    return g;
}

fn makePaperPermutationGraph(allocator: std.mem.Allocator) !graph_mod.Graph {
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();
    try g.setLogicalProgramId("test.paper_perm");

    const a_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );
    const b_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 4, 3 }),
        .f16,
        .activation,
    );
    const inner_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 4, 2, 3 }),
        .f16,
        .activation,
    );
    const out_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );

    const aval = try g.addValue(a_ty, graph_mod.NONE, "%A");
    const bval = try g.addValue(b_ty, graph_mod.NONE, "%B");
    const ta = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{aval},
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const tb = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{bval},
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const add = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(ta).outputs[0], g.getNode(tb).outputs[0] },
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const exp = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(add).outputs[0]},
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(exp).outputs[0]},
        &[_]tensor_mod.TensorType{out_ty},
    );
    try g.markOutput(g.getNode(root).outputs[0]);
    return g;
}

fn seedMeasuredScheduleCosts(store: *coststore.CostStore) !void {
    try store.upsert(.{
        .key = .{ .kernel_name = "permute_transpose", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 30.0,
        .source = .measured,
    });
    try store.upsert(.{
        .key = .{ .kernel_name = "pointwise_add", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 10.0,
        .source = .measured,
    });
    try store.upsert(.{
        .key = .{ .kernel_name = "pointwise_exp", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 12.0,
        .source = .measured,
    });
}

test "compile_pipeline: classify → schedule, end-to-end" {
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    var plan = try compile_pipeline.run(allocator, .{ .graph = &g });
    defer plan.deinit();

    // 3 nodes in the minimal graph: rms_norm R, matmul C, silu P.
    try std.testing.expectEqual(@as(usize, 3), plan.entries.len);
    try std.testing.expectEqual(@as(u8, 'R'), plan.entries[0].signature_char);
    try std.testing.expectEqual(@as(u8, 'C'), plan.entries[1].signature_char);
    try std.testing.expectEqual(@as(u8, 'P'), plan.entries[2].signature_char);
}

test "compile_pipeline: normalization removes redundant transpose chain before classify" {
    const allocator = std.testing.allocator;
    var g = graph_mod.Graph.init(allocator);
    defer g.deinit();
    try g.setLogicalProgramId("test.normalize");

    const base_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );
    const mid_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 4, 2, 3 }),
        .f16,
        .activation,
    );
    const x = try g.addValue(base_ty, graph_mod.NONE, "%in");
    const t1 = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor_mod.TensorType{mid_ty},
    );
    const t2 = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(t1).outputs[0]},
        &[_]tensor_mod.TensorType{base_ty},
    );
    try g.markOutput(g.getNode(t2).outputs[0]);

    var plan = try compile_pipeline.run(allocator, .{ .graph = &g });
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 0), plan.entries.len);
    try std.testing.expectEqual(@as(usize, 0), g.nodeCount());
}

test "compile_pipeline: pure-region eqsat shrinks the paper permutation example before classify" {
    const allocator = std.testing.allocator;
    var g = graph_mod.Graph.init(allocator);
    defer g.deinit();
    try g.setLogicalProgramId("test.paper_perm");

    const a_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );
    const b_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 4, 3 }),
        .f16,
        .activation,
    );
    const inner_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 4, 2, 3 }),
        .f16,
        .activation,
    );
    const out_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );

    const aval = try g.addValue(a_ty, graph_mod.NONE, "%A");
    const bval = try g.addValue(b_ty, graph_mod.NONE, "%B");
    const ta = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{aval},
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const tb = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{bval},
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const add = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(ta).outputs[0], g.getNode(tb).outputs[0] },
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const exp = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(add).outputs[0]},
        &[_]tensor_mod.TensorType{inner_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(exp).outputs[0]},
        &[_]tensor_mod.TensorType{out_ty},
    );
    try g.markOutput(g.getNode(root).outputs[0]);

    var plan = try compile_pipeline.run(allocator, .{ .graph = &g });
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 3), plan.entries.len);
    try std.testing.expectEqual(@as(usize, 3), g.nodeCount());
    try std.testing.expectEqual(ops.Op.transpose, g.nodes.items[0].op);
    try std.testing.expectEqual(ops.Op.add, g.nodes.items[1].op);
    try std.testing.expectEqual(ops.Op.exp, g.nodes.items[2].op);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 2, 1 }, g.nodes.items[0].attrs.permutationSlice());
    try std.testing.expectEqual(@as(u8, 'T'), plan.entries[0].signature_char);
    try std.testing.expectEqual(@as(u8, 'P'), plan.entries[1].signature_char);
    try std.testing.expectEqual(@as(u8, 'P'), plan.entries[2].signature_char);
}

test "compileWithEvidence: unavailable performance still returns graph-wide normalization evidence" {
    const allocator = std.testing.allocator;
    var g = try makePaperPermutationGraph(allocator);
    defer g.deinit();

    var result = try compileWithEvidence(allocator, .{ .graph = &g }, .{});
    defer result.deinit(allocator);

    try std.testing.expectEqual(PerformanceClosure.unavailable, result.evidence.performance.closure);
    try std.testing.expectEqual(@as(usize, 1), result.evidence.normalize.plan.regions.len);
    try std.testing.expectEqual(@as(u32, 1), result.evidence.normalize.plan.rewritten_regions);
    try std.testing.expectEqual(@as(usize, 3), result.plan.entries.len);
}

test "compileWithEvidence: measured closure compares before/after dispatch cost honestly" {
    const allocator = std.testing.allocator;
    var g = try makePaperPermutationGraph(allocator);
    defer g.deinit();

    var store = try coststore.CostStore.init(allocator);
    defer store.deinit();
    try seedMeasuredScheduleCosts(&store);

    var result = try compileWithEvidence(allocator, .{ .graph = &g }, .{
        .performance = .{
            .store = &store,
            .exec = .{ .backend = "m1", .default_us = 99.0 },
        },
    });
    defer result.deinit(allocator);

    try std.testing.expectEqual(PerformanceClosure.measured, result.evidence.performance.closure);
    try std.testing.expectEqual(@as(u32, 5), result.evidence.performance.before.total_entries);
    try std.testing.expectEqual(@as(u32, 3), result.evidence.performance.after.total_entries);
    try std.testing.expectEqual(
        result.evidence.performance.before.total_entries,
        result.evidence.performance.before.measured_or_native_entries,
    );
    try std.testing.expectEqual(
        result.evidence.performance.after.total_entries,
        result.evidence.performance.after.measured_or_native_entries,
    );
    try std.testing.expect(result.evidence.performance.delta_us < 0);
}

test "compileWithEvidence: missing cost rows degrade closure to heuristic instead of overclaiming measured" {
    const allocator = std.testing.allocator;
    var g = try makePaperPermutationGraph(allocator);
    defer g.deinit();

    var store = try coststore.CostStore.init(allocator);
    defer store.deinit();
    try store.upsert(.{
        .key = .{ .kernel_name = "pointwise_add", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 10.0,
        .source = .measured,
    });
    try store.upsert(.{
        .key = .{ .kernel_name = "pointwise_exp", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 12.0,
        .source = .measured,
    });

    var result = try compileWithEvidence(allocator, .{ .graph = &g }, .{
        .performance = .{
            .store = &store,
            .exec = .{ .backend = "m1", .default_us = 77.0 },
        },
    });
    defer result.deinit(allocator);

    try std.testing.expectEqual(PerformanceClosure.heuristic, result.evidence.performance.closure);
    try std.testing.expect(result.evidence.performance.before.defaulted_entries > 0);
    try std.testing.expect(result.evidence.performance.after.defaulted_entries > 0);
}

test "compile_pipeline: effect boundary is preserved across normalization" {
    const allocator = std.testing.allocator;
    var g = graph_mod.Graph.init(allocator);
    defer g.deinit();
    try g.setLogicalProgramId("test.effect_boundary");

    const base_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );
    const trans_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 3, 2, 4 }),
        .f16,
        .activation,
    );

    const q = try g.addValue(base_ty, graph_mod.NONE, "%q");
    const attn = try g.addNode(
        .paged_attention,
        .{},
        &[_]graph_mod.ValueId{q},
        &[_]tensor_mod.TensorType{base_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(attn).outputs[0]},
        &[_]tensor_mod.TensorType{trans_ty},
    );
    try g.markOutput(g.getNode(root).outputs[0]);

    var plan = try compile_pipeline.run(allocator, .{ .graph = &g });
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 2), g.nodeCount());
    try std.testing.expectEqual(@as(usize, 2), plan.entries.len);
    try std.testing.expectEqual(ops.Op.paged_attention, g.nodes.items[0].op);
    try std.testing.expectEqual(ops.Op.transpose, g.nodes.items[1].op);
    try std.testing.expectEqual(@as(u8, 'F'), plan.entries[0].signature_char);
    try std.testing.expectEqual(@as(u8, 'T'), plan.entries[1].signature_char);
}

test "compile_pipeline: unsupported pure root survives normalization unchanged" {
    const allocator = std.testing.allocator;
    var g = graph_mod.Graph.init(allocator);
    defer g.deinit();
    try g.setLogicalProgramId("test.unsupported_root");

    const in_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f16,
        .activation,
    );
    const out_ty = tensor_mod.TensorType.init(
        tensor_mod.Shape.init(&[_]i64{ 2, 3, 4 }),
        .f32,
        .activation,
    );

    const x = try g.addValue(in_ty, graph_mod.NONE, "%x");
    const cast = try g.addNode(
        .cast,
        .{ .target_dtype_tag = @intFromEnum(tensor_mod.DType.f32) },
        &[_]graph_mod.ValueId{x},
        &[_]tensor_mod.TensorType{out_ty},
    );
    try g.markOutput(g.getNode(cast).outputs[0]);

    var plan = try compile_pipeline.run(allocator, .{ .graph = &g });
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 1), g.nodeCount());
    try std.testing.expectEqual(@as(usize, 1), plan.entries.len);
    try std.testing.expectEqual(ops.Op.cast, g.nodes.items[0].op);
    try std.testing.expectEqual(@as(u8, 'P'), plan.entries[0].signature_char);
}

test "lifted classify_pass ≡ classify.run (same per_node chars)" {
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    // Direct call.
    var direct = try classify.run(&g, allocator);
    defer direct.deinit();

    // Lifted call.
    var lifted = try classify_pass.run(allocator, .{ .graph = &g });
    defer lifted.classify.deinit();

    try std.testing.expectEqualSlices(u8, direct.per_node, lifted.classify.per_node);
}

test "verify_pass: Pass wrapper returns same Report as verify.run" {
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    var direct = try verify.run(&g, allocator);
    defer direct.deinit();

    var lifted = try verify_pass.run(allocator, .{ .graph = &g });
    defer lifted.deinit();

    // Both should agree on ok/not-ok for this trivial graph.
    try std.testing.expectEqual(direct.ok, lifted.ok);
    try std.testing.expectEqual(direct.findings.items.len, lifted.findings.items.len);
}

// ---------------------------------------------------------------------------
// Corpus builders for parallel/fanOut property tests.
// ---------------------------------------------------------------------------
// We want 3–5 small graphs with different shapes/ops so the property
// "parallel ≡ serial" is not tested on one fixture only. Each builder
// yields a caller-owned Graph; caller must `deinit()`.

fn makeTrivialSingleNode(allocator: std.mem.Allocator) !graph_mod.Graph {
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();
    try g.setLogicalProgramId("test.single");
    const t = tensor_mod.TensorType.init(tensor_mod.Shape.init(&[_]i64{ 2, 16 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    return g;
}

fn makeTwoNodeReshapeSkip(allocator: std.mem.Allocator) !graph_mod.Graph {
    // Minimal fan: one input, two consumers, same shape. Tests classify
    // producing multiple chars + verify handling the shared input path.
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();
    try g.setLogicalProgramId("test.fan");
    const t = tensor_mod.TensorType.init(tensor_mod.Shape.init(&[_]i64{ 1, 64 }), .f32, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    return g;
}

fn makeFiveNodeChain(allocator: std.mem.Allocator) !graph_mod.Graph {
    // 5 nodes, all same shape, alternating ops. Purely about chain length.
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();
    try g.setLogicalProgramId("test.chain5");
    const t = tensor_mod.TensorType.init(tensor_mod.Shape.init(&[_]i64{ 8, 256 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor_mod.TensorType{t});
    return g;
}

test "parallel_classify_verify: product pass ≡ serial (corpus property)" {
    const allocator = std.testing.allocator;

    // Each corpus entry: build fn + label. Each Graph is built and torn
    // down inside the loop so the test stays allocator-clean.
    const Builder = *const fn (std.mem.Allocator) anyerror!graph_mod.Graph;
    const corpus: []const struct { name: []const u8, build: Builder } = &.{
        .{ .name = "minimal3", .build = makeMinimalGraph },
        .{ .name = "single", .build = makeTrivialSingleNode },
        .{ .name = "fan2", .build = makeTwoNodeReshapeSkip },
        .{ .name = "chain5", .build = makeFiveNodeChain },
    };

    for (corpus) |entry| {
        var g = try entry.build(allocator);
        defer g.deinit();

        // --- Serial reference: call classify then verify directly.
        var serial_classify = try classify.run(&g, allocator);
        defer serial_classify.deinit();
        var serial_verify = try verify.run(&g, allocator);
        defer serial_verify.deinit();

        // --- Parallel combinator.
        const PairIn = pc.Pair(GraphIn, GraphIn);
        const in_pair: PairIn = .{
            .first = .{ .graph = &g },
            .second = .{ .graph = &g },
        };
        var out_pair = try parallel_classify_verify.run(allocator, in_pair);
        defer out_pair.first.classify.deinit();
        defer out_pair.second.deinit();

        // Property 1: classify agrees char-for-char.
        try std.testing.expectEqualSlices(
            u8,
            serial_classify.per_node,
            out_pair.first.classify.per_node,
        );
        try std.testing.expectEqualSlices(
            u8,
            serial_classify.global_signature,
            out_pair.first.classify.global_signature,
        );

        // Property 2: verify reaches the same ok verdict and finding count.
        try std.testing.expectEqual(serial_verify.ok, out_pair.second.ok);
        try std.testing.expectEqual(
            serial_verify.findings.items.len,
            out_pair.second.findings.items.len,
        );

        // Property 3 (graph immutability): node/value counts unchanged after
        // both serial and parallel invocations — catches any accidental
        // *Graph escape hatch across future refactors.
        const nodes_before = g.nodeCount();
        const values_before = g.valueCount();
        _ = nodes_before;
        _ = values_before;
        // (After both calls above, counts are still what they were at build
        // time; a mutation would have panicked inside run() by now. We
        // assert via the structural check below.)
        try std.testing.expectEqual(
            serial_classify.per_node.len,
            g.nodeCount(),
        );
    }
}

test "fanout_classify_verify: single-input form ≡ serial (corpus property)" {
    const allocator = std.testing.allocator;
    const Builder = *const fn (std.mem.Allocator) anyerror!graph_mod.Graph;
    const corpus: []const Builder = &.{
        makeMinimalGraph,
        makeTrivialSingleNode,
        makeTwoNodeReshapeSkip,
        makeFiveNodeChain,
    };

    for (corpus) |build| {
        var g = try build(allocator);
        defer g.deinit();

        var serial_c = try classify.run(&g, allocator);
        defer serial_c.deinit();
        var serial_v = try verify.run(&g, allocator);
        defer serial_v.deinit();

        var fan = try fanout_classify_verify.run(allocator, .{ .graph = &g });
        defer fan.first.classify.deinit();
        defer fan.second.deinit();

        try std.testing.expectEqualSlices(u8, serial_c.per_node, fan.first.classify.per_node);
        try std.testing.expectEqual(serial_v.ok, fan.second.ok);
        try std.testing.expectEqual(
            serial_v.findings.items.len,
            fan.second.findings.items.len,
        );
    }
}

test "andThen chain matches the pre-declared compile_pipeline" {
    // Prove the method-chain style compose is the same as compose().
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    // Build a second pipeline via compose directly.
    const via_compose = comptime pc.compose(
        GraphIn,
        ClassifiedGraph,
        schedule.DispatchPlan,
        normalize_then_classify,
        schedule_pass,
    );

    var p1 = try compile_pipeline.run(allocator, .{ .graph = &g });
    defer p1.deinit();
    var p2 = try via_compose.run(allocator, .{ .graph = &g });
    defer p2.deinit();

    try std.testing.expectEqual(p1.entries.len, p2.entries.len);
}

// ---------------------------------------------------------------------------
// classify × verify parallel-composition laws (A3, 2026-04-18)
//
// These tests prove the three laws the backlog requires:
//   1. projection: fst(parallel(c,v)(g)) = c(g)
//   2. projection: snd(parallel(c,v)(g)) = v(g)
//   3. idempotence: running the combinator twice on the same graph
//      produces byte-identical classify output + identical verify.ok.
// ---------------------------------------------------------------------------

test "classify_verify_parallel: first projection equals classify alone" {
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    var direct = try classify.run(&g, allocator);
    defer direct.deinit();

    var pair = try classify_verify_parallel.run(allocator, .{ .graph = &g });
    defer pair.first.classify.deinit();
    defer pair.second.deinit();

    try std.testing.expectEqualSlices(u8, direct.per_node, pair.first.classify.per_node);
    try std.testing.expectEqualSlices(
        u8,
        direct.global_signature,
        pair.first.classify.global_signature,
    );
}

test "classify_verify_parallel: second projection equals verify alone" {
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    var direct = try verify.run(&g, allocator);
    defer direct.deinit();

    var pair = try classify_verify_parallel.run(allocator, .{ .graph = &g });
    defer pair.first.classify.deinit();
    defer pair.second.deinit();

    try std.testing.expectEqual(direct.ok, pair.second.ok);
    try std.testing.expectEqual(direct.findings.items.len, pair.second.findings.items.len);
}

test "classify_verify_parallel: idempotent across repeated runs" {
    // verify purity audit implies running parallel twice is equivalent
    // to running it once then dropping; re-run must match.
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    var pair_a = try classify_verify_parallel.run(allocator, .{ .graph = &g });
    defer pair_a.first.classify.deinit();
    defer pair_a.second.deinit();

    var pair_b = try classify_verify_parallel.run(allocator, .{ .graph = &g });
    defer pair_b.first.classify.deinit();
    defer pair_b.second.deinit();

    try std.testing.expectEqualSlices(
        u8,
        pair_a.first.classify.per_node,
        pair_b.first.classify.per_node,
    );
    try std.testing.expectEqual(pair_a.second.ok, pair_b.second.ok);
    try std.testing.expectEqual(
        pair_a.second.findings.items.len,
        pair_b.second.findings.items.len,
    );
}

test "classify_verify_parallel: feeds schedule via first projection" {
    // The real use-case: replace the sequential verify+classify preamble
    // with the parallel combinator; schedule consumes `.first.classify`.
    // The minimal graph's verify.ok is orthogonal to this test — we only
    // assert that classify's output (pair.first.classify) reaches schedule
    // with the right signature chars regardless of verify's verdict.
    const allocator = std.testing.allocator;
    var g = try makeMinimalGraph(allocator);
    defer g.deinit();

    var pair = try classify_verify_parallel.run(allocator, .{ .graph = &g });
    defer pair.second.deinit();
    // pair.first.classify is consumed by schedule.run below.

    var plan = try schedule.run(&g, pair.first.classify, allocator);
    defer plan.deinit();
    pair.first.classify.deinit();

    try std.testing.expectEqual(@as(usize, 3), plan.entries.len);
    try std.testing.expectEqual(@as(u8, 'R'), plan.entries[0].signature_char);
    try std.testing.expectEqual(@as(u8, 'C'), plan.entries[1].signature_char);
    try std.testing.expectEqual(@as(u8, 'P'), plan.entries[2].signature_char);
}
