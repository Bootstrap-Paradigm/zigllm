// pure_region_eqsat.zig — bounded equality saturation for pure permutation-heavy regions.
//
// This is the live-path upgrade from the earlier pass-soup normalizer:
// we now build a small expression region, saturate an equivalence space with
// permutation rewrites, and extract the cheapest legal form under a simple
// materialization-aware cost model.
//
// Deliberately still out of scope:
//   - crossing effectful / rollback / external-state boundaries
//   - reassociation / commutativity that needs a numerical envelope
//   - whole-graph eqsat over general SSA DAGs

const std = @import("std");
const graph_mod = @import("../graph.zig");
const ops = @import("../ops.zig");
const permutation = @import("../permutation.zig");
const shape_infer = @import("../shape_infer.zig");
const tensor = @import("../tensor.zig");

const ExprId = u32;
const ClassId = u32;
const ENodeId = u32;
const INVALID_CLASS: ClassId = std.math.maxInt(u32);

pub const RunOptions = struct {
    max_region_nodes: usize = 24,
    max_iterations: usize = 8,
    max_enodes: usize = 512,
};

pub const BoundaryReason = enum {
    input,
    shared_value,
    multi_output,
    effect_boundary,
    unsupported_op,
};

pub const Boundary = struct {
    value_id: graph_mod.ValueId,
    producer_op: ?ops.Op = null,
    reason: BoundaryReason,
    ty: tensor.TensorType,
};

pub const PlanStatus = enum {
    unsupported_root,
    unchanged,
    rewritten,
    truncated,
};

pub const RegionPlan = struct {
    root_value: graph_mod.ValueId,
    root_op: ?ops.Op,
    status: PlanStatus,
    supported_nodes: u32,
    region_nodes: []graph_mod.NodeId,
    boundaries: []Boundary,
    before_cost: f64,
    after_cost: f64,
    transpose_before: u32,
    transpose_after: u32,
    eclass_count: u32,
    enode_count: u32,
    iterations: u32,
    original_expr: []const u8,
    extracted_expr: []const u8,

    pub fn deinit(self: *RegionPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.region_nodes);
        allocator.free(self.boundaries);
        allocator.free(self.original_expr);
        allocator.free(self.extracted_expr);
    }

    pub fn format(self: RegionPlan, writer: anytype) !void {
        try writer.print(
            "PureRegionPlan[root=%{d}, op={s}, status={s}, supported={d}, boundaries={d}, before={d:.2}, after={d:.2}, t_before={d}, t_after={d}, eclasses={d}, enodes={d}, iterations={d}]\n",
            .{
                self.root_value,
                if (self.root_op) |op| op.name() else "none",
                @tagName(self.status),
                self.region_nodes.len,
                self.boundaries.len,
                self.before_cost,
                self.after_cost,
                self.transpose_before,
                self.transpose_after,
                self.eclass_count,
                self.enode_count,
                self.iterations,
            },
        );
        try writer.print("  before: {s}\n", .{self.original_expr});
        try writer.print("  after:  {s}\n", .{self.extracted_expr});
        if (self.boundaries.len == 0) return;
        try writer.writeAll("  boundaries:\n");
        for (self.boundaries) |boundary| {
            try writer.print(
                "    - value=%{d} reason={s} producer={s} ty={f}\n",
                .{
                    boundary.value_id,
                    @tagName(boundary.reason),
                    if (boundary.producer_op) |op| op.name() else "none",
                    boundary.ty,
                },
            );
        }
    }
};

pub const AuditIssue = enum {
    root_value_mismatch,
    root_op_mismatch,
    status_mismatch,
    supported_nodes_mismatch,
    region_nodes_mismatch,
    boundaries_mismatch,
    before_cost_mismatch,
    after_cost_mismatch,
    transpose_before_mismatch,
    transpose_after_mismatch,
    eclass_count_mismatch,
    enode_count_mismatch,
    iterations_mismatch,
    original_expr_mismatch,
    extracted_expr_mismatch,
    cost_monotonicity_violation,
    active_count_invariant_violation,
};

pub const PlanValidation = struct {
    root_value: graph_mod.ValueId,
    findings: []AuditIssue,

    pub fn ok(self: PlanValidation) bool {
        return self.findings.len == 0;
    }

    pub fn deinit(self: *PlanValidation, allocator: std.mem.Allocator) void {
        allocator.free(self.findings);
    }

    pub fn format(self: PlanValidation, writer: anytype) !void {
        try writer.print(
            "PureRegionValidation[root=%{d}, ok={}, findings={d}]\n",
            .{ self.root_value, self.ok(), self.findings.len },
        );
        for (self.findings) |finding| {
            try writer.print("  - {s}\n", .{@tagName(finding)});
        }
    }
};

pub const PlanAudit = struct {
    plan: RegionPlan,
    validation: PlanValidation,

    pub fn ok(self: PlanAudit) bool {
        return self.validation.ok();
    }

    pub fn deinit(self: *PlanAudit, allocator: std.mem.Allocator) void {
        self.plan.deinit(allocator);
        self.validation.deinit(allocator);
    }

    pub fn format(self: PlanAudit, writer: anytype) !void {
        try self.plan.format(writer);
        try self.validation.format(writer);
    }
};

pub const BoundarySummary = struct {
    input: u32 = 0,
    shared_value: u32 = 0,
    multi_output: u32 = 0,
    effect_boundary: u32 = 0,
    unsupported_op: u32 = 0,

    pub fn note(self: *BoundarySummary, reason: BoundaryReason) void {
        switch (reason) {
            .input => self.input += 1,
            .shared_value => self.shared_value += 1,
            .multi_output => self.multi_output += 1,
            .effect_boundary => self.effect_boundary += 1,
            .unsupported_op => self.unsupported_op += 1,
        }
    }

    pub fn total(self: BoundarySummary) u32 {
        return self.input +
            self.shared_value +
            self.multi_output +
            self.effect_boundary +
            self.unsupported_op;
    }
};

pub const GraphNormalizePlan = struct {
    regions: []RegionPlan,
    total_supported_nodes: u32,
    covered_supported_nodes: u32,
    rewritten_regions: u32,
    unchanged_regions: u32,
    truncated_regions: u32,
    unsupported_regions: u32,
    total_cost_before: f64,
    total_cost_after: f64,
    total_transpose_before: u32,
    total_transpose_after: u32,
    boundaries: BoundarySummary,

    pub fn deinit(self: *GraphNormalizePlan, allocator: std.mem.Allocator) void {
        for (self.regions) |*region| region.deinit(allocator);
        allocator.free(self.regions);
    }

    pub fn format(self: GraphNormalizePlan, writer: anytype) !void {
        try writer.print(
            "GraphNormalizePlan[regions={d}, supported={d}/{d}, rewritten={d}, unchanged={d}, truncated={d}, unsupported={d}, before={d:.2}, after={d:.2}, t_before={d}, t_after={d}, boundaries={d}]\n",
            .{
                self.regions.len,
                self.covered_supported_nodes,
                self.total_supported_nodes,
                self.rewritten_regions,
                self.unchanged_regions,
                self.truncated_regions,
                self.unsupported_regions,
                self.total_cost_before,
                self.total_cost_after,
                self.total_transpose_before,
                self.total_transpose_after,
                self.boundaries.total(),
            },
        );
    }
};

pub const GraphNormalizeEvidence = struct {
    plan: GraphNormalizePlan,
    report: NormalizeReport,

    pub fn deinit(self: *GraphNormalizeEvidence, allocator: std.mem.Allocator) void {
        self.plan.deinit(allocator);
    }

    pub fn format(self: GraphNormalizeEvidence, writer: anytype) !void {
        try self.plan.format(writer);
        try writer.print(
            "  live-report: optimized={d} truncated={d} rewrites={d} extracted_before={d:.2} extracted_after={d:.2}\n",
            .{
                self.report.optimized_regions,
                self.report.truncated_regions,
                self.report.total(),
                self.report.extracted_cost_before,
                self.report.extracted_cost_after,
            },
        );
    }
};

pub const NormalizeReport = struct {
    optimized_regions: u32 = 0,
    truncated_regions: u32 = 0,
    removed_identity_transpose: u32 = 0,
    folded_transpose_chain: u32 = 0,
    removed_same_shape_reshape: u32 = 0,
    pushed_unary_transpose: u32 = 0,
    hoisted_binary_transpose: u32 = 0,
    introduced_inverse_transpose: u32 = 0,
    rewrite_applications: u32 = 0,
    extracted_cost_before: f64 = 0,
    extracted_cost_after: f64 = 0,

    pub fn total(self: NormalizeReport) u32 {
        return self.removed_identity_transpose +
            self.folded_transpose_chain +
            self.removed_same_shape_reshape +
            self.pushed_unary_transpose +
            self.hoisted_binary_transpose +
            self.introduced_inverse_transpose;
    }
};

pub fn run(g: *graph_mod.Graph, allocator: std.mem.Allocator) !NormalizeReport {
    return runWithOptions(g, allocator, .{});
}

pub fn planGraph(
    g: *const graph_mod.Graph,
    allocator: std.mem.Allocator,
) !GraphNormalizePlan {
    return planGraphWithOptions(g, allocator, .{});
}

pub fn runWithEvidence(
    g: *graph_mod.Graph,
    allocator: std.mem.Allocator,
) !GraphNormalizeEvidence {
    return runWithEvidenceWithOptions(g, allocator, .{});
}

pub fn planValue(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    allocator: std.mem.Allocator,
) !RegionPlan {
    return planValueWithOptions(g, root_value, allocator, .{});
}

pub fn auditValue(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    allocator: std.mem.Allocator,
) !PlanAudit {
    return auditValueWithOptions(g, root_value, allocator, .{});
}

pub fn auditValueWithOptions(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    allocator: std.mem.Allocator,
    options: RunOptions,
) !PlanAudit {
    var plan = try planValueWithOptions(g, root_value, allocator, options);
    errdefer plan.deinit(allocator);

    var validation = try validatePlanWithOptions(g, root_value, &plan, allocator, options);
    errdefer validation.deinit(allocator);

    return .{
        .plan = plan,
        .validation = validation,
    };
}

pub fn planValueWithOptions(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    allocator: std.mem.Allocator,
    options: RunOptions,
) !RegionPlan {
    const use_count = try computeUseCount(g, allocator);
    defer allocator.free(use_count);

    const root = g.getValue(root_value);
    const root_op: ?ops.Op = if (root.producer == graph_mod.NONE) null else g.getNode(root.producer).op;

    var region = try RegionBuilder.init(g, use_count, options, allocator);
    defer region.deinit();

    const root_expr = try region.build(root_value, true);
    const original_expr = try renderRegionExpr(g, &region, root_expr, allocator);
    errdefer allocator.free(original_expr);
    const transpose_before = countRegionTransposes(&region, root_expr);
    const region_nodes = try region.takeOwnedRegionNodes(allocator);
    errdefer allocator.free(region_nodes);

    const boundaries = try region.takeOwnedBoundaries(allocator);
    errdefer allocator.free(boundaries);

    if (root.producer == graph_mod.NONE or root_op == null or !supportsRegionNode(g.getNode(root.producer))) {
        const extracted_expr = try allocator.dupe(u8, original_expr);
        return .{
            .root_value = root_value,
            .root_op = root_op,
            .status = .unsupported_root,
            .supported_nodes = @intCast(region.supported_nodes),
            .region_nodes = region_nodes,
            .boundaries = boundaries,
            .before_cost = 0,
            .after_cost = 0,
            .transpose_before = transpose_before,
            .transpose_after = transpose_before,
            .eclass_count = 0,
            .enode_count = 0,
            .iterations = 0,
            .original_expr = original_expr,
            .extracted_expr = extracted_expr,
        };
    }

    if (region.supported_nodes > options.max_region_nodes) {
        const extracted_expr = try allocator.dupe(u8, original_expr);
        const before_cost = simpleRegionCost(&region, root_expr);
        return .{
            .root_value = root_value,
            .root_op = root_op,
            .status = .truncated,
            .supported_nodes = @intCast(region.supported_nodes),
            .region_nodes = region_nodes,
            .boundaries = boundaries,
            .before_cost = before_cost,
            .after_cost = before_cost,
            .transpose_before = transpose_before,
            .transpose_after = transpose_before,
            .eclass_count = 0,
            .enode_count = 0,
            .iterations = 0,
            .original_expr = original_expr,
            .extracted_expr = extracted_expr,
        };
    }

    var egraph = try EGraph.init(allocator, &region, options);
    defer egraph.deinit();

    const root_class = try egraph.addExpr(root_expr);
    const before_cost = egraph.exprCost(root_expr);
    var scratch_report = NormalizeReport{};
    const iterations = try egraph.saturate(&scratch_report);

    const extraction = try egraph.extract(root_class);
    defer allocator.free(extraction.best_enodes);

    const extracted_expr = try renderBestExpr(g, &egraph, root_class, extraction.best_enodes, allocator);
    const transpose_after = try countBestTransposes(&egraph, root_class, extraction.best_enodes, allocator);
    return .{
        .root_value = root_value,
        .root_op = root_op,
        .status = if (extraction.cost + 0.001 < before_cost) .rewritten else .unchanged,
        .supported_nodes = @intCast(region.supported_nodes),
        .region_nodes = region_nodes,
        .boundaries = boundaries,
        .before_cost = before_cost,
        .after_cost = extraction.cost,
        .transpose_before = transpose_before,
        .transpose_after = transpose_after,
        .eclass_count = egraph.activeClassCount(),
        .enode_count = @intCast(egraph.enodes.items.len),
        .iterations = iterations,
        .original_expr = original_expr,
        .extracted_expr = extracted_expr,
    };
}

pub fn validatePlan(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    plan: *const RegionPlan,
    allocator: std.mem.Allocator,
) !PlanValidation {
    return validatePlanWithOptions(g, root_value, plan, allocator, .{});
}

pub fn validatePlanWithOptions(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    plan: *const RegionPlan,
    allocator: std.mem.Allocator,
    options: RunOptions,
) !PlanValidation {
    var findings = std.ArrayList(AuditIssue){};
    errdefer findings.deinit(allocator);

    if (plan.root_value != root_value) {
        try findings.append(allocator, .root_value_mismatch);
    }

    const root = g.getValue(root_value);
    const root_op: ?ops.Op = if (root.producer == graph_mod.NONE) null else g.getNode(root.producer).op;
    if (plan.root_op != root_op) {
        try findings.append(allocator, .root_op_mismatch);
    }

    const use_count = try computeUseCount(g, allocator);
    defer allocator.free(use_count);

    var region = try RegionBuilder.init(g, use_count, options, allocator);
    defer region.deinit();

    const root_expr = try region.build(root_value, true);
    const expected_original_expr = try renderRegionExpr(g, &region, root_expr, allocator);
    defer allocator.free(expected_original_expr);
    const expected_region_nodes = try region.takeOwnedRegionNodes(allocator);
    defer allocator.free(expected_region_nodes);
    const expected_boundaries = try region.takeOwnedBoundaries(allocator);
    defer allocator.free(expected_boundaries);
    const expected_transpose_before = countRegionTransposes(&region, root_expr);

    if (plan.supported_nodes != @as(u32, @intCast(region.supported_nodes))) {
        try findings.append(allocator, .supported_nodes_mismatch);
    }
    if (!sameNodeIds(plan.region_nodes, expected_region_nodes)) {
        try findings.append(allocator, .region_nodes_mismatch);
    }
    if (plan.transpose_before != expected_transpose_before) {
        try findings.append(allocator, .transpose_before_mismatch);
    }
    if (!std.mem.eql(u8, plan.original_expr, expected_original_expr)) {
        try findings.append(allocator, .original_expr_mismatch);
    }
    if (!sameBoundaries(plan.boundaries, expected_boundaries)) {
        try findings.append(allocator, .boundaries_mismatch);
    }

    if (root.producer == graph_mod.NONE or root_op == null or !supportsRegionNode(g.getNode(root.producer))) {
        try expectStatusAndFlatCounts(
            &findings,
            allocator,
            plan,
            .unsupported_root,
            0,
            expected_transpose_before,
            expected_original_expr,
        );
        return .{
            .root_value = root_value,
            .findings = try findings.toOwnedSlice(allocator),
        };
    }

    if (region.supported_nodes > options.max_region_nodes) {
        const expected_cost = simpleRegionCost(&region, root_expr);
        if (plan.status != .truncated) try findings.append(allocator, .status_mismatch);
        if (!approxEq(plan.before_cost, expected_cost)) try findings.append(allocator, .before_cost_mismatch);
        if (!approxEq(plan.after_cost, expected_cost)) try findings.append(allocator, .after_cost_mismatch);
        try expectFlatExtraction(
            &findings,
            allocator,
            plan,
            expected_transpose_before,
            expected_original_expr,
        );
        return .{
            .root_value = root_value,
            .findings = try findings.toOwnedSlice(allocator),
        };
    }

    var egraph = try EGraph.init(allocator, &region, options);
    defer egraph.deinit();

    const root_class = try egraph.addExpr(root_expr);
    const expected_before_cost = egraph.exprCost(root_expr);
    var scratch_report = NormalizeReport{};
    const expected_iterations = try egraph.saturate(&scratch_report);

    const extraction = try egraph.extract(root_class);
    defer allocator.free(extraction.best_enodes);

    const expected_extracted_expr = try renderBestExpr(g, &egraph, root_class, extraction.best_enodes, allocator);
    defer allocator.free(expected_extracted_expr);
    const expected_transpose_after = try countBestTransposes(&egraph, root_class, extraction.best_enodes, allocator);
    const expected_status: PlanStatus = if (extraction.cost + 0.001 < expected_before_cost) .rewritten else .unchanged;
    const expected_eclass_count = egraph.activeClassCount();
    const expected_enode_count: u32 = @intCast(egraph.enodes.items.len);

    if (plan.status != expected_status) try findings.append(allocator, .status_mismatch);
    if (!approxEq(plan.before_cost, expected_before_cost)) try findings.append(allocator, .before_cost_mismatch);
    if (!approxEq(plan.after_cost, extraction.cost)) try findings.append(allocator, .after_cost_mismatch);
    if (plan.transpose_after != expected_transpose_after) try findings.append(allocator, .transpose_after_mismatch);
    if (plan.eclass_count != expected_eclass_count) try findings.append(allocator, .eclass_count_mismatch);
    if (plan.enode_count != expected_enode_count) try findings.append(allocator, .enode_count_mismatch);
    if (plan.iterations != expected_iterations) try findings.append(allocator, .iterations_mismatch);
    if (!std.mem.eql(u8, plan.extracted_expr, expected_extracted_expr)) {
        try findings.append(allocator, .extracted_expr_mismatch);
    }
    if (plan.after_cost > plan.before_cost + 0.001) {
        try findings.append(allocator, .cost_monotonicity_violation);
    }
    if (plan.eclass_count == 0 or plan.enode_count < plan.eclass_count) {
        try findings.append(allocator, .active_count_invariant_violation);
    }

    return .{
        .root_value = root_value,
        .findings = try findings.toOwnedSlice(allocator),
    };
}

pub fn runWithOptions(
    g: *graph_mod.Graph,
    allocator: std.mem.Allocator,
    options: RunOptions,
) !NormalizeReport {
    var builder = try Builder.init(g, allocator, options);
    defer builder.deinit();
    errdefer builder.new_graph.deinit();

    if (g.logical_program_id.len > 0) {
        try builder.new_graph.setLogicalProgramId(g.logical_program_id);
    }

    if (g.outputs.items.len > 0) {
        for (g.outputs.items) |oid| {
            const new_vid = try builder.lowerValue(oid);
            try builder.new_graph.markOutput(new_vid);
        }
    } else {
        for (g.nodes.items) |node| {
            for (node.outputs) |oid| _ = try builder.lowerValue(oid);
        }
    }

    var old = g.*;
    g.* = builder.new_graph;
    old.deinit();
    return builder.report;
}

pub fn planGraphWithOptions(
    g: *const graph_mod.Graph,
    allocator: std.mem.Allocator,
    options: RunOptions,
) !GraphNormalizePlan {
    var regions = std.ArrayList(RegionPlan){};
    errdefer {
        for (regions.items) |*region| region.deinit(allocator);
        regions.deinit(allocator);
    }
    var visited_values = std.AutoHashMap(graph_mod.ValueId, u8).init(allocator);
    defer visited_values.deinit();
    var planned_roots = std.AutoHashMap(graph_mod.ValueId, u8).init(allocator);
    defer planned_roots.deinit();
    var covered_nodes = std.AutoHashMap(graph_mod.NodeId, u8).init(allocator);
    defer covered_nodes.deinit();

    if (g.outputs.items.len > 0) {
        for (g.outputs.items) |root| {
            try collectGraphRegionPlans(
                g,
                root,
                allocator,
                options,
                &visited_values,
                &planned_roots,
                &covered_nodes,
                &regions,
            );
        }
    } else {
        for (g.nodes.items) |node| {
            for (node.outputs) |root| {
                try collectGraphRegionPlans(
                    g,
                    root,
                    allocator,
                    options,
                    &visited_values,
                    &planned_roots,
                    &covered_nodes,
                    &regions,
                );
            }
        }
    }

    const total_supported_nodes = try countReachableSupportedNodes(g, allocator);
    var plan = GraphNormalizePlan{
        .regions = try regions.toOwnedSlice(allocator),
        .total_supported_nodes = total_supported_nodes,
        .covered_supported_nodes = @intCast(covered_nodes.count()),
        .rewritten_regions = 0,
        .unchanged_regions = 0,
        .truncated_regions = 0,
        .unsupported_regions = 0,
        .total_cost_before = 0,
        .total_cost_after = 0,
        .total_transpose_before = 0,
        .total_transpose_after = 0,
        .boundaries = .{},
    };
    for (plan.regions) |region| {
        switch (region.status) {
            .rewritten => plan.rewritten_regions += 1,
            .unchanged => plan.unchanged_regions += 1,
            .truncated => plan.truncated_regions += 1,
            .unsupported_root => plan.unsupported_regions += 1,
        }
        plan.total_cost_before += region.before_cost;
        plan.total_cost_after += region.after_cost;
        plan.total_transpose_before += region.transpose_before;
        plan.total_transpose_after += region.transpose_after;
        for (region.boundaries) |boundary| plan.boundaries.note(boundary.reason);
    }
    return plan;
}

pub fn runWithEvidenceWithOptions(
    g: *graph_mod.Graph,
    allocator: std.mem.Allocator,
    options: RunOptions,
) !GraphNormalizeEvidence {
    var before = try g.clone(allocator);
    defer before.deinit();

    var plan = try planGraphWithOptions(&before, allocator, options);
    errdefer plan.deinit(allocator);

    const report = try runWithOptions(g, allocator, options);
    return .{
        .plan = plan,
        .report = report,
    };
}

const Builder = struct {
    old_graph: *const graph_mod.Graph,
    temp_allocator: std.mem.Allocator,
    new_graph: graph_mod.Graph,
    value_map: std.AutoHashMap(graph_mod.ValueId, graph_mod.ValueId),
    use_count: []u32,
    report: NormalizeReport = .{},
    options: RunOptions,

    fn init(
        old_graph: *const graph_mod.Graph,
        allocator: std.mem.Allocator,
        options: RunOptions,
    ) !Builder {
        const use_count = try computeUseCount(old_graph, allocator);
        return .{
            .old_graph = old_graph,
            .temp_allocator = allocator,
            .new_graph = graph_mod.Graph.init(allocator),
            .value_map = std.AutoHashMap(graph_mod.ValueId, graph_mod.ValueId).init(allocator),
            .use_count = use_count,
            .options = options,
        };
    }

    fn deinit(self: *Builder) void {
        self.value_map.deinit();
        self.temp_allocator.free(self.use_count);
    }

    fn lowerValue(self: *Builder, old_vid: graph_mod.ValueId) anyerror!graph_mod.ValueId {
        if (self.value_map.get(old_vid)) |mapped| return mapped;

        const old_value = self.old_graph.getValue(old_vid);
        if (old_value.producer == graph_mod.NONE) {
            const new_vid = try self.copyBaseValue(old_vid);
            try self.value_map.put(old_vid, new_vid);
            return new_vid;
        }

        const producer = self.old_graph.getNode(old_value.producer);
        if (producer.outputs.len == 1) {
            if (try self.lowerViaEqsat(old_vid)) |mapped| {
                try self.value_map.put(old_vid, mapped);
                return mapped;
            }
        }

        try self.copyNode(producer);
        return self.value_map.get(old_vid).?;
    }

    fn lowerViaEqsat(self: *Builder, old_vid: graph_mod.ValueId) anyerror!?graph_mod.ValueId {
        const old_value = self.old_graph.getValue(old_vid);
        if (old_value.producer == graph_mod.NONE) return null;

        const root_node = self.old_graph.getNode(old_value.producer);
        if (!supportsRegionNode(root_node)) return null;

        var region = try RegionBuilder.init(
            self.old_graph,
            self.use_count,
            self.options,
            self.new_graph.allocator(),
        );
        defer region.deinit();

        const root_expr = try region.build(old_vid, true);
        if (region.supported_nodes == 0) return null;
        if (region.supported_nodes > self.options.max_region_nodes) {
            self.report.truncated_regions += 1;
            return null;
        }

        var egraph = try EGraph.init(self.new_graph.allocator(), &region, self.options);
        defer egraph.deinit();

        const root_class = try egraph.addExpr(root_expr);
        const before_cost = egraph.exprCost(root_expr);
        _ = try egraph.saturate(&self.report);

        const extraction = try egraph.extract(root_class);
        defer self.new_graph.allocator().free(extraction.best_enodes);

        self.report.extracted_cost_before += before_cost;
        self.report.extracted_cost_after += extraction.cost;
        if (extraction.cost + 0.001 < before_cost) {
            self.report.optimized_regions += 1;
        }

        return try self.rebuildExtracted(&egraph, root_class, extraction.best_enodes);
    }

    fn rebuildExtracted(
        self: *Builder,
        egraph: *const EGraph,
        root_class: ClassId,
        best_enodes: []const ?ENodeId,
    ) anyerror!graph_mod.ValueId {
        var memo = std.AutoHashMap(ClassId, graph_mod.ValueId).init(self.new_graph.allocator());
        defer memo.deinit();
        var visiting = std.AutoHashMap(ClassId, u8).init(self.new_graph.allocator());
        defer visiting.deinit();
        return try self.rebuildBestClass(
            egraph,
            egraph.find(root_class),
            best_enodes,
            &memo,
            &visiting,
        );
    }

    fn rebuildBestClass(
        self: *Builder,
        egraph: *const EGraph,
        class_id: ClassId,
        best_enodes: []const ?ENodeId,
        memo: *std.AutoHashMap(ClassId, graph_mod.ValueId),
        visiting: *std.AutoHashMap(ClassId, u8),
    ) anyerror!graph_mod.ValueId {
        if (memo.get(class_id)) |mapped| return mapped;
        if (visiting.contains(class_id)) return error.CyclicExtraction;
        try visiting.put(class_id, 1);
        defer _ = visiting.remove(class_id);

        const enode_id = best_enodes[class_id] orelse return error.MissingExtraction;
        const enode = egraph.enodes.items[@intCast(enode_id)];
        const mapped = switch (enode.key.tag) {
            .leaf => try self.lowerValue(enode.key.leaf),
            .transpose => blk: {
                const child = try self.rebuildBestClass(
                    egraph,
                    egraph.find(enode.key.a),
                    best_enodes,
                    memo,
                    visiting,
                );
                break :blk try self.emitTranspose(child, keyPermutation(enode.key), enode.ty);
            },
            .reshape => blk: {
                const child = try self.rebuildBestClass(
                    egraph,
                    egraph.find(enode.key.a),
                    best_enodes,
                    memo,
                    visiting,
                );
                const child_ty = self.new_graph.getValue(child).ty;
                if (child_ty.shape.eql(enode.ty.shape)) break :blk child;

                var attrs = ops.OpAttrs{};
                attrs.reshape_rank = enode.key.reshape_rank;
                @memcpy(
                    attrs.reshape_dims[0..enode.key.reshape_rank],
                    enode.key.reshape_dims[0..enode.key.reshape_rank],
                );
                const nid = try self.new_graph.addNode(
                    .reshape,
                    attrs,
                    &[_]graph_mod.ValueId{child},
                    &[_]tensor.TensorType{enode.ty},
                );
                break :blk self.new_graph.getNode(nid).outputs[0];
            },
            .unary => blk: {
                const child = try self.rebuildBestClass(
                    egraph,
                    egraph.find(enode.key.a),
                    best_enodes,
                    memo,
                    visiting,
                );
                const nid = try self.new_graph.addNode(
                    keyOp(enode.key),
                    .{},
                    &[_]graph_mod.ValueId{child},
                    &[_]tensor.TensorType{enode.ty},
                );
                break :blk self.new_graph.getNode(nid).outputs[0];
            },
            .binary => blk: {
                const lhs = try self.rebuildBestClass(
                    egraph,
                    egraph.find(enode.key.a),
                    best_enodes,
                    memo,
                    visiting,
                );
                const rhs = try self.rebuildBestClass(
                    egraph,
                    egraph.find(enode.key.b),
                    best_enodes,
                    memo,
                    visiting,
                );
                const nid = try self.new_graph.addNode(
                    keyOp(enode.key),
                    .{},
                    &[_]graph_mod.ValueId{ lhs, rhs },
                    &[_]tensor.TensorType{enode.ty},
                );
                break :blk self.new_graph.getNode(nid).outputs[0];
            },
        };
        try memo.put(class_id, mapped);
        return mapped;
    }

    fn emitTranspose(
        self: *Builder,
        input_new: graph_mod.ValueId,
        perm: permutation.Permutation,
        output_ty: tensor.TensorType,
    ) anyerror!graph_mod.ValueId {
        if (perm.isIdentity()) return input_new;

        var attrs = ops.OpAttrs{};
        attrs.perm_rank = perm.rank;
        @memcpy(attrs.perm[0..perm.rank], perm.slice());
        const nid = try self.new_graph.addNode(
            .transpose,
            attrs,
            &[_]graph_mod.ValueId{input_new},
            &[_]tensor.TensorType{output_ty},
        );
        return self.new_graph.getNode(nid).outputs[0];
    }

    fn copyBaseValue(self: *Builder, old_vid: graph_mod.ValueId) anyerror!graph_mod.ValueId {
        const old_value = self.old_graph.getValue(old_vid);
        const new_vid = try self.new_graph.addValue(old_value.ty, graph_mod.NONE, old_value.name);
        if (self.findWeightSymbol(old_vid)) |symbol| {
            try self.new_graph.bindWeight(symbol, new_vid);
        }
        return new_vid;
    }

    fn copyNode(self: *Builder, old_node: graph_mod.Node) anyerror!void {
        if (old_node.outputs.len == 0) return;
        if (self.value_map.get(old_node.outputs[0]) != null) return;

        std.debug.assert(old_node.inputs.len <= 8);
        std.debug.assert(old_node.outputs.len <= 4);

        var new_inputs_buf: [8]graph_mod.ValueId = undefined;
        for (old_node.inputs, 0..) |vid, i| new_inputs_buf[i] = try self.lowerValue(vid);

        var out_tys_buf: [4]tensor.TensorType = undefined;
        for (old_node.outputs, 0..) |vid, i| out_tys_buf[i] = self.old_graph.getValue(vid).ty;

        const new_nid = try self.new_graph.addNode(
            old_node.op,
            old_node.attrs,
            new_inputs_buf[0..old_node.inputs.len],
            out_tys_buf[0..old_node.outputs.len],
        );
        if (old_node.debug.len > 0) {
            self.new_graph.nodes.items[new_nid].debug =
                try self.new_graph.allocator().dupe(u8, old_node.debug);
        }
        for (old_node.outputs, 0..) |old_out, i| {
            try self.value_map.put(old_out, self.new_graph.nodes.items[new_nid].outputs[i]);
        }
    }

    fn findWeightSymbol(self: *Builder, old_vid: graph_mod.ValueId) ?[]const u8 {
        for (self.old_graph.weights.items) |wb| {
            if (wb.value_id == old_vid) return wb.symbol;
        }
        return null;
    }
};

fn computeUseCount(g: *const graph_mod.Graph, allocator: std.mem.Allocator) ![]u32 {
    const counts = try allocator.alloc(u32, g.valueCount());
    @memset(counts, 0);
    for (g.nodes.items) |node| {
        for (node.inputs) |vid| counts[vid] += 1;
    }
    return counts;
}

const ExprKind = union(enum) {
    leaf: graph_mod.ValueId,
    transpose: struct {
        child: ExprId,
        perm: permutation.Permutation,
    },
    reshape: struct {
        child: ExprId,
        shape: tensor.Shape,
    },
    unary: struct {
        op: ops.Op,
        child: ExprId,
    },
    binary: struct {
        op: ops.Op,
        lhs: ExprId,
        rhs: ExprId,
    },
};

const RegionExpr = struct {
    ty: tensor.TensorType,
    kind: ExprKind,
};

const RegionBuilder = struct {
    allocator: std.mem.Allocator,
    old_graph: *const graph_mod.Graph,
    use_count: []const u32,
    options: RunOptions,
    exprs: std.ArrayList(RegionExpr),
    memo: std.AutoHashMap(graph_mod.ValueId, ExprId),
    boundaries: std.ArrayList(Boundary),
    boundary_seen: std.AutoHashMap(graph_mod.ValueId, u8),
    region_nodes: std.ArrayList(graph_mod.NodeId),
    region_node_seen: std.AutoHashMap(graph_mod.NodeId, u8),
    supported_nodes: usize = 0,

    fn init(
        old_graph: *const graph_mod.Graph,
        use_count: []const u32,
        options: RunOptions,
        allocator: std.mem.Allocator,
    ) !RegionBuilder {
        return .{
            .allocator = allocator,
            .old_graph = old_graph,
            .use_count = use_count,
            .options = options,
            .exprs = .{},
            .memo = std.AutoHashMap(graph_mod.ValueId, ExprId).init(allocator),
            .boundaries = .{},
            .boundary_seen = std.AutoHashMap(graph_mod.ValueId, u8).init(allocator),
            .region_nodes = .{},
            .region_node_seen = std.AutoHashMap(graph_mod.NodeId, u8).init(allocator),
        };
    }

    fn deinit(self: *RegionBuilder) void {
        self.exprs.deinit(self.allocator);
        self.memo.deinit();
        self.boundaries.deinit(self.allocator);
        self.boundary_seen.deinit();
        self.region_nodes.deinit(self.allocator);
        self.region_node_seen.deinit();
    }

    fn build(self: *RegionBuilder, old_vid: graph_mod.ValueId, is_root: bool) anyerror!ExprId {
        if (self.memo.get(old_vid)) |existing| return existing;

        const value = self.old_graph.getValue(old_vid);
        if (value.producer == graph_mod.NONE) {
            try self.noteBoundary(old_vid, .input);
            const leaf = try self.emit(value.ty, .{ .leaf = old_vid });
            try self.memo.put(old_vid, leaf);
            return leaf;
        }

        if (!is_root and self.use_count[old_vid] > 1) {
            try self.noteBoundary(old_vid, .shared_value);
            const leaf = try self.emit(value.ty, .{ .leaf = old_vid });
            try self.memo.put(old_vid, leaf);
            return leaf;
        }

        const node = self.old_graph.getNode(value.producer);
        switch (classifyRegionNode(node)) {
            .ok => {},
            else => |reason| {
                try self.noteBoundary(old_vid, boundaryReasonFor(reason));
                const leaf = try self.emit(value.ty, .{ .leaf = old_vid });
                try self.memo.put(old_vid, leaf);
                return leaf;
            },
        }

        self.supported_nodes += 1;
        try self.noteSupportedNode(node.id);
        const expr = switch (node.op) {
            .transpose => blk: {
                const child = try self.build(node.inputs[0], false);
                break :blk try self.emit(value.ty, .{
                    .transpose = .{
                        .child = child,
                        .perm = try nodePermutation(self.old_graph, node),
                    },
                });
            },
            .reshape => blk: {
                const child = try self.build(node.inputs[0], false);
                break :blk try self.emit(value.ty, .{
                    .reshape = .{
                        .child = child,
                        .shape = value.ty.shape,
                    },
                });
            },
            .exp, .tanh, .sigmoid, .relu, .silu, .gelu => blk: {
                const child = try self.build(node.inputs[0], false);
                break :blk try self.emit(value.ty, .{
                    .unary = .{ .op = node.op, .child = child },
                });
            },
            .add, .sub, .mul, .div => blk: {
                const lhs = try self.build(node.inputs[0], false);
                const rhs = try self.build(node.inputs[1], false);
                break :blk try self.emit(value.ty, .{
                    .binary = .{ .op = node.op, .lhs = lhs, .rhs = rhs },
                });
            },
            else => blk: {
                try self.noteBoundary(old_vid, .unsupported_op);
                const leaf = try self.emit(value.ty, .{ .leaf = old_vid });
                break :blk leaf;
            },
        };
        try self.memo.put(old_vid, expr);
        return expr;
    }

    fn emit(self: *RegionBuilder, ty: tensor.TensorType, kind: ExprKind) !ExprId {
        const id: ExprId = @intCast(self.exprs.items.len);
        try self.exprs.append(self.allocator, .{ .ty = ty, .kind = kind });
        return id;
    }

    fn noteBoundary(
        self: *RegionBuilder,
        value_id: graph_mod.ValueId,
        reason: BoundaryReason,
    ) !void {
        const gop = try self.boundary_seen.getOrPut(value_id);
        if (gop.found_existing) return;
        gop.value_ptr.* = 1;

        const value = self.old_graph.getValue(value_id);
        const producer_op: ?ops.Op = if (value.producer == graph_mod.NONE)
            null
        else
            self.old_graph.getNode(value.producer).op;
        try self.boundaries.append(self.allocator, .{
            .value_id = value_id,
            .producer_op = producer_op,
            .reason = reason,
            .ty = value.ty,
        });
    }

    fn takeOwnedBoundaries(self: *RegionBuilder, allocator: std.mem.Allocator) ![]Boundary {
        return self.boundaries.toOwnedSlice(allocator);
    }

    fn takeOwnedRegionNodes(self: *RegionBuilder, allocator: std.mem.Allocator) ![]graph_mod.NodeId {
        return self.region_nodes.toOwnedSlice(allocator);
    }

    fn noteSupportedNode(self: *RegionBuilder, node_id: graph_mod.NodeId) !void {
        const gop = try self.region_node_seen.getOrPut(node_id);
        if (gop.found_existing) return;
        gop.value_ptr.* = 1;
        try self.region_nodes.append(self.allocator, node_id);
    }
};

const KeyTag = enum(u8) {
    leaf,
    transpose,
    reshape,
    unary,
    binary,
};

const ENodeKey = struct {
    tag: KeyTag,
    op_tag: u16 = 0,
    leaf: graph_mod.ValueId = graph_mod.NONE,
    perm_rank: u8 = 0,
    perm: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
    reshape_rank: u8 = 0,
    reshape_dims: [6]i64 = .{ 0, 0, 0, 0, 0, 0 },
    a: ClassId = INVALID_CLASS,
    b: ClassId = INVALID_CLASS,
};

const ENode = struct {
    class_id: ClassId,
    key: ENodeKey,
    ty: tensor.TensorType,
};

const EClass = struct {
    ty: tensor.TensorType,
    nodes: std.ArrayListUnmanaged(ENodeId) = .{},
};

const Extraction = struct {
    cost: f64,
    best_enodes: []?ENodeId,
};

const EGraph = struct {
    allocator: std.mem.Allocator,
    region: *const RegionBuilder,
    options: RunOptions,
    classes: std.ArrayList(EClass),
    enodes: std.ArrayList(ENode),
    memo: std.AutoHashMap(ENodeKey, ClassId),
    parents: std.ArrayList(ClassId),
    ranks: std.ArrayList(u8),
    expr_classes: []ClassId,

    fn init(
        allocator: std.mem.Allocator,
        region: *const RegionBuilder,
        options: RunOptions,
    ) !EGraph {
        const expr_classes = try allocator.alloc(ClassId, region.exprs.items.len);
        @memset(expr_classes, INVALID_CLASS);
        return .{
            .allocator = allocator,
            .region = region,
            .options = options,
            .classes = .{},
            .enodes = .{},
            .memo = std.AutoHashMap(ENodeKey, ClassId).init(allocator),
            .parents = .{},
            .ranks = .{},
            .expr_classes = expr_classes,
        };
    }

    fn deinit(self: *EGraph) void {
        for (self.classes.items) |*class| class.nodes.deinit(self.allocator);
        self.classes.deinit(self.allocator);
        self.enodes.deinit(self.allocator);
        self.memo.deinit();
        self.parents.deinit(self.allocator);
        self.ranks.deinit(self.allocator);
        self.allocator.free(self.expr_classes);
    }

    fn addExpr(self: *EGraph, expr_id: ExprId) anyerror!ClassId {
        if (self.expr_classes[expr_id] != INVALID_CLASS) {
            return self.find(self.expr_classes[expr_id]);
        }

        const expr = self.region.exprs.items[@intCast(expr_id)];
        const class_id = switch (expr.kind) {
            .leaf => |old_vid| try self.ensureClassForKey(makeLeafKey(old_vid), expr.ty),
            .transpose => |t| blk: {
                const child = try self.addExpr(t.child);
                break :blk try self.ensureClassForKey(makeTransposeKey(child, t.perm), expr.ty);
            },
            .reshape => |r| blk: {
                const child = try self.addExpr(r.child);
                break :blk try self.ensureClassForKey(makeReshapeKey(child, r.shape), expr.ty);
            },
            .unary => |u| blk: {
                const child = try self.addExpr(u.child);
                break :blk try self.ensureClassForKey(makeUnaryKey(u.op, child), expr.ty);
            },
            .binary => |b| blk: {
                const lhs = try self.addExpr(b.lhs);
                const rhs = try self.addExpr(b.rhs);
                break :blk try self.ensureClassForKey(makeBinaryKey(b.op, lhs, rhs), expr.ty);
            },
        };
        self.expr_classes[expr_id] = class_id;
        return class_id;
    }

    fn exprCost(self: *const EGraph, expr_id: ExprId) f64 {
        const expr = self.region.exprs.items[@intCast(expr_id)];
        return switch (expr.kind) {
            .leaf => 0,
            .transpose => |t| self.exprCost(t.child) + nodeBaseCost(makeTransposeKey(INVALID_CLASS, t.perm), expr.ty),
            .reshape => |r| self.exprCost(r.child) + nodeBaseCost(makeReshapeKey(INVALID_CLASS, r.shape), expr.ty),
            .unary => |u| self.exprCost(u.child) + nodeBaseCost(makeUnaryKey(u.op, INVALID_CLASS), expr.ty),
            .binary => |b| self.exprCost(b.lhs) + self.exprCost(b.rhs) + nodeBaseCost(makeBinaryKey(b.op, INVALID_CLASS, INVALID_CLASS), expr.ty),
        };
    }

    fn saturate(self: *EGraph, report: *NormalizeReport) !u32 {
        var iter: usize = 0;
        while (iter < self.options.max_iterations) : (iter += 1) {
            _ = try self.rebuild();

            var changed = false;
            var class_idx: usize = 0;
            while (class_idx < self.classes.items.len) : (class_idx += 1) {
                const root: ClassId = @intCast(class_idx);
                if (self.find(root) != root) continue;
                if (self.classes.items[root].nodes.items.len == 0) continue;

                const snapshot = try self.allocator.dupe(ENodeId, self.classes.items[root].nodes.items);
                defer self.allocator.free(snapshot);
                for (snapshot) |enode_id| {
                    changed = (try self.applyRewrites(root, enode_id, report)) or changed;
                    if (self.enodes.items.len > self.options.max_enodes) return @intCast(iter + 1);
                }
            }

            const rebuild_changed = try self.rebuild();
            if (!changed and !rebuild_changed) return @intCast(iter + 1);
            if (self.enodes.items.len > self.options.max_enodes) return @intCast(iter + 1);
        }
        return @intCast(iter);
    }

    fn extract(self: *EGraph, root_class: ClassId) !Extraction {
        _ = try self.rebuild();

        const best_cost = try self.allocator.alloc(f64, self.classes.items.len);
        defer self.allocator.free(best_cost);
        const best_enodes = try self.allocator.alloc(?ENodeId, self.classes.items.len);
        for (best_cost) |*cost| cost.* = std.math.inf(f64);
        @memset(best_enodes, null);

        var changed = true;
        while (changed) {
            changed = false;
            for (self.classes.items, 0..) |class, idx| {
                const root: ClassId = @intCast(idx);
                if (self.find(root) != root) continue;

                for (class.nodes.items) |enode_id| {
                    const enode = self.enodes.items[@intCast(enode_id)];
                    var candidate = nodeBaseCost(enode.key, enode.ty);
                    if (enode.key.a != INVALID_CLASS) {
                        const child = self.find(enode.key.a);
                        if (best_enodes[child] == null) continue;
                        candidate += best_cost[child];
                    }
                    if (enode.key.b != INVALID_CLASS) {
                        const child = self.find(enode.key.b);
                        if (best_enodes[child] == null) continue;
                        candidate += best_cost[child];
                    }
                    candidate += self.layoutFriction(enode.key, best_enodes);
                    if (candidate + 0.001 < best_cost[root]) {
                        best_cost[root] = candidate;
                        best_enodes[root] = enode_id;
                        changed = true;
                    }
                }
            }
        }

        const canonical_root = self.find(root_class);
        if (best_enodes[canonical_root] == null) return error.NoExtraction;

        for (best_enodes, 0..) |_, idx| {
            const root = self.find(@intCast(idx));
            best_enodes[idx] = best_enodes[root];
        }
        return .{
            .cost = best_cost[canonical_root],
            .best_enodes = best_enodes,
        };
    }

    fn layoutFriction(self: *const EGraph, key: ENodeKey, best_enodes: []const ?ENodeId) f64 {
        var penalty: f64 = 0;
        switch (key.tag) {
            .unary => {
                const child = self.find(key.a);
                if (best_enodes[child]) |eid| {
                    if (self.enodes.items[@intCast(eid)].key.tag == .transpose) penalty += 1.0;
                }
            },
            .binary => {
                const lhs = self.find(key.a);
                const rhs = self.find(key.b);
                if (best_enodes[lhs]) |eid| {
                    if (self.enodes.items[@intCast(eid)].key.tag == .transpose) penalty += 1.0;
                }
                if (best_enodes[rhs]) |eid| {
                    if (self.enodes.items[@intCast(eid)].key.tag == .transpose) penalty += 1.0;
                }
            },
            else => {},
        }
        return penalty;
    }

    fn applyRewrites(
        self: *EGraph,
        root_class: ClassId,
        enode_id: ENodeId,
        report: *NormalizeReport,
    ) anyerror!bool {
        const enode = self.enodes.items[@intCast(enode_id)];
        return switch (enode.key.tag) {
            .leaf => false,
            .reshape => self.applyReshapeRewrites(root_class, enode, report),
            .transpose => self.applyTransposeRewrites(root_class, enode, report),
            .unary => self.applyUnaryRewrites(root_class, enode, report),
            .binary => self.applyBinaryRewrites(root_class, enode, report),
        };
    }

    fn applyReshapeRewrites(
        self: *EGraph,
        root_class: ClassId,
        enode: ENode,
        report: *NormalizeReport,
    ) !bool {
        const child_ty = self.classType(enode.key.a);
        if (!child_ty.shape.eql(enode.ty.shape)) return false;
        if (self.mergeClasses(root_class, enode.key.a)) {
            report.removed_same_shape_reshape += 1;
            report.rewrite_applications += 1;
            return true;
        }
        return false;
    }

    fn applyTransposeRewrites(
        self: *EGraph,
        root_class: ClassId,
        enode: ENode,
        report: *NormalizeReport,
    ) anyerror!bool {
        var changed = false;
        const perm = keyPermutation(enode.key);

        if (perm.isIdentity()) {
            if (self.mergeClasses(root_class, enode.key.a)) {
                report.removed_identity_transpose += 1;
                report.rewrite_applications += 1;
                changed = true;
            }
        }

        const child_root = self.find(enode.key.a);
        for (self.classes.items[child_root].nodes.items) |child_enode_id| {
            const child_enode = self.enodes.items[@intCast(child_enode_id)];
            switch (child_enode.key.tag) {
                .transpose => {
                    const inner_perm = keyPermutation(child_enode.key);
                    const composed = try permutation.Permutation.compose(inner_perm, perm);
                    if (composed.isIdentity()) {
                        if (self.mergeClasses(root_class, child_enode.key.a)) {
                            report.folded_transpose_chain += 1;
                            report.removed_identity_transpose += 1;
                            report.rewrite_applications += 1;
                            changed = true;
                        }
                    } else {
                        const ty = inferTransposeType(self.classType(child_enode.key.a), composed) orelse continue;
                        if (!ty.eql(enode.ty)) continue;
                        if (try self.equateWithKey(root_class, makeTransposeKey(child_enode.key.a, composed), ty)) {
                            report.folded_transpose_chain += 1;
                            report.rewrite_applications += 1;
                            changed = true;
                        }
                    }
                },
                .unary => {
                    const trans_ty = inferTransposeType(self.classType(child_enode.key.a), perm) orelse continue;
                    const trans_class = try self.ensureClassForKey(makeTransposeKey(child_enode.key.a, perm), trans_ty);
                    const unary_ty = inferUnaryType(keyOp(child_enode.key), self.classType(trans_class)) orelse continue;
                    if (!unary_ty.eql(enode.ty)) continue;
                    if (try self.equateWithKey(root_class, makeUnaryKey(keyOp(child_enode.key), trans_class), unary_ty)) {
                        report.pushed_unary_transpose += 1;
                        report.rewrite_applications += 1;
                        changed = true;
                    }
                },
                .binary => {
                    const inv = perm.inverse();
                    changed = (try self.applyReverseBinaryFromTranspose(
                        root_class,
                        enode.ty,
                        keyOp(child_enode.key),
                        child_enode.key.a,
                        child_enode.key.b,
                        perm,
                        inv,
                        report,
                    )) or changed;
                },
                else => {},
            }
        }
        return changed;
    }

    fn applyReverseBinaryFromTranspose(
        self: *EGraph,
        root_class: ClassId,
        root_ty: tensor.TensorType,
        op: ops.Op,
        lhs_class: ClassId,
        rhs_class: ClassId,
        perm: permutation.Permutation,
        inv: permutation.Permutation,
        report: *NormalizeReport,
    ) anyerror!bool {
        var changed = false;

        for (self.classes.items[self.find(rhs_class)].nodes.items) |rhs_enode_id| {
            const rhs_enode = self.enodes.items[@intCast(rhs_enode_id)];
            if (rhs_enode.key.tag != .transpose) continue;
            if (!samePermutation(keyPermutation(rhs_enode.key), inv)) continue;

            const lhs_t_ty = inferTransposeType(self.classType(lhs_class), perm) orelse continue;
            const lhs_t = try self.ensureClassForKey(makeTransposeKey(lhs_class, perm), lhs_t_ty);
            const candidate_ty = inferBinaryType(op, self.classType(lhs_t), self.classType(rhs_enode.key.a)) orelse continue;
            if (!candidate_ty.eql(root_ty)) continue;
            if (try self.equateWithKey(root_class, makeBinaryKey(op, lhs_t, rhs_enode.key.a), candidate_ty)) {
                report.hoisted_binary_transpose += 1;
                report.introduced_inverse_transpose += 1;
                report.rewrite_applications += 1;
                changed = true;
            }
        }

        for (self.classes.items[self.find(lhs_class)].nodes.items) |lhs_enode_id| {
            const lhs_enode = self.enodes.items[@intCast(lhs_enode_id)];
            if (lhs_enode.key.tag != .transpose) continue;
            if (!samePermutation(keyPermutation(lhs_enode.key), inv)) continue;

            const rhs_t_ty = inferTransposeType(self.classType(rhs_class), perm) orelse continue;
            const rhs_t = try self.ensureClassForKey(makeTransposeKey(rhs_class, perm), rhs_t_ty);
            const candidate_ty = inferBinaryType(op, self.classType(lhs_enode.key.a), self.classType(rhs_t)) orelse continue;
            if (!candidate_ty.eql(root_ty)) continue;
            if (try self.equateWithKey(root_class, makeBinaryKey(op, lhs_enode.key.a, rhs_t), candidate_ty)) {
                report.hoisted_binary_transpose += 1;
                report.introduced_inverse_transpose += 1;
                report.rewrite_applications += 1;
                changed = true;
            }
        }

        return changed;
    }

    fn applyUnaryRewrites(
        self: *EGraph,
        root_class: ClassId,
        enode: ENode,
        report: *NormalizeReport,
    ) anyerror!bool {
        var changed = false;
        const op = keyOp(enode.key);
        const child_root = self.find(enode.key.a);
        for (self.classes.items[child_root].nodes.items) |child_enode_id| {
            const child_enode = self.enodes.items[@intCast(child_enode_id)];
            if (child_enode.key.tag != .transpose) continue;

            const inner_ty = inferUnaryType(op, self.classType(child_enode.key.a)) orelse continue;
            const inner_class = try self.ensureClassForKey(makeUnaryKey(op, child_enode.key.a), inner_ty);
            const outer_ty = inferTransposeType(self.classType(inner_class), keyPermutation(child_enode.key)) orelse continue;
            if (!outer_ty.eql(enode.ty)) continue;

            if (try self.equateWithKey(
                root_class,
                makeTransposeKey(inner_class, keyPermutation(child_enode.key)),
                outer_ty,
            )) {
                report.pushed_unary_transpose += 1;
                report.rewrite_applications += 1;
                changed = true;
            }
        }
        return changed;
    }

    fn applyBinaryRewrites(
        self: *EGraph,
        root_class: ClassId,
        enode: ENode,
        report: *NormalizeReport,
    ) anyerror!bool {
        var changed = false;
        const op = keyOp(enode.key);
        const lhs_root = self.find(enode.key.a);
        const rhs_root = self.find(enode.key.b);

        for (self.classes.items[lhs_root].nodes.items) |lhs_enode_id| {
            const lhs_enode = self.enodes.items[@intCast(lhs_enode_id)];
            if (lhs_enode.key.tag != .transpose) continue;

            const perm = keyPermutation(lhs_enode.key);
            const inv = perm.inverse();
            const rhs_t_ty = inferTransposeType(self.classType(enode.key.b), inv) orelse continue;
            const rhs_t = try self.ensureClassForKey(makeTransposeKey(enode.key.b, inv), rhs_t_ty);
            const inner_ty = inferBinaryType(op, self.classType(lhs_enode.key.a), self.classType(rhs_t)) orelse continue;
            const inner_class = try self.ensureClassForKey(makeBinaryKey(op, lhs_enode.key.a, rhs_t), inner_ty);
            const outer_ty = inferTransposeType(self.classType(inner_class), perm) orelse continue;
            if (!outer_ty.eql(enode.ty)) continue;

            if (try self.equateWithKey(root_class, makeTransposeKey(inner_class, perm), outer_ty)) {
                report.hoisted_binary_transpose += 1;
                report.introduced_inverse_transpose += 1;
                report.rewrite_applications += 1;
                changed = true;
            }
        }

        for (self.classes.items[rhs_root].nodes.items) |rhs_enode_id| {
            const rhs_enode = self.enodes.items[@intCast(rhs_enode_id)];
            if (rhs_enode.key.tag != .transpose) continue;

            const perm = keyPermutation(rhs_enode.key);
            const inv = perm.inverse();
            const lhs_t_ty = inferTransposeType(self.classType(enode.key.a), inv) orelse continue;
            const lhs_t = try self.ensureClassForKey(makeTransposeKey(enode.key.a, inv), lhs_t_ty);
            const inner_ty = inferBinaryType(op, self.classType(lhs_t), self.classType(rhs_enode.key.a)) orelse continue;
            const inner_class = try self.ensureClassForKey(makeBinaryKey(op, lhs_t, rhs_enode.key.a), inner_ty);
            const outer_ty = inferTransposeType(self.classType(inner_class), perm) orelse continue;
            if (!outer_ty.eql(enode.ty)) continue;

            if (try self.equateWithKey(root_class, makeTransposeKey(inner_class, perm), outer_ty)) {
                report.hoisted_binary_transpose += 1;
                report.introduced_inverse_transpose += 1;
                report.rewrite_applications += 1;
                changed = true;
            }
        }

        return changed;
    }

    fn equateWithKey(
        self: *EGraph,
        root_class: ClassId,
        key: ENodeKey,
        ty: tensor.TensorType,
    ) !bool {
        const root = self.find(root_class);
        if (!ty.eql(self.classes.items[root].ty)) return false;
        const other = try self.ensureClassForKey(key, ty);
        return self.mergeClasses(root, other);
    }

    fn ensureClassForKey(self: *EGraph, key_in: ENodeKey, ty: tensor.TensorType) !ClassId {
        var key = key_in;
        self.canonicalizeKey(&key);
        if (self.memo.get(key)) |existing| return self.find(existing);

        const class_id = try self.newClass(ty);
        const enode_id: ENodeId = @intCast(self.enodes.items.len);
        try self.enodes.append(self.allocator, .{
            .class_id = class_id,
            .key = key,
            .ty = ty,
        });
        try self.memo.put(key, class_id);
        try self.classes.items[class_id].nodes.append(self.allocator, enode_id);
        return class_id;
    }

    fn newClass(self: *EGraph, ty: tensor.TensorType) !ClassId {
        const class_id: ClassId = @intCast(self.classes.items.len);
        try self.classes.append(self.allocator, .{ .ty = ty });
        try self.parents.append(self.allocator, class_id);
        try self.ranks.append(self.allocator, 0);
        return class_id;
    }

    fn rebuild(self: *EGraph) !bool {
        var changed = false;
        while (true) {
            var round_changed = false;
            self.memo.clearRetainingCapacity();
            for (self.classes.items) |*class| class.nodes.clearRetainingCapacity();

            for (self.enodes.items) |*enode| {
                const root = self.find(enode.class_id);
                if (root != enode.class_id) {
                    enode.class_id = root;
                    round_changed = true;
                }

                var key = enode.key;
                self.canonicalizeKey(&key);
                if (!std.meta.eql(key, enode.key)) {
                    enode.key = key;
                    round_changed = true;
                }

                if (self.memo.get(enode.key)) |existing| {
                    if (self.mergeClasses(existing, enode.class_id)) {
                        round_changed = true;
                    }
                } else {
                    try self.memo.put(enode.key, enode.class_id);
                }
            }

            changed = changed or round_changed;
            if (!round_changed) break;
        }

        self.memo.clearRetainingCapacity();
        for (self.classes.items) |*class| class.nodes.clearRetainingCapacity();
        for (self.enodes.items, 0..) |*enode, idx| {
            enode.class_id = self.find(enode.class_id);
            self.canonicalizeKey(&enode.key);
            if (self.memo.get(enode.key) == null) {
                try self.memo.put(enode.key, enode.class_id);
                try self.classes.items[enode.class_id].nodes.append(self.allocator, @intCast(idx));
            }
        }
        return changed;
    }

    fn find(self: *const EGraph, class_id: ClassId) ClassId {
        var current = class_id;
        while (self.parents.items[@intCast(current)] != current) {
            current = self.parents.items[@intCast(current)];
        }
        return current;
    }

    fn mergeClasses(self: *EGraph, lhs_in: ClassId, rhs_in: ClassId) bool {
        var lhs = self.find(lhs_in);
        var rhs = self.find(rhs_in);
        if (lhs == rhs) return false;

        std.debug.assert(self.classes.items[lhs].ty.eql(self.classes.items[rhs].ty));

        const lhs_rank = self.ranks.items[@intCast(lhs)];
        const rhs_rank = self.ranks.items[@intCast(rhs)];
        if (lhs_rank < rhs_rank) {
            const tmp = lhs;
            lhs = rhs;
            rhs = tmp;
        }
        self.parents.items[@intCast(rhs)] = lhs;
        if (lhs_rank == rhs_rank) self.ranks.items[@intCast(lhs)] += 1;
        return true;
    }

    fn canonicalizeKey(self: *const EGraph, key: *ENodeKey) void {
        if (key.a != INVALID_CLASS) key.a = self.find(key.a);
        if (key.b != INVALID_CLASS) key.b = self.find(key.b);
    }

    fn classType(self: *const EGraph, class_id: ClassId) tensor.TensorType {
        return self.classes.items[self.find(class_id)].ty;
    }

    fn activeClassCount(self: *const EGraph) u32 {
        var count: u32 = 0;
        for (self.classes.items, 0..) |class, idx| {
            const class_id: ClassId = @intCast(idx);
            if (self.find(class_id) != class_id) continue;
            if (class.nodes.items.len == 0) continue;
            count += 1;
        }
        return count;
    }
};

const SupportKind = enum {
    ok,
    multi_output,
    effect_boundary,
    unsupported_op,
};

fn classifyRegionNode(node: graph_mod.Node) SupportKind {
    if (node.outputs.len != 1) return .multi_output;
    if (node.op.effect() != .pure) return .effect_boundary;
    return switch (node.op) {
        .transpose,
        .reshape,
        .exp,
        .tanh,
        .sigmoid,
        .relu,
        .silu,
        .gelu,
        .add,
        .sub,
        .mul,
        .div,
        => .ok,
        else => .unsupported_op,
    };
}

fn boundaryReasonFor(kind: SupportKind) BoundaryReason {
    return switch (kind) {
        .ok => unreachable,
        .multi_output => .multi_output,
        .effect_boundary => .effect_boundary,
        .unsupported_op => .unsupported_op,
    };
}

fn supportsRegionNode(node: graph_mod.Node) bool {
    return classifyRegionNode(node) == .ok;
}

fn nodePermutation(
    old_graph: *const graph_mod.Graph,
    node: graph_mod.Node,
) !permutation.Permutation {
    const input_ty = old_graph.getValue(node.inputs[0]).ty;
    if (node.attrs.perm_rank > 0) {
        return try permutation.Permutation.init(node.attrs.permutationSlice());
    }
    return try permutation.Permutation.defaultTranspose(input_ty.shape.rank);
}

fn makeLeafKey(old_vid: graph_mod.ValueId) ENodeKey {
    return .{
        .tag = .leaf,
        .leaf = old_vid,
    };
}

fn makeTransposeKey(child: ClassId, perm: permutation.Permutation) ENodeKey {
    var key = ENodeKey{
        .tag = .transpose,
        .a = child,
    };
    key.perm_rank = perm.rank;
    @memcpy(key.perm[0..perm.rank], perm.slice());
    return key;
}

fn makeReshapeKey(child: ClassId, shape: tensor.Shape) ENodeKey {
    var key = ENodeKey{
        .tag = .reshape,
        .a = child,
    };
    key.reshape_rank = shape.rank;
    @memcpy(key.reshape_dims[0..shape.rank], shape.slice());
    return key;
}

fn makeUnaryKey(op: ops.Op, child: ClassId) ENodeKey {
    return .{
        .tag = .unary,
        .op_tag = @intFromEnum(op),
        .a = child,
    };
}

fn makeBinaryKey(op: ops.Op, lhs: ClassId, rhs: ClassId) ENodeKey {
    return .{
        .tag = .binary,
        .op_tag = @intFromEnum(op),
        .a = lhs,
        .b = rhs,
    };
}

fn keyOp(key: ENodeKey) ops.Op {
    return @enumFromInt(key.op_tag);
}

fn keyPermutation(key: ENodeKey) permutation.Permutation {
    return permutation.Permutation.init(key.perm[0..key.perm_rank]) catch unreachable;
}

fn inferUnaryType(op: ops.Op, child_ty: tensor.TensorType) ?tensor.TensorType {
    return shape_infer.inferOutput(op, .{}, &[_]tensor.TensorType{child_ty}) catch null;
}

fn inferBinaryType(
    op: ops.Op,
    lhs_ty: tensor.TensorType,
    rhs_ty: tensor.TensorType,
) ?tensor.TensorType {
    return shape_infer.inferOutput(op, .{}, &[_]tensor.TensorType{ lhs_ty, rhs_ty }) catch null;
}

fn inferTransposeType(
    child_ty: tensor.TensorType,
    perm: permutation.Permutation,
) ?tensor.TensorType {
    var attrs = ops.OpAttrs{};
    attrs.perm_rank = perm.rank;
    @memcpy(attrs.perm[0..perm.rank], perm.slice());
    return shape_infer.inferOutput(.transpose, attrs, &[_]tensor.TensorType{child_ty}) catch null;
}

fn samePermutation(a: permutation.Permutation, b: permutation.Permutation) bool {
    if (a.rank != b.rank) return false;
    for (a.slice(), b.slice()) |lhs, rhs| {
        if (lhs != rhs) return false;
    }
    return true;
}

fn tensorBytes(ty: tensor.TensorType) f64 {
    return @as(f64, @floatFromInt(ty.byteSize() catch (256 * (@as(u64, ty.shape.rank) + 1))));
}

fn nodeBaseCost(key: ENodeKey, ty: tensor.TensorType) f64 {
    const bytes = tensorBytes(ty);
    return switch (key.tag) {
        .leaf => 0,
        .reshape => 1.0 + bytes * 0.10,
        .transpose => 50.0 + bytes * 4.0,
        .unary => 5.0 + bytes,
        .binary => 8.0 + bytes * 1.5,
    };
}

fn renderRegionExpr(
    g: *const graph_mod.Graph,
    region: *const RegionBuilder,
    expr_id: ExprId,
    allocator: std.mem.Allocator,
) ![]const u8 {
    var buf = std.ArrayList(u8){};
    errdefer buf.deinit(allocator);
    try writeRegionExpr(g, region, expr_id, buf.writer(allocator));
    return buf.toOwnedSlice(allocator);
}

fn writeRegionExpr(
    g: *const graph_mod.Graph,
    region: *const RegionBuilder,
    expr_id: ExprId,
    writer: anytype,
) !void {
    const expr = region.exprs.items[@intCast(expr_id)];
    switch (expr.kind) {
        .leaf => |value_id| try writeValueName(g, value_id, writer),
        .transpose => |t| {
            try writer.writeAll("T[");
            try writePermutation(writer, t.perm);
            try writer.writeAll("](");
            try writeRegionExpr(g, region, t.child, writer);
            try writer.writeByte(')');
        },
        .reshape => |r| {
            try writer.print("reshape{f}(", .{r.shape});
            try writeRegionExpr(g, region, r.child, writer);
            try writer.writeByte(')');
        },
        .unary => |u| {
            try writer.writeAll(u.op.name());
            try writer.writeByte('(');
            try writeRegionExpr(g, region, u.child, writer);
            try writer.writeByte(')');
        },
        .binary => |b| {
            try writer.writeAll(b.op.name());
            try writer.writeByte('(');
            try writeRegionExpr(g, region, b.lhs, writer);
            try writer.writeAll(", ");
            try writeRegionExpr(g, region, b.rhs, writer);
            try writer.writeByte(')');
        },
    }
}

fn renderBestExpr(
    g: *const graph_mod.Graph,
    egraph: *const EGraph,
    root_class: ClassId,
    best_enodes: []const ?ENodeId,
    allocator: std.mem.Allocator,
) ![]const u8 {
    var buf = std.ArrayList(u8){};
    errdefer buf.deinit(allocator);

    var visiting = std.AutoHashMap(ClassId, u8).init(allocator);
    defer visiting.deinit();

    try writeBestExpr(g, egraph, root_class, best_enodes, &visiting, buf.writer(allocator));
    return buf.toOwnedSlice(allocator);
}

fn writeBestExpr(
    g: *const graph_mod.Graph,
    egraph: *const EGraph,
    class_id: ClassId,
    best_enodes: []const ?ENodeId,
    visiting: *std.AutoHashMap(ClassId, u8),
    writer: anytype,
) !void {
    const canonical = egraph.find(class_id);
    if (visiting.contains(canonical)) return error.CyclicExtraction;
    try visiting.put(canonical, 1);
    defer _ = visiting.remove(canonical);

    const enode_id = best_enodes[canonical] orelse return error.MissingExtraction;
    const enode = egraph.enodes.items[@intCast(enode_id)];
    switch (enode.key.tag) {
        .leaf => try writeValueName(g, enode.key.leaf, writer),
        .transpose => {
            try writer.writeAll("T[");
            try writePermutation(writer, keyPermutation(enode.key));
            try writer.writeAll("](");
            try writeBestExpr(g, egraph, enode.key.a, best_enodes, visiting, writer);
            try writer.writeByte(')');
        },
        .reshape => {
            try writer.print("reshape{f}(", .{enode.ty.shape});
            try writeBestExpr(g, egraph, enode.key.a, best_enodes, visiting, writer);
            try writer.writeByte(')');
        },
        .unary => {
            try writer.writeAll(keyOp(enode.key).name());
            try writer.writeByte('(');
            try writeBestExpr(g, egraph, enode.key.a, best_enodes, visiting, writer);
            try writer.writeByte(')');
        },
        .binary => {
            try writer.writeAll(keyOp(enode.key).name());
            try writer.writeByte('(');
            try writeBestExpr(g, egraph, enode.key.a, best_enodes, visiting, writer);
            try writer.writeAll(", ");
            try writeBestExpr(g, egraph, enode.key.b, best_enodes, visiting, writer);
            try writer.writeByte(')');
        },
    }
}

fn writeValueName(g: *const graph_mod.Graph, value_id: graph_mod.ValueId, writer: anytype) !void {
    const value = g.getValue(value_id);
    if (value.name.len > 0) {
        try writer.writeAll(value.name);
        return;
    }
    try writer.print("v{d}", .{value_id});
}

fn writePermutation(writer: anytype, perm: permutation.Permutation) !void {
    for (perm.slice(), 0..) |axis, i| {
        if (i > 0) try writer.writeByte(',');
        try writer.print("{d}", .{axis});
    }
}

fn countRegionTransposes(region: *const RegionBuilder, expr_id: ExprId) u32 {
    const expr = region.exprs.items[@intCast(expr_id)];
    return switch (expr.kind) {
        .leaf => 0,
        .transpose => |t| 1 + countRegionTransposes(region, t.child),
        .reshape => |r| countRegionTransposes(region, r.child),
        .unary => |u| countRegionTransposes(region, u.child),
        .binary => |b| countRegionTransposes(region, b.lhs) + countRegionTransposes(region, b.rhs),
    };
}

fn countBestTransposes(
    egraph: *const EGraph,
    root_class: ClassId,
    best_enodes: []const ?ENodeId,
    allocator: std.mem.Allocator,
) !u32 {
    var visiting = std.AutoHashMap(ClassId, u8).init(allocator);
    defer visiting.deinit();
    return countBestTransposesInner(egraph, root_class, best_enodes, &visiting);
}

fn countBestTransposesInner(
    egraph: *const EGraph,
    class_id: ClassId,
    best_enodes: []const ?ENodeId,
    visiting: *std.AutoHashMap(ClassId, u8),
) !u32 {
    const canonical = egraph.find(class_id);
    if (visiting.contains(canonical)) return error.CyclicExtraction;
    try visiting.put(canonical, 1);
    defer _ = visiting.remove(canonical);

    const enode_id = best_enodes[canonical] orelse return error.MissingExtraction;
    const enode = egraph.enodes.items[@intCast(enode_id)];
    return switch (enode.key.tag) {
        .leaf => 0,
        .transpose => 1 + try countBestTransposesInner(egraph, enode.key.a, best_enodes, visiting),
        .reshape => try countBestTransposesInner(egraph, enode.key.a, best_enodes, visiting),
        .unary => try countBestTransposesInner(egraph, enode.key.a, best_enodes, visiting),
        .binary => try countBestTransposesInner(egraph, enode.key.a, best_enodes, visiting) +
            try countBestTransposesInner(egraph, enode.key.b, best_enodes, visiting),
    };
}

fn simpleRegionCost(region: *const RegionBuilder, expr_id: ExprId) f64 {
    const expr = region.exprs.items[@intCast(expr_id)];
    return switch (expr.kind) {
        .leaf => 0,
        .transpose => |t| simpleRegionCost(region, t.child) +
            nodeBaseCost(makeTransposeKey(INVALID_CLASS, t.perm), expr.ty),
        .reshape => |r| simpleRegionCost(region, r.child) +
            nodeBaseCost(makeReshapeKey(INVALID_CLASS, r.shape), expr.ty),
        .unary => |u| simpleRegionCost(region, u.child) +
            nodeBaseCost(makeUnaryKey(u.op, INVALID_CLASS), expr.ty),
        .binary => |b| simpleRegionCost(region, b.lhs) +
            simpleRegionCost(region, b.rhs) +
            nodeBaseCost(makeBinaryKey(b.op, INVALID_CLASS, INVALID_CLASS), expr.ty),
    };
}

fn collectGraphRegionPlans(
    g: *const graph_mod.Graph,
    root_value: graph_mod.ValueId,
    allocator: std.mem.Allocator,
    options: RunOptions,
    visited_values: *std.AutoHashMap(graph_mod.ValueId, u8),
    planned_roots: *std.AutoHashMap(graph_mod.ValueId, u8),
    covered_nodes: *std.AutoHashMap(graph_mod.NodeId, u8),
    regions: *std.ArrayList(RegionPlan),
) !void {
    const visited = try visited_values.getOrPut(root_value);
    if (visited.found_existing) return;
    visited.value_ptr.* = 1;

    const value = g.getValue(root_value);
    if (value.producer == graph_mod.NONE) return;

    const planned = try planned_roots.getOrPut(root_value);
    if (!planned.found_existing) {
        var plan = try planValueWithOptions(g, root_value, allocator, options);
        errdefer plan.deinit(allocator);

        for (plan.region_nodes) |node_id| {
            const covered = try covered_nodes.getOrPut(node_id);
            if (!covered.found_existing) covered.value_ptr.* = 1;
        }

        try regions.append(allocator, plan);
        planned.value_ptr.* = 1;

        if (plan.status == .unsupported_root) {
            const node = g.getNode(value.producer);
            for (node.inputs) |input| {
                try collectGraphRegionPlans(
                    g,
                    input,
                    allocator,
                    options,
                    visited_values,
                    planned_roots,
                    covered_nodes,
                    regions,
                );
            }
            return;
        }

        for (plan.boundaries) |boundary| {
            if (boundary.value_id == root_value) continue;
            try collectGraphRegionPlans(
                g,
                boundary.value_id,
                allocator,
                options,
                visited_values,
                planned_roots,
                covered_nodes,
                regions,
            );
        }
    }
}

fn countReachableSupportedNodes(
    g: *const graph_mod.Graph,
    allocator: std.mem.Allocator,
) !u32 {
    var visited_values = std.AutoHashMap(graph_mod.ValueId, u8).init(allocator);
    defer visited_values.deinit();
    var visited_nodes = std.AutoHashMap(graph_mod.NodeId, u8).init(allocator);
    defer visited_nodes.deinit();

    var supported_count: u32 = 0;
    if (g.outputs.items.len > 0) {
        for (g.outputs.items) |root| {
            try walkReachableValues(g, root, &visited_values, &visited_nodes, &supported_count);
        }
    } else {
        for (g.nodes.items) |node| {
            for (node.outputs) |root| {
                try walkReachableValues(g, root, &visited_values, &visited_nodes, &supported_count);
            }
        }
    }
    return supported_count;
}

fn walkReachableValues(
    g: *const graph_mod.Graph,
    value_id: graph_mod.ValueId,
    visited_values: *std.AutoHashMap(graph_mod.ValueId, u8),
    visited_nodes: *std.AutoHashMap(graph_mod.NodeId, u8),
    supported_count: *u32,
) !void {
    const value_visit = try visited_values.getOrPut(value_id);
    if (value_visit.found_existing) return;
    value_visit.value_ptr.* = 1;

    const value = g.getValue(value_id);
    if (value.producer == graph_mod.NONE) return;

    const node_visit = try visited_nodes.getOrPut(value.producer);
    if (!node_visit.found_existing) {
        node_visit.value_ptr.* = 1;
        if (supportsRegionNode(g.getNode(value.producer))) {
            supported_count.* += 1;
        }
    }

    const node = g.getNode(value.producer);
    for (node.inputs) |input| {
        try walkReachableValues(g, input, visited_values, visited_nodes, supported_count);
    }
}

fn approxEq(lhs: f64, rhs: f64) bool {
    return @abs(lhs - rhs) <= 0.001;
}

fn sameNodeIds(lhs: []const graph_mod.NodeId, rhs: []const graph_mod.NodeId) bool {
    if (lhs.len != rhs.len) return false;
    for (lhs, rhs) |a, b| {
        if (a != b) return false;
    }
    return true;
}

fn sameBoundaries(lhs: []const Boundary, rhs: []const Boundary) bool {
    if (lhs.len != rhs.len) return false;
    for (lhs, rhs) |a, b| {
        if (a.value_id != b.value_id) return false;
        if (a.producer_op != b.producer_op) return false;
        if (a.reason != b.reason) return false;
        if (!a.ty.eql(b.ty)) return false;
    }
    return true;
}

fn expectFlatExtraction(
    findings: *std.ArrayList(AuditIssue),
    allocator: std.mem.Allocator,
    plan: *const RegionPlan,
    transpose_count: u32,
    expected_expr: []const u8,
) !void {
    if (plan.transpose_after != transpose_count) {
        try findings.append(allocator, .transpose_after_mismatch);
    }
    if (plan.eclass_count != 0) try findings.append(allocator, .eclass_count_mismatch);
    if (plan.enode_count != 0) try findings.append(allocator, .enode_count_mismatch);
    if (plan.iterations != 0) try findings.append(allocator, .iterations_mismatch);
    if (!std.mem.eql(u8, plan.extracted_expr, expected_expr)) {
        try findings.append(allocator, .extracted_expr_mismatch);
    }
}

fn expectStatusAndFlatCounts(
    findings: *std.ArrayList(AuditIssue),
    allocator: std.mem.Allocator,
    plan: *const RegionPlan,
    expected_status: PlanStatus,
    expected_cost: f64,
    transpose_count: u32,
    expected_expr: []const u8,
) !void {
    if (plan.status != expected_status) try findings.append(allocator, .status_mismatch);
    if (!approxEq(plan.before_cost, expected_cost)) try findings.append(allocator, .before_cost_mismatch);
    if (!approxEq(plan.after_cost, expected_cost)) try findings.append(allocator, .after_cost_mismatch);
    try expectFlatExtraction(findings, allocator, plan, transpose_count, expected_expr);
}

fn validationHasIssue(validation: PlanValidation, issue: AuditIssue) bool {
    for (validation.findings) |finding| {
        if (finding == issue) return true;
    }
    return false;
}

fn makePaperPermutationGraph(g: *graph_mod.Graph, batch_dim: i64) !graph_mod.ValueId {
    const a_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch_dim, 3, 4 }),
        .f16,
        .activation,
    );
    const b_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch_dim, 4, 3 }),
        .f16,
        .activation,
    );
    const inner_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ 4, batch_dim, 3 }),
        .f16,
        .activation,
    );
    const out_ty = tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch_dim, 3, 4 }),
        .f16,
        .activation,
    );

    const aval = try g.addValue(a_ty, graph_mod.NONE, "%A");
    const bval = try g.addValue(b_ty, graph_mod.NONE, "%B");
    const ta = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{aval},
        &[_]tensor.TensorType{inner_ty},
    );
    const tb = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{bval},
        &[_]tensor.TensorType{inner_ty},
    );
    const add = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(ta).outputs[0], g.getNode(tb).outputs[0] },
        &[_]tensor.TensorType{inner_ty},
    );
    const exp = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(add).outputs[0]},
        &[_]tensor.TensorType{inner_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(exp).outputs[0]},
        &[_]tensor.TensorType{out_ty},
    );
    return g.getNode(root).outputs[0];
}

fn makeEffectBoundaryGraph(g: *graph_mod.Graph) !graph_mod.ValueId {
    const base_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const trans_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 3, 2, 4 }), .f16, .activation);

    const q = try g.addValue(base_ty, graph_mod.NONE, "%q");
    const attn = try g.addNode(
        .paged_attention,
        .{},
        &[_]graph_mod.ValueId{q},
        &[_]tensor.TensorType{base_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(attn).outputs[0]},
        &[_]tensor.TensorType{trans_ty},
    );
    return g.getNode(root).outputs[0];
}

fn makeUnsupportedRootGraph(g: *graph_mod.Graph) !graph_mod.ValueId {
    const in_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const out_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f32, .activation);

    const x = try g.addValue(in_ty, graph_mod.NONE, "%x");
    const cast = try g.addNode(
        .cast,
        .{ .target_dtype_tag = @intFromEnum(tensor.DType.f32) },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{out_ty},
    );
    return g.getNode(cast).outputs[0];
}

fn makeSharedBoundaryGraph(g: *graph_mod.Graph) !graph_mod.ValueId {
    const ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const x = try g.addValue(ty, graph_mod.NONE, "%x");
    const shared = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{ty},
    );
    const lhs = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(shared).outputs[0]},
        &[_]tensor.TensorType{ty},
    );
    const rhs = try g.addNode(
        .relu,
        .{},
        &[_]graph_mod.ValueId{g.getNode(shared).outputs[0]},
        &[_]tensor.TensorType{ty},
    );
    const root = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(lhs).outputs[0], g.getNode(rhs).outputs[0] },
        &[_]tensor.TensorType{ty},
    );
    return g.getNode(root).outputs[0];
}

fn makeMultiOutputBoundaryGraph(g: *graph_mod.Graph) !graph_mod.ValueId {
    const ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const x = try g.addValue(ty, graph_mod.NONE, "%x");
    const y = try g.addValue(ty, graph_mod.NONE, "%y");
    const dup = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ x, y },
        &[_]tensor.TensorType{ ty, ty },
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(dup).outputs[0]},
        &[_]tensor.TensorType{ty},
    );
    return g.getNode(root).outputs[0];
}

fn makeLongUnaryChain(g: *graph_mod.Graph, depth: usize) !graph_mod.ValueId {
    const ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    var current = try g.addValue(ty, graph_mod.NONE, "%x");
    var i: usize = 0;
    while (i < depth) : (i += 1) {
        const node = try g.addNode(
            .exp,
            .{},
            &[_]graph_mod.ValueId{current},
            &[_]tensor.TensorType{ty},
        );
        current = g.getNode(node).outputs[0];
    }
    return current;
}

fn makeEffectSandwichGraph(g: *graph_mod.Graph) !graph_mod.ValueId {
    const base_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const mid_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2, 3 }), .f16, .activation);
    const trans_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 3, 2, 4 }), .f16, .activation);

    const x = try g.addValue(base_ty, graph_mod.NONE, "%x");
    const t1 = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{mid_ty},
    );
    const t2 = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(t1).outputs[0]},
        &[_]tensor.TensorType{base_ty},
    );
    const attn = try g.addNode(
        .paged_attention,
        .{},
        &[_]graph_mod.ValueId{g.getNode(t2).outputs[0]},
        &[_]tensor.TensorType{base_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(attn).outputs[0]},
        &[_]tensor.TensorType{trans_ty},
    );
    return g.getNode(root).outputs[0];
}

test "pure eqsat graph plan: composes maximal regions across effect boundaries" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makeEffectSandwichGraph(&g);
    try g.markOutput(root);

    var plan = try planGraph(&g, a);
    defer plan.deinit(a);

    try std.testing.expectEqual(@as(usize, 3), plan.regions.len);
    try std.testing.expectEqual(@as(u32, 3), plan.total_supported_nodes);
    try std.testing.expectEqual(@as(u32, 3), plan.covered_supported_nodes);
    try std.testing.expectEqual(@as(u32, 1), plan.rewritten_regions);
    try std.testing.expectEqual(@as(u32, 1), plan.unchanged_regions);
    try std.testing.expectEqual(@as(u32, 1), plan.unsupported_regions);
    try std.testing.expectEqual(@as(u32, 2), plan.boundaries.effect_boundary);
    try std.testing.expectEqual(@as(u32, 1), plan.boundaries.input);
}

test "pure eqsat evidence: live run returns graph-wide plan plus rewrite report" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makePaperPermutationGraph(&g, 2);
    try g.markOutput(root);

    var evidence = try runWithEvidence(&g, a);
    defer evidence.deinit(a);

    try std.testing.expectEqual(@as(usize, 1), evidence.plan.regions.len);
    try std.testing.expectEqual(@as(u32, 5), evidence.plan.total_supported_nodes);
    try std.testing.expectEqual(@as(u32, 5), evidence.plan.covered_supported_nodes);
    try std.testing.expectEqual(@as(u32, 1), evidence.plan.rewritten_regions);
    try std.testing.expectEqual(@as(u32, 1), evidence.report.optimized_regions);
    try std.testing.expectEqual(@as(usize, 3), g.nodeCount());
}

test "pure eqsat: identity transpose disappears" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const tx = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 0, 1, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );
    try g.markOutput(g.getNode(tx).outputs[0]);

    const rep = try run(&g, a);
    try std.testing.expectEqual(@as(u32, 1), rep.removed_identity_transpose);
    try std.testing.expectEqual(@as(usize, 0), g.nodeCount());
}

test "pure eqsat: inverse transpose chain collapses" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const in_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const mid_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2, 3 }), .f16, .activation);
    const x = try g.addValue(in_ty, graph_mod.NONE, "%x");
    const t1 = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{mid_ty},
    );
    const t2 = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(t1).outputs[0]},
        &[_]tensor.TensorType{in_ty},
    );
    try g.markOutput(g.getNode(t2).outputs[0]);

    const rep = try run(&g, a);
    try std.testing.expect(rep.folded_transpose_chain >= 1);
    try std.testing.expect(rep.removed_identity_transpose >= 1);
    try std.testing.expectEqual(@as(usize, 0), g.nodeCount());
}

test "pure eqsat: shared transpose hoists over add" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const base_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const trans_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 3, 2, 4 }), .f16, .activation);
    const x = try g.addValue(base_ty, graph_mod.NONE, "%x");
    const y = try g.addValue(base_ty, graph_mod.NONE, "%y");
    const tx = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{trans_ty},
    );
    const ty = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{y},
        &[_]tensor.TensorType{trans_ty},
    );
    const add = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(tx).outputs[0], g.getNode(ty).outputs[0] },
        &[_]tensor.TensorType{trans_ty},
    );
    try g.markOutput(g.getNode(add).outputs[0]);

    const rep = try run(&g, a);
    try std.testing.expect(rep.hoisted_binary_transpose >= 1);
    try std.testing.expectEqual(@as(usize, 2), g.nodeCount());
    try std.testing.expectEqual(ops.Op.add, g.nodes.items[0].op);
    try std.testing.expectEqual(ops.Op.transpose, g.nodes.items[1].op);
}

test "pure eqsat: transpose moves through unary exp" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const base_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const trans_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 3, 2, 4 }), .f16, .activation);
    const x = try g.addValue(base_ty, graph_mod.NONE, "%x");
    const tx = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{trans_ty},
    );
    const exp = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(tx).outputs[0]},
        &[_]tensor.TensorType{trans_ty},
    );
    try g.markOutput(g.getNode(exp).outputs[0]);

    const rep = try run(&g, a);
    try std.testing.expect(rep.pushed_unary_transpose >= 1);
    try std.testing.expectEqual(@as(usize, 2), g.nodeCount());
    try std.testing.expectEqual(ops.Op.exp, g.nodes.items[0].op);
    try std.testing.expectEqual(ops.Op.transpose, g.nodes.items[1].op);
}

test "pure eqsat: paper permutation example extracts cheaper form" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    try g.setLogicalProgramId("paper.eqsat");

    const a_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const b_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 4, 3 }), .f16, .activation);
    const inner_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2, 3 }), .f16, .activation);
    const out_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);

    const aval = try g.addValue(a_ty, graph_mod.NONE, "%A");
    const bval = try g.addValue(b_ty, graph_mod.NONE, "%B");
    const ta = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{aval},
        &[_]tensor.TensorType{inner_ty},
    );
    const tb = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{bval},
        &[_]tensor.TensorType{inner_ty},
    );
    const add = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(ta).outputs[0], g.getNode(tb).outputs[0] },
        &[_]tensor.TensorType{inner_ty},
    );
    const exp = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(add).outputs[0]},
        &[_]tensor.TensorType{inner_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(exp).outputs[0]},
        &[_]tensor.TensorType{out_ty},
    );
    try g.markOutput(g.getNode(root).outputs[0]);

    const rep = try run(&g, a);
    try std.testing.expect(rep.introduced_inverse_transpose >= 1);
    try std.testing.expect(rep.extracted_cost_after < rep.extracted_cost_before);
    try std.testing.expectEqual(@as(usize, 3), g.nodeCount());
    try std.testing.expectEqual(ops.Op.transpose, g.nodes.items[0].op);
    try std.testing.expectEqual(ops.Op.add, g.nodes.items[1].op);
    try std.testing.expectEqual(ops.Op.exp, g.nodes.items[2].op);

    const trans = g.nodes.items[0];
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 2, 1 }, trans.attrs.permutationSlice());

    var buf: [2048]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    const printer = @import("../printer.zig");
    try printer.dump(&g, fbs.writer());
    const dumped = fbs.getWritten();
    try std.testing.expect(std.mem.indexOf(u8, dumped, "perm=[0,2,1]") != null);
}

test "pure eqsat plan: paper example exposes rewritten region plan" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const a_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const b_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 4, 3 }), .f16, .activation);
    const inner_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2, 3 }), .f16, .activation);
    const out_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);

    const aval = try g.addValue(a_ty, graph_mod.NONE, "%A");
    const bval = try g.addValue(b_ty, graph_mod.NONE, "%B");
    const ta = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 2, 0, 1, 0, 0, 0 } },
        &[_]graph_mod.ValueId{aval},
        &[_]tensor.TensorType{inner_ty},
    );
    const tb = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{bval},
        &[_]tensor.TensorType{inner_ty},
    );
    const add = try g.addNode(
        .add,
        .{},
        &[_]graph_mod.ValueId{ g.getNode(ta).outputs[0], g.getNode(tb).outputs[0] },
        &[_]tensor.TensorType{inner_ty},
    );
    const exp = try g.addNode(
        .exp,
        .{},
        &[_]graph_mod.ValueId{g.getNode(add).outputs[0]},
        &[_]tensor.TensorType{inner_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 2, 0, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(exp).outputs[0]},
        &[_]tensor.TensorType{out_ty},
    );

    var plan = try planValue(&g, g.getNode(root).outputs[0], a);
    defer plan.deinit(a);

    try std.testing.expectEqual(PlanStatus.rewritten, plan.status);
    try std.testing.expectEqual(@as(u32, 5), plan.supported_nodes);
    try std.testing.expectEqual(@as(usize, 2), plan.boundaries.len);
    try std.testing.expect(plan.before_cost > plan.after_cost);
    try std.testing.expectEqual(@as(u32, 3), plan.transpose_before);
    try std.testing.expectEqual(@as(u32, 1), plan.transpose_after);
    try std.testing.expect(plan.eclass_count > 0);
    try std.testing.expect(plan.enode_count >= plan.eclass_count);
    try std.testing.expect(std.mem.indexOf(u8, plan.original_expr, "T[1,2,0]") != null);
    try std.testing.expect(std.mem.indexOf(u8, plan.extracted_expr, "T[0,2,1]") != null);

    var input_boundaries: u32 = 0;
    for (plan.boundaries) |boundary| {
        if (boundary.reason == .input) input_boundaries += 1;
    }
    try std.testing.expectEqual(@as(u32, 2), input_boundaries);
}

test "pure eqsat plan: effect boundary is explicit" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const base_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const trans_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 3, 2, 4 }), .f16, .activation);

    const q = try g.addValue(base_ty, graph_mod.NONE, "%q");
    const attn = try g.addNode(
        .paged_attention,
        .{},
        &[_]graph_mod.ValueId{q},
        &[_]tensor.TensorType{base_ty},
    );
    const root = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]graph_mod.ValueId{g.getNode(attn).outputs[0]},
        &[_]tensor.TensorType{trans_ty},
    );

    var plan = try planValue(&g, g.getNode(root).outputs[0], a);
    defer plan.deinit(a);

    try std.testing.expectEqual(PlanStatus.unchanged, plan.status);
    try std.testing.expectEqual(@as(u32, 1), plan.supported_nodes);
    try std.testing.expectEqual(@as(usize, 1), plan.boundaries.len);
    try std.testing.expectEqual(BoundaryReason.effect_boundary, plan.boundaries[0].reason);
    try std.testing.expectEqual(ops.Op.paged_attention, plan.boundaries[0].producer_op.?);
    try std.testing.expectEqual(@as(u32, 1), plan.transpose_before);
    try std.testing.expectEqual(@as(u32, 1), plan.transpose_after);
    try std.testing.expect(std.mem.indexOf(u8, plan.original_expr, "T[1,0,2](") != null);
    try std.testing.expectEqualStrings(plan.original_expr, plan.extracted_expr);
}

test "pure eqsat audit: paper example is internally consistent" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makePaperPermutationGraph(&g, 2);
    var audit = try auditValue(&g, root, a);
    defer audit.deinit(a);

    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.rewritten, audit.plan.status);
    try std.testing.expectEqual(@as(usize, 0), audit.validation.findings.len);
}

test "pure eqsat audit: catches tampered transpose count" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makePaperPermutationGraph(&g, 2);
    var plan = try planValue(&g, root, a);
    defer plan.deinit(a);
    plan.transpose_after += 1;

    var validation = try validatePlan(&g, root, &plan, a);
    defer validation.deinit(a);

    try std.testing.expect(!validation.ok());
    try std.testing.expect(validationHasIssue(validation, .transpose_after_mismatch));
}

test "pure eqsat plan: shared value boundary is explicit and deduplicated" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makeSharedBoundaryGraph(&g);
    var audit = try auditValue(&g, root, a);
    defer audit.deinit(a);

    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.unchanged, audit.plan.status);
    try std.testing.expectEqual(@as(u32, 3), audit.plan.supported_nodes);
    try std.testing.expectEqual(@as(usize, 1), audit.plan.boundaries.len);
    try std.testing.expectEqual(BoundaryReason.shared_value, audit.plan.boundaries[0].reason);
}

test "pure eqsat plan: multi-output boundary is explicit" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makeMultiOutputBoundaryGraph(&g);
    var audit = try auditValue(&g, root, a);
    defer audit.deinit(a);

    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.unchanged, audit.plan.status);
    try std.testing.expectEqual(@as(u32, 1), audit.plan.supported_nodes);
    try std.testing.expectEqual(@as(usize, 1), audit.plan.boundaries.len);
    try std.testing.expectEqual(BoundaryReason.multi_output, audit.plan.boundaries[0].reason);
}

test "pure eqsat plan: unsupported pure root is explicit" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makeUnsupportedRootGraph(&g);
    var audit = try auditValue(&g, root, a);
    defer audit.deinit(a);

    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.unsupported_root, audit.plan.status);
    try std.testing.expectEqual(@as(u32, 0), audit.plan.supported_nodes);
    try std.testing.expectEqual(@as(usize, 1), audit.plan.boundaries.len);
    try std.testing.expectEqual(BoundaryReason.unsupported_op, audit.plan.boundaries[0].reason);
}

test "pure eqsat plan: truncated region preserves original form" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makeLongUnaryChain(&g, 6);
    var audit = try auditValueWithOptions(&g, root, a, .{ .max_region_nodes = 3 });
    defer audit.deinit(a);

    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.truncated, audit.plan.status);
    try std.testing.expect(audit.plan.before_cost > 0);
    try std.testing.expectEqual(audit.plan.before_cost, audit.plan.after_cost);
    try std.testing.expectEqualStrings(audit.plan.original_expr, audit.plan.extracted_expr);
}

test "pure eqsat plan: dynamic-shape paper example stays legal and auditable" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makePaperPermutationGraph(&g, tensor.DYNAMIC);
    var audit = try auditValue(&g, root, a);
    defer audit.deinit(a);

    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.rewritten, audit.plan.status);
    try std.testing.expectEqual(@as(u32, 3), audit.plan.transpose_before);
    try std.testing.expectEqual(@as(u32, 1), audit.plan.transpose_after);
}

test "pure eqsat run: plan and rewrite agree on paper example" {
    const a = std.testing.allocator;

    var g_plan = graph_mod.Graph.init(a);
    defer g_plan.deinit();
    const root_plan = try makePaperPermutationGraph(&g_plan, 2);
    var audit = try auditValue(&g_plan, root_plan, a);
    defer audit.deinit(a);

    var g_run = graph_mod.Graph.init(a);
    defer g_run.deinit();
    const root_run = try makePaperPermutationGraph(&g_run, 2);
    try g_run.markOutput(root_run);

    const rep = try run(&g_run, a);
    try std.testing.expect(audit.ok());
    try std.testing.expectEqual(PlanStatus.rewritten, audit.plan.status);
    try std.testing.expect(rep.extracted_cost_after < rep.extracted_cost_before);
    try std.testing.expectEqual(@as(usize, 3), g_run.nodeCount());
    try std.testing.expectEqual(@as(u32, 1), audit.plan.transpose_after);
    try std.testing.expectEqual(ops.Op.transpose, g_run.nodes.items[0].op);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 2, 1 }, g_run.nodes.items[0].attrs.permutationSlice());
}

test "pure eqsat run: effect boundary remains untouched" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const root = try makeEffectBoundaryGraph(&g);
    try g.markOutput(root);

    const rep = try run(&g, a);
    try std.testing.expectEqual(@as(u32, 0), rep.total());
    try std.testing.expectEqual(@as(usize, 2), g.nodeCount());
    try std.testing.expectEqual(ops.Op.paged_attention, g.nodes.items[0].op);
    try std.testing.expectEqual(ops.Op.transpose, g.nodes.items[1].op);
}
