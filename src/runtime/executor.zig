// executor.zig — Minimal DispatchPlan executor (simulation + tracing).
//
// A real execution engine would encode each DispatchEntry into a
// MTLCommandBuffer (Metal) / cudaStream (CUDA) and dispatch the GPU kernel.
// This minimum-viable implementation:
//   1. Walks the DispatchPlan entries in order.
//   2. For each entry, queries the CostStore for an estimated latency.
//   3. Emits an ExecutionTrace record (no GPU touched).
//   4. Returns a total wall-time estimate.
//
// Intended as (a) integration glue so the rest of the stack has a concrete
// "execute" endpoint even without a Metal backend, and (b) the scaffolding
// the MFA/ggml-metal backend slots into when those bindings land.

const std = @import("std");
const schedule_mod = @import("../ir/pass/schedule.zig");
const dispatch_mod = @import("../ir/dispatch.zig");
const cs = @import("coststore.zig");
const graph_mod = @import("../ir/graph.zig");
const ops = @import("../ir/ops.zig");

pub const EntryTrace = struct {
    node_id: graph_mod.NodeId,
    kernel_id: []const u8,
    estimated_us: f32,
    source: cs.CostSource,
    lookup_hit: bool,
    effect: ops.EffectKind,
};

pub const ExecutionTrace = struct {
    allocator: std.mem.Allocator,
    entries: std.ArrayList(EntryTrace) = .{},
    total_us_estimate: f32 = 0,
    logical_program_id: []const u8 = "",

    pub fn init(a: std.mem.Allocator) ExecutionTrace {
        return .{ .allocator = a };
    }

    pub fn deinit(self: *ExecutionTrace) void {
        self.entries.deinit(self.allocator);
    }

    pub fn len(self: *const ExecutionTrace) usize {
        return self.entries.items.len;
    }
};

pub const ExecConfig = struct {
    backend: []const u8 = "metal-m1max",
    /// If a DispatchEntry has no CostStore entry, use this as the default
    /// estimated latency (μs). Keeps the total monotonic.
    default_us: f32 = 10.0,
};

/// Run a DispatchPlan against a CostStore (read-only). Produces an
/// ExecutionTrace but does NOT touch GPU. A future native backend swaps the
/// "lookup cost and append trace" inner loop with real kernel dispatch.
pub fn simulate(
    plan: schedule_mod.DispatchPlan,
    store: *const cs.CostStore,
    cfg: ExecConfig,
    allocator: std.mem.Allocator,
) !ExecutionTrace {
    var trace = ExecutionTrace.init(allocator);
    trace.logical_program_id = plan.logical_program_id;

    for (plan.entries) |e| {
        const resolved = lookupCost(store, e.kernel_id, cfg);

        try trace.entries.append(trace.allocator, .{
            .node_id = e.node_id,
            .kernel_id = e.kernel_id,
            .estimated_us = resolved.time_us,
            .source = resolved.source,
            .lookup_hit = resolved.lookup_hit,
            .effect = e.effect,
        });
        trace.total_us_estimate += resolved.time_us;
    }
    return trace;
}

/// Canonical-plan variant of simulate(). Walks ir/dispatch.DispatchPlan entries
/// instead of legacy schedule.DispatchPlan. Each canonical entry may span
/// multiple graph nodes (fused cover) — we emit ONE trace record per entry,
/// with node_id = span_start. Cost lookup uses kernel_id when known, else
/// fallback_name string, else default_us.
///
/// This is an additive path: existing `simulate()` remains the authoritative
/// consumer of the legacy plan; new code produces canonical plans and calls
/// this. Bridge via `schedule.DispatchPlan.toCanonical()` when starting from
/// the legacy pipeline.
pub fn simulateCanonical(
    plan: dispatch_mod.DispatchPlan,
    store: *const cs.CostStore,
    cfg: ExecConfig,
    allocator: std.mem.Allocator,
) !ExecutionTrace {
    var trace = ExecutionTrace.init(allocator);
    trace.logical_program_id = plan.logical_program_id;

    for (plan.entries) |e| {
        const name: []const u8 = e.fallback_name orelse "<kernel_id_only>";
        const resolved = lookupCost(store, name, cfg);
        try trace.entries.append(trace.allocator, .{
            .node_id = e.span_start,
            .kernel_id = name,
            .estimated_us = resolved.time_us,
            .source = resolved.source,
            .lookup_hit = resolved.lookup_hit,
            .effect = e.effect,
        });
        trace.total_us_estimate += resolved.time_us;
    }
    return trace;
}

const ResolvedCost = struct {
    time_us: f32,
    source: cs.CostSource,
    lookup_hit: bool,
};

fn lookupCost(
    store: *const cs.CostStore,
    kernel_id: []const u8,
    cfg: ExecConfig,
) ResolvedCost {
    for (store.entries.items) |ce| {
        if (std.mem.eql(u8, ce.key.kernel_name, kernel_id) and
            std.mem.eql(u8, ce.key.backend, cfg.backend))
        {
            return .{
                .time_us = ce.time_us,
                .source = ce.source,
                .lookup_hit = true,
            };
        }
    }
    return .{
        .time_us = cfg.default_us,
        .source = .simulated,
        .lookup_hit = false,
    };
}

// ============================================================
// Tests
// ============================================================

test "executor: simulate empty plan returns zero duration" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    const plan = schedule_mod.DispatchPlan{
        .entries = &.{},
        .logical_program_id = "",
        .allocator = a,
    };
    var trace = try simulate(plan, &store, .{}, a);
    defer trace.deinit();
    try std.testing.expectEqual(@as(usize, 0), trace.len());
    try std.testing.expectEqual(@as(f32, 0), trace.total_us_estimate);
}

test "executor: simulate with CostStore hit uses cached latency" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    // Seed CostStore with a known latency.
    try store.upsert(.{
        .key = .{ .kernel_name = "gemm_matmul", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 42.0,
        .source = .measured,
    });

    const kernel = try a.dupe(u8, "gemm_matmul");
    defer a.free(kernel);
    const inputs = try a.dupe(graph_mod.ValueId, &[_]graph_mod.ValueId{});
    defer a.free(inputs);
    const outputs = try a.dupe(graph_mod.ValueId, &[_]graph_mod.ValueId{});
    defer a.free(outputs);

    // DispatchPlan with one entry referencing that kernel.
    const entries = [_]schedule_mod.DispatchEntry{.{
        .node_id = 0,
        .signature_char = 'C',
        .kernel_id = kernel,
        .input_values = inputs,
        .output_values = outputs,
        .effect = .pure,
    }};
    const plan = schedule_mod.DispatchPlan{
        .entries = @constCast(&entries),
        .logical_program_id = "t",
        .allocator = a,
    };

    var trace = try simulate(plan, &store, .{ .backend = "m1" }, a);
    defer trace.deinit();
    try std.testing.expectEqual(@as(usize, 1), trace.len());
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), trace.total_us_estimate, 0.01);
    try std.testing.expectEqual(cs.CostSource.measured, trace.entries.items[0].source);
    try std.testing.expect(trace.entries.items[0].lookup_hit);
}

test "executor: CostStore miss uses default_us" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    const kernel = try a.dupe(u8, "unknown_kernel");
    defer a.free(kernel);
    const inputs = try a.dupe(graph_mod.ValueId, &[_]graph_mod.ValueId{});
    defer a.free(inputs);
    const outputs = try a.dupe(graph_mod.ValueId, &[_]graph_mod.ValueId{});
    defer a.free(outputs);

    const entries = [_]schedule_mod.DispatchEntry{.{
        .node_id = 0,
        .signature_char = 'P',
        .kernel_id = kernel,
        .input_values = inputs,
        .output_values = outputs,
        .effect = .pure,
    }};
    const plan = schedule_mod.DispatchPlan{
        .entries = @constCast(&entries),
        .logical_program_id = "t",
        .allocator = a,
    };
    var trace = try simulate(plan, &store, .{ .default_us = 99.0 }, a);
    defer trace.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 99.0), trace.total_us_estimate, 0.01);
    try std.testing.expectEqual(cs.CostSource.simulated, trace.entries.items[0].source);
    try std.testing.expect(!trace.entries.items[0].lookup_hit);
}

test "executor: full integration — Qwen2.5-0.5B build → classify → schedule → simulate" {
    const dense_gqa = @import("../intake/arch/dense_gqa.zig");
    const classify_mod = @import("../ir/pass/classify.zig");
    const a = std.testing.allocator;

    var g = try dense_gqa.build(a, dense_gqa.qwen25_0_5B(), 1, 128);
    defer g.deinit();
    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();

    var store = try cs.CostStore.init(a);
    defer store.deinit();

    var trace = try simulate(plan, &store, .{}, a);
    defer trace.deinit();

    // 267 dispatches; default 10 μs each → ~2670 μs total (all misses).
    try std.testing.expectEqual(@as(usize, 267), trace.len());
    try std.testing.expectApproxEqAbs(@as(f32, 2670.0), trace.total_us_estimate, 1.0);
}

test "executor: simulateCanonical handles multi-node spans + fallback_name lookup" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    try store.upsert(.{
        .key = .{ .kernel_name = "fused_attn", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 120.0,
        .source = .measured,
    });

    const entries = try a.alloc(dispatch_mod.DispatchEntry, 2);
    defer a.free(entries);
    entries[0] = .{
        .span_start = 0,
        .span_end = 3, // fused 3-node span
        .fallback_name = "fused_attn",
        .signature = "CRC",
        .effect = .pure,
    };
    entries[1] = .{
        .span_start = 3,
        .span_end = 4,
        .fallback_name = "unknown_kernel",
        .signature = "C",
        .effect = .pure,
    };
    const plan = dispatch_mod.DispatchPlan{
        .allocator = a,
        .entries = entries,
        .logical_program_id = "canonical_test",
    };

    var trace = try simulateCanonical(plan, &store, .{ .backend = "m1", .default_us = 7.0 }, a);
    defer trace.deinit();
    try std.testing.expectEqual(@as(usize, 2), trace.len());
    // Entry 0 hits CostStore (120.0), entry 1 misses (default 7.0)
    try std.testing.expectApproxEqAbs(@as(f32, 127.0), trace.total_us_estimate, 0.01);
    try std.testing.expectEqual(@as(graph_mod.NodeId, 0), trace.entries.items[0].node_id);
    try std.testing.expectEqual(@as(graph_mod.NodeId, 3), trace.entries.items[1].node_id);
    try std.testing.expectEqual(cs.CostSource.measured, trace.entries.items[0].source);
    try std.testing.expect(trace.entries.items[0].lookup_hit);
    try std.testing.expectEqual(cs.CostSource.simulated, trace.entries.items[1].source);
    try std.testing.expect(!trace.entries.items[1].lookup_hit);
}

test "executor: simulateCanonical via fromSchedulePlanCompat round-trips cost" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();
    try store.upsert(.{
        .key = .{ .kernel_name = "gemm_matmul", .backend = "m1", .level = .l1_independent, .shape = .{} },
        .time_us = 50.0,
        .source = .measured,
    });

    // Start from legacy-shaped entries, bridge to canonical.
    const legacy = [_]dispatch_mod.CompatScheduleEntry{
        .{ .node_id = 0, .kernel_id_name = "gemm_matmul", .signature_chunk = "C", .effect = .pure, .input_values = &.{}, .output_values = &.{} },
        .{ .node_id = 1, .kernel_id_name = "gemm_matmul", .signature_chunk = "C", .effect = .pure, .input_values = &.{}, .output_values = &.{} },
    };
    var canonical = try dispatch_mod.fromSchedulePlanCompat(&legacy, "legacy_bridge", a);
    defer canonical.deinit();
    var trace = try simulateCanonical(canonical, &store, .{ .backend = "m1" }, a);
    defer trace.deinit();
    try std.testing.expectEqual(@as(usize, 2), trace.len());
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), trace.total_us_estimate, 0.01);
    try std.testing.expectEqual(cs.CostSource.measured, trace.entries.items[0].source);
    try std.testing.expectEqual(cs.CostSource.measured, trace.entries.items[1].source);
    try std.testing.expect(trace.entries.items[0].lookup_hit);
    try std.testing.expect(trace.entries.items[1].lookup_hit);
}

test "executor: effect propagates from DispatchEntry to EntryTrace" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    const kernel = try a.dupe(u8, "ring_attention");
    defer a.free(kernel);
    const inputs = try a.dupe(graph_mod.ValueId, &[_]graph_mod.ValueId{});
    defer a.free(inputs);
    const outputs = try a.dupe(graph_mod.ValueId, &[_]graph_mod.ValueId{});
    defer a.free(outputs);

    const entries = [_]schedule_mod.DispatchEntry{.{
        .node_id = 0,
        .signature_char = 'F',
        .kernel_id = kernel,
        .input_values = inputs,
        .output_values = outputs,
        .effect = .collective_barrier,
    }};
    const plan = schedule_mod.DispatchPlan{
        .entries = @constCast(&entries),
        .logical_program_id = "t",
        .allocator = a,
    };
    var trace = try simulate(plan, &store, .{}, a);
    defer trace.deinit();
    try std.testing.expectEqual(ops.EffectKind.collective_barrier, trace.entries.items[0].effect);
}
