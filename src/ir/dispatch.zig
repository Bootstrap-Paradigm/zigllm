// dispatch.zig — Canonical DispatchPlan/DispatchEntry (smell #1 + #8 fix).
//
// Problem: 3 places define overlapping "dispatch plan" concepts:
//   - src/ir/pass/schedule.zig: 1:1 per-node entries with string kernel_id
//   - src/ir/pass/algebra_match.zig: multi-span entries with typed KernelId + cost
//   - src/artifact/dispatch_plan.zig: (not a separate type — uses schedule's
//     DispatchPlan + provides binary serialization)
//
// This file declares the CANONICAL form. New code writes to this type.
// Existing schedule.DispatchPlan + algebra_match.DispatchPlan are kept as
// "views" and migrated incrementally. Both legacy types must gain a
// `toCanonical()` method (future step) for the round-trip.
//
// Canonical is a SUPERSET — every legacy representation can round-trip
// through it without information loss.

const std = @import("std");
const graph_mod = @import("graph.zig");
const ops_mod = @import("ops.zig");
const registry_mod = @import("../kernel_registry.zig");

pub const NodeId = graph_mod.NodeId;
pub const ValueId = graph_mod.ValueId;
pub const KernelId = registry_mod.KernelId;
pub const EffectKind = ops_mod.EffectKind;

/// One dispatch entry. Can represent either a single-node dispatch (legacy
/// schedule.zig style: span_start == span_end - 1) or a multi-node fused
/// dispatch (algebra_match.zig style: span_end > span_start + 1).
pub const DispatchEntry = struct {
    /// Inclusive start node in topo order.
    span_start: NodeId,
    /// Exclusive end node. Length = span_end - span_start.
    span_end: NodeId,
    /// Typed kernel reference (primary). If we don't know the id (e.g. stub
    /// path pre-resolution), caller uses `fallback_name` instead.
    kernel_id: ?KernelId = null,
    /// Fallback string for kernels not yet in the Registry (smell #1 bridge).
    /// Populate if kernel_id is null. Both null = invalid entry.
    fallback_name: ?[]const u8 = null,
    /// Signature char(s) of the covered span — e.g. "CRC" for a fused attention.
    signature: []const u8 = &.{},
    /// Effect classification (carried from Op.effect() or contract override).
    effect: EffectKind = .pure,
    /// Value IDs consumed by this entry. Empty = not yet resolved.
    input_values: []const ValueId = &.{},
    /// Value IDs produced by this entry.
    output_values: []const ValueId = &.{},
    /// Cost in consistent units (e.g. normalized flops, or μs from CostStore).
    /// 0.0 when unknown; compare against DispatchPlan.cost_source to interpret.
    cost: f64 = 0,
};

pub const CostSource = enum {
    unknown,
    uniform_unit,       // every dispatch = 1.0 (default selector)
    theoretical_flops,  // from cost formula
    measured,           // from CostStore
    roofline_derived,   // per-HW extrapolation
};

/// The canonical plan.
pub const DispatchPlan = struct {
    allocator: std.mem.Allocator,
    entries: []DispatchEntry,
    logical_program_id: []const u8 = "",
    total_cost: f64 = 0,
    cost_source: CostSource = .unknown,
    /// Diagnostic if cover was partial.
    uncovered_start: ?NodeId = null,
    uncovered_reason: ?[]const u8 = null,

    pub fn deinit(self: *DispatchPlan) void {
        // Entries themselves borrow most slices; we only own the entries array.
        self.allocator.free(self.entries);
    }

    pub fn isFullyCovered(self: DispatchPlan) bool {
        return self.uncovered_start == null;
    }

    /// Number of graph nodes spanned (sum of span_end - span_start).
    pub fn totalSpan(self: DispatchPlan) u32 {
        var n: u32 = 0;
        for (self.entries) |e| n += (e.span_end - e.span_start);
        return n;
    }

    pub fn entryForNode(self: DispatchPlan, node_id: NodeId) ?DispatchEntry {
        for (self.entries) |e| {
            if (node_id >= e.span_start and node_id < e.span_end) return e;
        }
        return null;
    }
};

// ============================================================================
// Conversion helpers — bridge legacy formats into canonical.
// These are intentionally minimal — full migration of schedule.zig and
// algebra_match.zig to produce canonical directly is a followup sprint.
// ============================================================================

/// Produce a canonical plan from a legacy 1:1 schedule plan.
/// Each legacy entry becomes a 1-node span in the canonical.
pub fn fromSchedulePlanCompat(
    entries_src: []const CompatScheduleEntry,
    logical_program_id: []const u8,
    allocator: std.mem.Allocator,
) !DispatchPlan {
    const out = try allocator.alloc(DispatchEntry, entries_src.len);
    for (entries_src, 0..) |src, i| {
        out[i] = .{
            .span_start = src.node_id,
            .span_end = src.node_id + 1,
            .kernel_id = null,
            .fallback_name = src.kernel_id_name,
            .signature = src.signature_chunk,
            .effect = src.effect,
            .input_values = src.input_values,
            .output_values = src.output_values,
            .cost = 0,
        };
    }
    return .{
        .allocator = allocator,
        .entries = out,
        .logical_program_id = logical_program_id,
        .cost_source = .unknown,
    };
}

/// Shape-compat wrapper: fields we extract from schedule.DispatchEntry.
/// The actual schedule type still lives in schedule.zig; this struct is the
/// minimal info needed to produce a canonical entry.
pub const CompatScheduleEntry = struct {
    node_id: NodeId,
    kernel_id_name: []const u8,
    signature_chunk: []const u8,
    effect: EffectKind,
    input_values: []const ValueId,
    output_values: []const ValueId,
};

// ============================================================================
// Tests
// ============================================================================

test "DispatchPlan: empty plan is fully covered" {
    const a = std.testing.allocator;
    var plan = DispatchPlan{
        .allocator = a,
        .entries = try a.alloc(DispatchEntry, 0),
        .logical_program_id = "test",
    };
    defer plan.deinit();
    try std.testing.expect(plan.isFullyCovered());
    try std.testing.expectEqual(@as(u32, 0), plan.totalSpan());
}

test "DispatchPlan: single multi-node entry" {
    const a = std.testing.allocator;
    const entries = try a.alloc(DispatchEntry, 1);
    entries[0] = .{
        .span_start = 0,
        .span_end = 3, // covers 3 nodes
        .kernel_id = 42,
        .signature = "CRC",
        .cost = 1.5,
    };
    var plan = DispatchPlan{
        .allocator = a,
        .entries = entries,
        .total_cost = 1.5,
        .cost_source = .uniform_unit,
    };
    defer plan.deinit();

    try std.testing.expectEqual(@as(u32, 3), plan.totalSpan());
    try std.testing.expect(plan.isFullyCovered());
    try std.testing.expect(plan.entryForNode(1) != null);
    try std.testing.expectEqual(@as(?KernelId, 42), plan.entryForNode(1).?.kernel_id);
    try std.testing.expect(plan.entryForNode(5) == null);
}

test "fromSchedulePlanCompat: wraps 1:1 legacy entries into 1-node spans" {
    const a = std.testing.allocator;
    const legacy = [_]CompatScheduleEntry{
        .{ .node_id = 0, .kernel_id_name = "gemm_matmul", .signature_chunk = "C", .effect = .pure, .input_values = &.{}, .output_values = &.{} },
        .{ .node_id = 1, .kernel_id_name = "reduce_rms_norm", .signature_chunk = "R", .effect = .pure, .input_values = &.{}, .output_values = &.{} },
    };
    var plan = try fromSchedulePlanCompat(&legacy, "pgm", a);
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 2), plan.entries.len);
    try std.testing.expectEqual(@as(NodeId, 0), plan.entries[0].span_start);
    try std.testing.expectEqual(@as(NodeId, 1), plan.entries[0].span_end);
    try std.testing.expectEqualStrings("gemm_matmul", plan.entries[0].fallback_name.?);
    try std.testing.expectEqualStrings("pgm", plan.logical_program_id);
}

test "DispatchPlan: partial cover records uncovered_start" {
    const a = std.testing.allocator;
    const entries = try a.alloc(DispatchEntry, 1);
    entries[0] = .{
        .span_start = 0,
        .span_end = 2,
        .signature = "CR",
    };
    var plan = DispatchPlan{
        .allocator = a,
        .entries = entries,
        .uncovered_start = 2,
        .uncovered_reason = "unknown signature char at position 2",
    };
    defer plan.deinit();
    try std.testing.expect(!plan.isFullyCovered());
    try std.testing.expectEqual(@as(?NodeId, 2), plan.uncovered_start);
}
