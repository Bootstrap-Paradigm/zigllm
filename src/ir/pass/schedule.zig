// schedule.zig — Pass #2: emit DispatchPlan from classified Graph.
//
// DispatchPlan is a list of DispatchEntry {node_id, kernel_id, input_slots,
// output_slot, effect}, in topological order. Memory planning (slot assignment)
// is a later pass; this one just lowers the Graph shape + kernel choice into
// a linear schedule.
//
// Kernel choice here is "first candidate with matching platform". The real
// CostStore + Dispatch Group roofline ranking lives in cost.zig (Phase L₃);
// for now we accept a stub.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const ops = @import("../ops.zig");
const classify_mod = @import("classify.zig");

pub const DispatchEntry = struct {
    node_id: graph_mod.NodeId,
    signature_char: u8,
    kernel_id: []const u8, // placeholder; PCKC registry lookup in L₂
    input_values: []const graph_mod.ValueId,
    output_values: []const graph_mod.ValueId,
    effect: ops.EffectKind,
};

pub const DispatchPlan = struct {
    entries: []DispatchEntry,
    logical_program_id: []const u8,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *DispatchPlan) void {
        for (self.entries) |e| {
            self.allocator.free(e.kernel_id);
            self.allocator.free(e.input_values);
            self.allocator.free(e.output_values);
        }
        self.allocator.free(self.entries);
        self.allocator.free(self.logical_program_id);
    }

    pub fn format(self: DispatchPlan, writer: *std.io.Writer) !void {
        try writer.print("DispatchPlan[{s}] {d} entries:\n", .{ self.logical_program_id, self.entries.len });
        for (self.entries, 0..) |e, i| {
            try writer.print("  [{d}] {c} kernel={s} effect={s}\n", .{ i, e.signature_char, e.kernel_id, @tagName(e.effect) });
        }
    }
};

pub fn run(
    g: *const graph_mod.Graph,
    classify: classify_mod.ClassifyResult,
    allocator: std.mem.Allocator,
) !DispatchPlan {
    const entries = try allocator.alloc(DispatchEntry, g.nodes.items.len);
    for (g.nodes.items, 0..) |node, i| {
        entries[i] = .{
            .node_id = node.id,
            .signature_char = classify.per_node[i],
            .kernel_id = try stubKernelId(allocator, node.op),
            .input_values = try allocator.dupe(graph_mod.ValueId, node.inputs),
            .output_values = try allocator.dupe(graph_mod.ValueId, node.outputs),
            .effect = node.op.effect(),
        };
    }
    return .{
        .entries = entries,
        .logical_program_id = try allocator.dupe(u8, g.logical_program_id),
        .allocator = allocator,
    };
}

/// Stub: map Op → kernel id string. In L₂ this becomes a PCKC registry lookup
/// by Algebraic Signature + NumericalEnvelope + CostStore rank.
fn stubKernelId(allocator: std.mem.Allocator, op: ops.Op) ![]const u8 {
    const prefix = switch (op.mathKind()) {
        .contraction => "gemm",
        .reduction => "reduce",
        .pointwise => "pointwise",
        .permutation => "permute",
        .datadep => "gather",
        .fused => "fused",
    };
    return std.fmt.allocPrint(allocator, "{s}_{s}", .{ prefix, op.name() });
}

// DispatchEntry.deinit helper - no, we free in DispatchPlan.deinit directly.

// ============================================================================
// Opt-in: MFA auto-dispatch path (F8 / B2 from BACKLOG_2026_04_18.md).
//
// `runWithMfaDispatch` is a drop-in alternative to `run()` that, instead of
// emitting a stubbed `{prefix}_{op_name}` kernel_id, consults the
// mfa_dispatcher to pick between MFA and llama.cpp per op. The existing
// `run()` path stays byte-for-byte unchanged; existing tests + downstream
// consumers continue to see the old stub names until they opt in.
//
// Wiring into engine.zig / serve.zig is a downstream step. This file's
// only additive touchpoint for the F8 sprint.
// ============================================================================

const mfa_dispatcher = @import("../dispatch/mfa_dispatcher.zig");
const tensor_mod = @import("../tensor.zig");

/// Map a Graph Node → mfa_dispatcher.ShapeParams using the best info
/// available in the IR. For GEMM we project the node's output + rhs-weight
/// ranks into (m, n, k); for attention we derive (seq, head_dim) from
/// OpAttrs; everything else returns zeros (the dispatcher handles that
/// gracefully as "no shape info" → rule-based fallback).
fn shapeParamsFor(g: *const graph_mod.Graph, node: graph_mod.Node) mfa_dispatcher.ShapeParams {
    var p: mfa_dispatcher.ShapeParams = .{};
    switch (node.op) {
        .matmul, .batch_matmul => {
            // Output shape [..., M, N]; first input shape [..., M, K]
            if (node.outputs.len > 0) {
                const out_ty = g.getValue(node.outputs[0]).ty;
                const rank = out_ty.shape.rank;
                if (rank >= 2) {
                    const out_m = out_ty.shape.dims[rank - 2];
                    const out_n = out_ty.shape.dims[rank - 1];
                    if (out_m > 0) p.m = @intCast(out_m);
                    if (out_n > 0) p.n = @intCast(out_n);
                }
                if (rank >= 3) {
                    const b = out_ty.shape.dims[rank - 3];
                    if (b > 0) p.batch = @intCast(b);
                }
            }
            if (node.inputs.len > 0) {
                const in_ty = g.getValue(node.inputs[0]).ty;
                const rank = in_ty.shape.rank;
                if (rank >= 1) {
                    const k = in_ty.shape.dims[rank - 1];
                    if (k > 0) p.k = @intCast(k);
                }
            }
        },
        .attention,
        .flash_attention,
        .paged_attention,
        .paged_attention_v2,
        .sliding_window_attention,
        .streaming_attention,
        .cascade_attention,
        .flash_decoding,
        .ring_attention,
        .tree_attention,
        .mla_attention,
        => {
            // Attention shape: query [B, H, S, D]. Use S as `m` and D as head_dim.
            if (node.inputs.len > 0) {
                const q_ty = g.getValue(node.inputs[0]).ty;
                const rank = q_ty.shape.rank;
                if (rank >= 2) {
                    const seq = q_ty.shape.dims[rank - 2];
                    if (seq > 0) p.m = @intCast(seq);
                }
                if (rank >= 1) {
                    const d = q_ty.shape.dims[rank - 1];
                    if (d > 0) p.head_dim = @intCast(d);
                }
            }
            p.n_heads = node.attrs.n_heads;
            if (node.attrs.head_dim > 0) p.head_dim = node.attrs.head_dim;
        },
        else => {
            // For normalization/pointwise/etc. we don't yet need detailed shape
            // for the dispatcher's rules (the op-class itself drives the pick).
        },
    }
    return p;
}

/// Run the schedule pass with MFA auto-dispatch deciding kernel_id per op.
/// Byte-for-byte identical shape to `run()`: caller owns DispatchPlan and
/// must `deinit()` when done. `kernel_id` is the dispatcher's provider-
/// qualified short string (e.g. "mfa_gemm", "llama_rms_norm") — downstream
/// consumers look up that string in the Registry as part of the canonical
/// dispatch.DispatchPlan migration (ir/dispatch.zig).
pub fn runWithMfaDispatch(
    g: *const graph_mod.Graph,
    classify: classify_mod.ClassifyResult,
    allocator: std.mem.Allocator,
) !DispatchPlan {
    const entries = try allocator.alloc(DispatchEntry, g.nodes.items.len);
    for (g.nodes.items, 0..) |node, i| {
        const out_ty: ?tensor_mod.TensorType = if (node.outputs.len > 0)
            g.getValue(node.outputs[0]).ty
        else
            null;
        const dtype: tensor_mod.DType = if (out_ty) |t| t.dtype else .f16;
        const q = mfa_dispatcher.DispatchQuery{
            .op = node.op,
            .dtype = dtype,
            .shape = shapeParamsFor(g, node),
        };
        const decision = mfa_dispatcher.decide(q);
        entries[i] = .{
            .node_id = node.id,
            .signature_char = classify.per_node[i],
            .kernel_id = try allocator.dupe(u8, decision.kernel_id),
            .input_values = try allocator.dupe(graph_mod.ValueId, node.inputs),
            .output_values = try allocator.dupe(graph_mod.ValueId, node.outputs),
            .effect = node.op.effect(),
        };
    }
    return .{
        .entries = entries,
        .logical_program_id = try allocator.dupe(u8, g.logical_program_id),
        .allocator = allocator,
    };
}

test "schedule produces entries for each node" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("test_v1");

    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();

    var plan = try run(&g, cls, a);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 2), plan.entries.len);
    try std.testing.expectEqual(@as(u8, 'R'), plan.entries[0].signature_char);
    try std.testing.expectEqual(@as(u8, 'C'), plan.entries[1].signature_char);
    try std.testing.expectEqualStrings("reduce_rms_norm", plan.entries[0].kernel_id);
    try std.testing.expectEqualStrings("gemm_matmul", plan.entries[1].kernel_id);
    try std.testing.expectEqualStrings("test_v1", plan.logical_program_id);
}

test "runWithMfaDispatch emits provider-qualified kernel ids (F8 / B2)" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    // Two matmuls with different shapes: one tiny (should fall back to llama)
    // and one MFA-eligible (f16, all dims ≥ 64).
    const t_in_small = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 32 }), .f16, .activation);
    const t_out_small = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 32 }), .f16, .activation);
    const t_in_large = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 512 }), .f16, .activation);
    const t_out_large = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 512 }), .f16, .activation);

    const s = try g.addValue(t_in_small, graph_mod.NONE, "%small");
    const l = try g.addValue(t_in_large, graph_mod.NONE, "%large");
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ s, s }, &[_]tensor.TensorType{t_out_small});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ l, l }, &[_]tensor.TensorType{t_out_large});
    try g.setLogicalProgramId("f8_test");

    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try runWithMfaDispatch(&g, cls, a);
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 2), plan.entries.len);
    // Small matmul → llama.cpp fallback (shape gate).
    try std.testing.expectEqualStrings("llama_gemm", plan.entries[0].kernel_id);
    // Large matmul → MFA (f16 + M,N,K ≥ 64).
    try std.testing.expectEqualStrings("mfa_gemm", plan.entries[1].kernel_id);
    try std.testing.expectEqualStrings("f8_test", plan.logical_program_id);
}

test "runWithMfaDispatch respects attention shape gate" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    // Attention query [B=1, H=8, S=128, D=64] → MFA-eligible (S ≥ 64 + D ≤ 256).
    const q_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 8, 128, 64 }), .f16, .activation);
    const o_ty = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 8, 128, 64 }), .f16, .activation);
    const q = try g.addValue(q_ty, graph_mod.NONE, "%q");
    _ = try g.addNode(.flash_attention, .{ .n_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{q}, &[_]tensor.TensorType{o_ty});
    try g.setLogicalProgramId("attn_test");

    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try runWithMfaDispatch(&g, cls, a);
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 1), plan.entries.len);
    try std.testing.expectEqualStrings("mfa_flash_attention", plan.entries[0].kernel_id);
}

test "runWithMfaDispatch: original run() still returns legacy stub names (non-regression)" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("legacy_still_works");

    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try run(&g, cls, a);
    defer plan.deinit();

    // Legacy path MUST still emit the `{prefix}_{op}` stub, not the
    // dispatcher-qualified name. This is what guards every downstream
    // consumer from a forced migration.
    try std.testing.expectEqualStrings("gemm_matmul", plan.entries[0].kernel_id);
}
