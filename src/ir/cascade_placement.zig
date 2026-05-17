// cascade_placement.zig — Multi-input placement for cascade attention.
//
// Cascade attention takes two KV tensors: a shared prefix KV (replicated
// across all sessions, placement = Replicated) and a per-request suffix KV
// (batched, typically sharded by session, placement = Shard on batch dim).
// The single-Placement representation in `place_full.Placement` collapses
// these — we lose the per-input distinction.
//
// CascadePlacement carries per-input placements as a sidecar, stored
// separately from the main value_placement table. A pass that encounters
// `cascade_attention` (or any future multi-placement op) consults this.

const std = @import("std");
const graph_mod = @import("../ir/graph.zig");
const place_full = @import("../ir/pass/place_full.zig");
const ops = @import("../ir/ops.zig");

pub const CascadeInputRole = enum {
    query,
    prefix_k,
    prefix_v,
    suffix_k,
    suffix_v,
};

pub const CascadePerInput = struct {
    role: CascadeInputRole,
    placement: place_full.Placement,
};

pub const CascadeAnnotation = struct {
    node_id: graph_mod.NodeId,
    inputs: []CascadePerInput,
};

pub const CascadeTable = struct {
    allocator: std.mem.Allocator,
    annotations: std.ArrayList(CascadeAnnotation) = .{},

    pub fn init(a: std.mem.Allocator) CascadeTable {
        return .{ .allocator = a };
    }

    pub fn deinit(self: *CascadeTable) void {
        for (self.annotations.items) |an| self.allocator.free(an.inputs);
        self.annotations.deinit(self.allocator);
    }

    pub fn annotate(
        self: *CascadeTable,
        node_id: graph_mod.NodeId,
        inputs: []const CascadePerInput,
    ) !void {
        const owned = try self.allocator.alloc(CascadePerInput, inputs.len);
        @memcpy(owned, inputs);
        try self.annotations.append(self.allocator, .{ .node_id = node_id, .inputs = owned });
    }

    pub fn findMut(self: *CascadeTable, node_id: graph_mod.NodeId) ?*CascadeAnnotation {
        for (self.annotations.items) |*an| {
            if (an.node_id == node_id) return an;
        }
        return null;
    }

    /// Auto-annotate any cascade_attention node in the graph with default
    /// placements: query follows input[0]'s placement, prefix KV = Replicated,
    /// suffix KV = Shard(batch-dim). This captures the "standard" cascade
    /// layout in plan §III P3.
    pub fn autoAnnotate(self: *CascadeTable, g: *const graph_mod.Graph) !void {
        for (g.nodes.items) |node| {
            if (node.op != .cascade_attention) continue;
            var inputs_buf: [5]CascadePerInput = undefined;
            const n = @min(node.inputs.len, inputs_buf.len);
            for (0..n) |i| {
                inputs_buf[i] = .{
                    .role = switch (i) {
                        0 => .query,
                        1 => .prefix_k,
                        2 => .prefix_v,
                        3 => .suffix_k,
                        4 => .suffix_v,
                        else => .query,
                    },
                    .placement = switch (i) {
                        0 => place_full.Placement.replicated(),
                        1, 2 => place_full.Placement.replicated(), // shared prefix
                        3, 4 => place_full.Placement{
                            .kind = .shard,
                            .tp_shard_dim = 0, // shard along batch
                            .tp_group = 1,
                        },
                        else => place_full.Placement.replicated(),
                    },
                };
            }
            try self.annotate(node.id, inputs_buf[0..n]);
        }
    }

    pub fn countAnnotations(self: *const CascadeTable) usize {
        return self.annotations.items.len;
    }
};

// ============================================================
// Tests
// ============================================================

test "cascade_placement: annotate stores per-input placements" {
    const a = std.testing.allocator;
    var tbl = CascadeTable.init(a);
    defer tbl.deinit();

    const inputs = [_]CascadePerInput{
        .{ .role = .query, .placement = place_full.Placement.replicated() },
        .{ .role = .prefix_k, .placement = place_full.Placement.replicated() },
        .{ .role = .suffix_k, .placement = place_full.Placement{ .kind = .shard, .tp_shard_dim = 0, .tp_group = 4 } },
    };
    try tbl.annotate(7, &inputs);
    const ann = tbl.findMut(7) orelse return error.NotFound;
    try std.testing.expectEqual(@as(usize, 3), ann.inputs.len);
    try std.testing.expectEqual(CascadeInputRole.query, ann.inputs[0].role);
    try std.testing.expectEqual(CascadeInputRole.suffix_k, ann.inputs[2].role);
    try std.testing.expectEqual(place_full.PlacementKind.shard, ann.inputs[2].placement.kind);
}

test "cascade_placement: autoAnnotate finds cascade_attention nodes" {
    const tensor = @import("../ir/tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 896 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const pk = try g.addValue(t, graph_mod.NONE, "%pk");
    const pv = try g.addValue(t, graph_mod.NONE, "%pv");
    const sk = try g.addValue(t, graph_mod.NONE, "%sk");
    const sv = try g.addValue(t, graph_mod.NONE, "%sv");
    _ = try g.addNode(
        .cascade_attention,
        .{ .n_heads = 14, .head_dim = 64 },
        &[_]graph_mod.ValueId{ q, pk, pv, sk, sv },
        &[_]tensor.TensorType{t},
    );

    var tbl = CascadeTable.init(a);
    defer tbl.deinit();
    try tbl.autoAnnotate(&g);
    try std.testing.expectEqual(@as(usize, 1), tbl.countAnnotations());

    const ann = tbl.findMut(0) orelse return error.NotFound;
    try std.testing.expectEqual(@as(usize, 5), ann.inputs.len);
    try std.testing.expectEqual(CascadeInputRole.query, ann.inputs[0].role);
    try std.testing.expectEqual(CascadeInputRole.suffix_v, ann.inputs[4].role);
    // Prefix KV = Replicated; suffix KV = Shard.
    try std.testing.expectEqual(place_full.PlacementKind.replicated, ann.inputs[1].placement.kind);
    try std.testing.expectEqual(place_full.PlacementKind.shard, ann.inputs[3].placement.kind);
    try std.testing.expectEqual(@as(i8, 0), ann.inputs[3].placement.tp_shard_dim);
}

test "cascade_placement: non-cascade nodes are skipped" {
    const tensor = @import("../ir/tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 896 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .attention,
        .{ .n_heads = 14, .head_dim = 64 },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );

    var tbl = CascadeTable.init(a);
    defer tbl.deinit();
    try tbl.autoAnnotate(&g);
    try std.testing.expectEqual(@as(usize, 0), tbl.countAnnotations());
}
