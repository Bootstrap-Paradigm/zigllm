// graph.zig — Value / Node / Graph: the SSA structure of Gr.
//
// Value = SSA edge carrying a TensorType + producer NodeId.
// Node = operator with inputs[] and outputs[].
// Graph = arena-allocated bag of nodes + values + weight bindings + entry.
//
// Ownership: a Graph owns an ArenaAllocator; all internal strings and slices
// borrow from it. deinit frees everything in one shot. This matches the
// short-lived compile-time lifetime of a Graph (build once, serialize to
// Manifest + DispatchPlan artifact, discard).

const std = @import("std");
const tensor = @import("tensor.zig");
const ops = @import("ops.zig");

pub const ValueId = u32;
pub const NodeId = u32;
pub const NONE: u32 = std.math.maxInt(u32);

pub const Value = struct {
    id: ValueId,
    ty: tensor.TensorType,
    producer: NodeId, // NONE for inputs / weight bindings
    name: []const u8, // e.g., "%3" or "@blk_0_attn_q_weight"
};

pub const Node = struct {
    id: NodeId,
    op: ops.Op,
    attrs: ops.OpAttrs,
    inputs: []ValueId,
    outputs: []ValueId,
    debug: []const u8 = "", // optional source location / layer tag
};

pub const WeightBinding = struct {
    symbol: []const u8, // e.g., "blk.0.attn_q.weight" or "model.layers.0.self_attn.q_proj.weight"
    value_id: ValueId,
};

pub const Graph = struct {
    arena: std.heap.ArenaAllocator,
    values: std.ArrayList(Value),
    nodes: std.ArrayList(Node),
    weights: std.ArrayList(WeightBinding),
    entry: NodeId = NONE,
    outputs: std.ArrayList(ValueId),
    logical_program_id: []const u8 = "",

    pub fn init(parent: std.mem.Allocator) Graph {
        return .{
            .arena = std.heap.ArenaAllocator.init(parent),
            .values = .{},
            .nodes = .{},
            .weights = .{},
            .outputs = .{},
        };
    }

    pub fn deinit(self: *Graph) void {
        const a = self.arena.allocator();
        self.values.deinit(a);
        self.nodes.deinit(a);
        self.weights.deinit(a);
        self.outputs.deinit(a);
        self.arena.deinit();
    }

    pub fn allocator(self: *Graph) std.mem.Allocator {
        return self.arena.allocator();
    }

    pub fn addValue(self: *Graph, ty: tensor.TensorType, producer: NodeId, name: []const u8) !ValueId {
        const a = self.allocator();
        const id: ValueId = @intCast(self.values.items.len);
        const owned_name = try a.dupe(u8, name);
        try self.values.append(a, .{ .id = id, .ty = ty, .producer = producer, .name = owned_name });
        return id;
    }

    /// Add a node with inputs, producing outputs of the supplied TensorTypes.
    /// Output names auto-generated "%N".
    pub fn addNode(
        self: *Graph,
        op: ops.Op,
        attrs: ops.OpAttrs,
        inputs: []const ValueId,
        output_tys: []const tensor.TensorType,
    ) !NodeId {
        const a = self.allocator();
        const node_id: NodeId = @intCast(self.nodes.items.len);

        const owned_inputs = try a.dupe(ValueId, inputs);
        const outs = try a.alloc(ValueId, output_tys.len);
        for (output_tys, 0..) |ty, i| {
            var buf: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "%{d}", .{self.values.items.len});
            outs[i] = try self.addValue(ty, node_id, name);
        }

        try self.nodes.append(a, .{
            .id = node_id,
            .op = op,
            .attrs = attrs,
            .inputs = owned_inputs,
            .outputs = outs,
        });
        return node_id;
    }

    pub fn bindWeight(self: *Graph, symbol: []const u8, value_id: ValueId) !void {
        const a = self.allocator();
        const sym = try a.dupe(u8, symbol);
        try self.weights.append(a, .{ .symbol = sym, .value_id = value_id });
    }

    pub fn setLogicalProgramId(self: *Graph, id: []const u8) !void {
        const a = self.allocator();
        self.logical_program_id = try a.dupe(u8, id);
    }

    pub fn markOutput(self: *Graph, v: ValueId) !void {
        try self.outputs.append(self.allocator(), v);
    }

    pub fn clone(self: *const Graph, parent_allocator: std.mem.Allocator) !Graph {
        var out = Graph.init(parent_allocator);
        errdefer out.deinit();

        var value_map = std.AutoHashMap(ValueId, ValueId).init(parent_allocator);
        defer value_map.deinit();

        if (self.logical_program_id.len > 0) {
            try out.setLogicalProgramId(self.logical_program_id);
        }

        for (self.values.items) |value| {
            if (value.producer != NONE) continue;
            const new_vid = try out.addValue(value.ty, NONE, value.name);
            try value_map.put(value.id, new_vid);
        }

        for (self.nodes.items) |node| {
            var inputs = try parent_allocator.alloc(ValueId, node.inputs.len);
            defer parent_allocator.free(inputs);
            for (node.inputs, 0..) |input, i| {
                inputs[i] = value_map.get(input) orelse return error.InvalidGraphClone;
            }

            var output_tys = try parent_allocator.alloc(tensor.TensorType, node.outputs.len);
            defer parent_allocator.free(output_tys);
            for (node.outputs, 0..) |output, i| {
                output_tys[i] = self.getValue(output).ty;
            }

            const new_nid = try out.addNode(node.op, node.attrs, inputs, output_tys);
            if (node.debug.len > 0) {
                out.nodes.items[new_nid].debug = try out.allocator().dupe(u8, node.debug);
            }
            for (node.outputs, 0..) |old_out, i| {
                const new_out = out.nodes.items[new_nid].outputs[i];
                out.values.items[new_out].name = try out.allocator().dupe(u8, self.getValue(old_out).name);
                try value_map.put(old_out, new_out);
            }
        }

        out.entry = self.entry;
        for (self.weights.items) |weight| {
            const mapped = value_map.get(weight.value_id) orelse return error.InvalidGraphClone;
            try out.bindWeight(weight.symbol, mapped);
        }
        for (self.outputs.items) |output| {
            const mapped = value_map.get(output) orelse return error.InvalidGraphClone;
            try out.markOutput(mapped);
        }
        return out;
    }

    pub fn getValue(self: *const Graph, id: ValueId) Value {
        return self.values.items[id];
    }

    pub fn getNode(self: *const Graph, id: NodeId) Node {
        return self.nodes.items[id];
    }

    pub fn nodeCount(self: *const Graph) usize {
        return self.nodes.items.len;
    }

    pub fn valueCount(self: *const Graph) usize {
        return self.values.items.len;
    }
};

test "Graph build: tiny 2-op pipeline" {
    const a = std.testing.allocator;
    var g = Graph.init(a);
    defer g.deinit();

    const t_hidden = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t_weight = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 2048 }), .f16, .weight);
    const t_out = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2048 }), .f16, .activation);

    const x = try g.addValue(t_hidden, NONE, "%input");
    const w = try g.addValue(t_weight, NONE, "@weight");
    try g.bindWeight("model.layers.0.linear.weight", w);

    const mm = try g.addNode(.matmul, .{}, &[_]ValueId{ x, w }, &[_]tensor.TensorType{t_out});

    try g.markOutput(g.getNode(mm).outputs[0]);
    try g.setLogicalProgramId("test_prog_v1");

    try std.testing.expectEqual(@as(usize, 1), g.nodeCount());
    try std.testing.expectEqual(@as(usize, 3), g.valueCount()); // x + w + matmul output
    try std.testing.expectEqual(@as(usize, 1), g.weights.items.len);
    try std.testing.expectEqualStrings("test_prog_v1", g.logical_program_id);
}

test "Graph clone preserves structure, outputs, weights, and debug" {
    const a = std.testing.allocator;
    var g = Graph.init(a);
    defer g.deinit();

    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 3, 4 }), .f16, .activation);
    const t_mid = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 3, 2, 4 }), .f16, .activation);
    const x = try g.addValue(t_in, NONE, "%input");
    const w = try g.addValue(t_in, NONE, "@weight");
    try g.bindWeight("model.weight", w);
    const t = try g.addNode(
        .transpose,
        .{ .perm_rank = 3, .perm = .{ 1, 0, 2, 0, 0, 0 } },
        &[_]ValueId{x},
        &[_]tensor.TensorType{t_mid},
    );
    g.nodes.items[t].debug = try g.allocator().dupe(u8, "dbg.transpose");
    const add = try g.addNode(
        .add,
        .{},
        &[_]ValueId{ g.getNode(t).outputs[0], w },
        &[_]tensor.TensorType{t_mid},
    );
    try g.markOutput(g.getNode(add).outputs[0]);
    g.entry = t;
    try g.setLogicalProgramId("clone.test");

    var copy = try g.clone(a);
    defer copy.deinit();

    try std.testing.expectEqual(g.nodeCount(), copy.nodeCount());
    try std.testing.expectEqual(g.valueCount(), copy.valueCount());
    try std.testing.expectEqual(g.entry, copy.entry);
    try std.testing.expectEqualStrings(g.logical_program_id, copy.logical_program_id);
    try std.testing.expectEqual(@as(usize, 1), copy.weights.items.len);
    try std.testing.expectEqualStrings("model.weight", copy.weights.items[0].symbol);
    try std.testing.expectEqual(@as(usize, 1), copy.outputs.items.len);
    try std.testing.expectEqual(copy.getNode(0).op, g.getNode(0).op);
    try std.testing.expectEqual(copy.getNode(1).op, g.getNode(1).op);
    try std.testing.expectEqualStrings("dbg.transpose", copy.getNode(0).debug);
    try std.testing.expectEqualSlices(
        u8,
        g.getValue(g.getNode(add).outputs[0]).name,
        copy.getValue(copy.outputs.items[0]).name,
    );
}
