// classify.zig — Pass #1: assign Algebraic Signature to each node.
//
// Algebraic Signature (127_kernel_algebra_compiler.md:116-139): a string of
// 5-case chars (C/R/P/T/D/F) representing the op's math kind. Greedy longest
// prefix match in PCKC registry finds the best candidate kernel family.
//
// This pass is pure function over Graph. Output = signature per node, plus
// the graph's global signature (concatenation of node sig chars in topo order).
// Doesn't mutate Graph (classify is information, not rewrite).

const std = @import("std");
const graph_mod = @import("../graph.zig");
const ops = @import("../ops.zig");
const family_mod = @import("../family_witness.zig");

pub const ClassifyResult = struct {
    per_node: []const u8, // per_node[i] = sig char for node i
    per_node_family: []const family_mod.FamilyWitness, // family witness per node
    global_signature: []const u8, // all chars joined in node order
    allocator: std.mem.Allocator,

    pub fn deinit(self: *ClassifyResult) void {
        self.allocator.free(self.per_node);
        self.allocator.free(self.per_node_family);
        self.allocator.free(self.global_signature);
    }
};

pub fn run(g: *const graph_mod.Graph, allocator: std.mem.Allocator) !ClassifyResult {
    const per_node = try allocator.alloc(u8, g.nodes.items.len);
    const per_node_family = try allocator.alloc(family_mod.FamilyWitness, g.nodes.items.len);
    const global = try allocator.alloc(u8, g.nodes.items.len);
    for (g.nodes.items, 0..) |node, i| {
        const c = node.op.sigChar();
        per_node[i] = c;
        per_node_family[i] = family_mod.FamilyWitness.fromNode(g, node.id);
        global[i] = c;
    }
    return .{
        .per_node = per_node,
        .per_node_family = per_node_family,
        .global_signature = global,
        .allocator = allocator,
    };
}

test "classify assigns signature chars" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");

    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    var res = try run(&g, a);
    defer res.deinit();
    try std.testing.expectEqualStrings("RCP", res.global_signature);
    try std.testing.expectEqual(@as(u8, 'R'), res.per_node[0]);
    try std.testing.expectEqual(@as(u8, 'C'), res.per_node[1]);
    try std.testing.expectEqual(@as(u8, 'P'), res.per_node[2]);
    try std.testing.expectEqualStrings("reduction", res.per_node_family[0].kindName());
    try std.testing.expectEqualStrings("contraction", res.per_node_family[1].kindName());
    try std.testing.expectEqualStrings("pointwise", res.per_node_family[2].kindName());
}

test "classify preserves same signature char while separating family witnesses" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");

    _ = try g.addNode(.flash_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});
    _ = try g.addNode(.paged_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});

    var res = try run(&g, a);
    defer res.deinit();

    try std.testing.expectEqualStrings("FF", res.global_signature);
    try std.testing.expectEqualStrings("attention", res.per_node_family[0].kindName());
    try std.testing.expectEqualStrings("opaque_effectful", res.per_node_family[1].kindName());
}
