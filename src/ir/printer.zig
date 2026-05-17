// printer.zig — MLIR-style text dump of ir.Graph.
//
// Output roughly resembles linalg MLIR so humans can compare against upstream
// IREE produces. Used by --dump-ir=<stage> debug output.
//
// Example:
//   logical_program_id: "qwen2_0_5b_v1"
//   weights:
//     @blk_0_attn_q = %w0 : tensor<[896x896]xf16:weight>
//   %0 = input : tensor<[4x128x896]xf16:activation>
//   %1 = rms_norm(%0) : tensor<[4x128x896]xf16:activation>
//   %2 = matmul(%1, %w0) : tensor<[4x128x896]xf16:activation>

const std = @import("std");
const graph_mod = @import("graph.zig");
const tensor = @import("tensor.zig");
const ops = @import("ops.zig");

pub fn dump(g: *const graph_mod.Graph, writer: anytype) !void {
    try writer.print("// logical_program_id: {s}\n", .{g.logical_program_id});
    try writer.writeAll("// weights:\n");
    for (g.weights.items) |wb| {
        const v = g.getValue(wb.value_id);
        try writer.print("//   @{s} = {s} : {f}\n", .{ wb.symbol, v.name, v.ty });
    }
    try writer.writeAll("// body:\n");
    for (g.nodes.items) |node| {
        try printNode(g, node, writer);
    }
    if (g.outputs.items.len > 0) {
        try writer.writeAll("// outputs: ");
        for (g.outputs.items, 0..) |oid, i| {
            if (i > 0) try writer.writeAll(", ");
            const v = g.getValue(oid);
            try writer.print("{s}", .{v.name});
        }
        try writer.writeByte('\n');
    }
}

fn printNode(g: *const graph_mod.Graph, node: graph_mod.Node, writer: anytype) !void {
    // Outputs
    for (node.outputs, 0..) |oid, i| {
        if (i > 0) try writer.writeAll(", ");
        try writer.print("{s}", .{g.getValue(oid).name});
    }
    try writer.writeAll(" = ");
    try writer.writeAll(node.op.name());
    // Attrs
    try writer.writeByte('[');
    try writer.print("kind={s}", .{@tagName(node.op.mathKind())});
    if (node.op == .rms_norm or node.op == .layer_norm) {
        try writer.print(", eps={e:.3}", .{node.attrs.eps});
    }
    if (node.op == .attention or node.op == .flash_attention) {
        try writer.print(", n_heads={d}, n_kv={d}, head_dim={d}, causal={}", .{ node.attrs.n_heads, node.attrs.n_kv_heads, node.attrs.head_dim, node.attrs.causal });
    }
    if (node.op == .matmul or node.op == .batch_matmul) {
        if (node.attrs.transpose_a) try writer.writeAll(", trans_a=1");
        if (node.attrs.transpose_b) try writer.writeAll(", trans_b=1");
    }
    if (node.op == .transpose and node.attrs.perm_rank > 0) {
        try writer.writeAll(", perm=[");
        for (node.attrs.permutationSlice(), 0..) |axis, i| {
            if (i > 0) try writer.writeAll(",");
            try writer.print("{d}", .{axis});
        }
        try writer.writeByte(']');
    }
    if (node.op == .reshape and node.attrs.reshape_rank > 0) {
        try writer.writeAll(", shape=[");
        for (node.attrs.reshapeDimsSlice(), 0..) |dim, i| {
            if (i > 0) try writer.writeAll("x");
            try writer.print("{d}", .{dim});
        }
        try writer.writeByte(']');
    }
    try writer.writeByte(']');
    // Inputs
    try writer.writeByte('(');
    for (node.inputs, 0..) |vid, i| {
        if (i > 0) try writer.writeAll(", ");
        try writer.writeAll(g.getValue(vid).name);
    }
    try writer.writeByte(')');
    // Output types
    try writer.writeAll(" : ");
    for (node.outputs, 0..) |oid, i| {
        if (i > 0) try writer.writeAll(", ");
        try writer.print("{f}", .{g.getValue(oid).ty});
    }
    try writer.writeByte('\n');
}

test "printer dumps a tiny graph" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t_w = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 2048 }), .f16, .weight);
    const t_out = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 2048 }), .f16, .activation);

    const x = try g.addValue(t_in, graph_mod.NONE, "%in");
    const w = try g.addValue(t_w, graph_mod.NONE, "@w0");
    try g.bindWeight("model.linear.weight", w);
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, w }, &[_]tensor.TensorType{t_out});
    try g.setLogicalProgramId("tiny_v1");

    var buf: [1024]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try dump(&g, fbs.writer());
    const txt = fbs.getWritten();
    try std.testing.expect(std.mem.indexOf(u8, txt, "logical_program_id: tiny_v1") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "matmul[kind=contraction]") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "@w0") != null);
}
