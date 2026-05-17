// auto_lower.zig — Pre-placement op rewrites that canonicalize ops based
// on the active Mesh. Pure graph-to-graph pass.
//
// Rules so far:
//   ring_attention @ CP=1      → flash_attention           (degenerate ring)
//   flash_decoding @ kv_split=1 → flash_attention         (degenerate split)
//   paged_attention @ seq < paged_block_size → attention  (no paging needed)
//
// Runs BEFORE classify/place_full so downstream passes see canonical ops.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const ops = @import("../ops.zig");
const mesh_mod = @import("../mesh.zig");

pub const LowerReport = struct {
    ring_to_flash: u32 = 0,
    flashdec_to_flash: u32 = 0,
    paged_to_plain: u32 = 0,

    pub fn total(self: LowerReport) u32 {
        return self.ring_to_flash + self.flashdec_to_flash + self.paged_to_plain;
    }
};

pub fn run(g: *graph_mod.Graph, mesh: mesh_mod.Mesh) LowerReport {
    var rep = LowerReport{};
    for (g.nodes.items) |*node| {
        switch (node.op) {
            .ring_attention => {
                if (mesh.cp <= 1) {
                    node.op = .flash_attention;
                    node.attrs.requires_cp = false;
                    rep.ring_to_flash += 1;
                }
            },
            .flash_decoding => {
                if (node.attrs.kv_split_count <= 1) {
                    node.op = .flash_attention;
                    node.attrs.kv_split_count = 0;
                    rep.flashdec_to_flash += 1;
                }
            },
            .paged_attention, .paged_attention_v2 => {
                // If attention's effective seq fits in one block, paging is overhead.
                // We approximate via attrs.window_size (non-zero means an upper
                // seq bound is known) < paged_block_size.
                const blk_size = if (node.attrs.paged_block_size == 0) @as(u32, 16) else node.attrs.paged_block_size;
                if (node.attrs.window_size > 0 and node.attrs.window_size < blk_size) {
                    node.op = .attention;
                    rep.paged_to_plain += 1;
                }
            },
            else => {},
        }
    }
    return rep;
}

// ============================================================
// Tests
// ============================================================

test "auto_lower: ring_attention at CP=1 lowers to flash_attention" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 896 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .ring_attention,
        .{ .n_heads = 14, .n_kv_heads = 2, .head_dim = 64, .requires_cp = true },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );

    const rep = run(&g, .{ .cp = 1 });
    try std.testing.expectEqual(@as(u32, 1), rep.ring_to_flash);
    try std.testing.expectEqual(ops.Op.flash_attention, g.nodes.items[0].op);
    try std.testing.expect(!g.nodes.items[0].attrs.requires_cp);
}

test "auto_lower: ring_attention at CP>1 is preserved" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 896 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .ring_attention,
        .{ .n_heads = 14, .n_kv_heads = 2, .head_dim = 64, .requires_cp = true },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );

    const rep = run(&g, .{ .cp = 4 });
    try std.testing.expectEqual(@as(u32, 0), rep.ring_to_flash);
    try std.testing.expectEqual(ops.Op.ring_attention, g.nodes.items[0].op);
}

test "auto_lower: flash_decoding at split=1 lowers" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 128, 896 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .flash_decoding,
        .{ .n_heads = 14, .head_dim = 64, .kv_split_count = 1 },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );

    const rep = run(&g, .{});
    try std.testing.expectEqual(@as(u32, 1), rep.flashdec_to_flash);
    try std.testing.expectEqual(ops.Op.flash_attention, g.nodes.items[0].op);
}

test "auto_lower: paged_attention with tiny window lowers to plain" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 8, 896 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(
        .paged_attention,
        .{ .n_heads = 14, .head_dim = 64, .window_size = 8, .paged_block_size = 16 },
        &[_]graph_mod.ValueId{x},
        &[_]tensor.TensorType{t},
    );

    const rep = run(&g, .{});
    try std.testing.expectEqual(@as(u32, 1), rep.paged_to_plain);
    try std.testing.expectEqual(ops.Op.attention, g.nodes.items[0].op);
}

test "auto_lower: report.total sums rewrites" {
    const rep = LowerReport{ .ring_to_flash = 3, .flashdec_to_flash = 2, .paged_to_plain = 1 };
    try std.testing.expectEqual(@as(u32, 6), rep.total());
}
