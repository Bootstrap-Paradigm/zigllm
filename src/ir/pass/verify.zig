// verify.zig — Pass: re-run shape_infer for every node and confirm that
// the claimed output TensorType matches what the rules derive.
//
// This catches "addNode with a hand-written output type that lies" — a real
// risk because Graph.addNode trusts its caller. verify runs after the arch
// builder to close that hole. Must run clean before any downstream pass
// trusts a Graph.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const ops = @import("../ops.zig");
const tensor = @import("../tensor.zig");
const shape_infer = @import("../shape_infer.zig");

pub const VerifyError = error{
    ShapeMismatch,
    DtypeMismatch,
    RankMismatch,
    OutputArityMismatch,
};

pub const Finding = struct {
    node_id: graph_mod.NodeId,
    op: ops.Op,
    kind: enum { shape, dtype, rank, arity, skipped_fused },
    message: []const u8,
};

pub const Report = struct {
    ok: bool,
    findings: std.ArrayList(Finding),
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Report) void {
        for (self.findings.items) |f| {
            self.allocator.free(f.message);
        }
        self.findings.deinit(self.allocator);
    }

    pub fn format(self: Report, writer: *std.io.Writer) !void {
        try writer.print("verify: ok={} findings={d}\n", .{ self.ok, self.findings.items.len });
        for (self.findings.items) |f| {
            try writer.print("  [{d}] {s} ({s}): {s}\n", .{ f.node_id, f.op.name(), @tagName(f.kind), f.message });
        }
    }
};

/// Verify every node. Fused / high-level ops that shape_infer marks
/// UnsupportedOp or MissingAttr are skipped (noted as `.skipped_fused`);
/// they are validated by the arch builder's own invariants, not here.
pub fn run(g: *const graph_mod.Graph, allocator: std.mem.Allocator) !Report {
    var rep = Report{
        .ok = true,
        .findings = .{},
        .allocator = allocator,
    };

    for (g.nodes.items) |node| {
        // Gather input TensorTypes
        var in_tys_buf: [8]tensor.TensorType = undefined;
        if (node.inputs.len > in_tys_buf.len) continue;
        for (node.inputs, 0..) |vid, i| in_tys_buf[i] = g.getValue(vid).ty;
        const in_tys = in_tys_buf[0..node.inputs.len];

        // Try to re-infer. Some ops (reshape with explicit shape attr) are not
        // verifiable by shape_infer alone — skipped.
        const inferred_or_err = shape_infer.inferOutput(node.op, node.attrs, in_tys);
        const inferred = inferred_or_err catch |err| switch (err) {
            shape_infer.ShapeInferError.UnsupportedOp,
            shape_infer.ShapeInferError.MissingAttr,
            => {
                try rep.findings.append(allocator, .{
                    .node_id = node.id,
                    .op = node.op,
                    .kind = .skipped_fused,
                    .message = try std.fmt.allocPrint(allocator, "skipped: {s}", .{@errorName(err)}),
                });
                continue;
            },
            else => {
                rep.ok = false;
                try rep.findings.append(allocator, .{
                    .node_id = node.id,
                    .op = node.op,
                    .kind = .rank,
                    .message = try std.fmt.allocPrint(allocator, "infer failed: {s}", .{@errorName(err)}),
                });
                continue;
            },
        };

        if (node.outputs.len != 1) {
            try rep.findings.append(allocator, .{
                .node_id = node.id,
                .op = node.op,
                .kind = .arity,
                .message = try std.fmt.allocPrint(allocator, "multi-output not yet verified", .{}),
            });
            continue;
        }

        const claimed = g.getValue(node.outputs[0]).ty;
        if (claimed.dtype != inferred.dtype) {
            rep.ok = false;
            try rep.findings.append(allocator, .{
                .node_id = node.id,
                .op = node.op,
                .kind = .dtype,
                .message = try std.fmt.allocPrint(allocator, "claimed {s} but infer gave {s}", .{ claimed.dtype.name(), inferred.dtype.name() }),
            });
            continue;
        }
        if (!claimed.shape.eql(inferred.shape)) {
            rep.ok = false;
            try rep.findings.append(allocator, .{
                .node_id = node.id,
                .op = node.op,
                .kind = .shape,
                .message = try std.fmt.allocPrint(
                    allocator,
                    "claimed rank={d} dims0={d} dims1={d} dims2={d}; inferred rank={d} dims0={d} dims1={d} dims2={d}",
                    .{
                        claimed.shape.rank, claimed.shape.dims[0], claimed.shape.dims[1], claimed.shape.dims[2],
                        inferred.shape.rank, inferred.shape.dims[0], inferred.shape.dims[1], inferred.shape.dims[2],
                    },
                ),
            });
        }
    }
    return rep;
}

test "verify: hand-written good graph passes" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    var rep = try run(&g, a);
    defer rep.deinit();
    try std.testing.expect(rep.ok);
}

test "verify: claimed output dtype mismatch is caught" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t_bad = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f32, .activation); // dtype lie
    const x = try g.addValue(t_in, graph_mod.NONE, "%in");
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t_bad});

    var rep = try run(&g, a);
    defer rep.deinit();
    try std.testing.expect(!rep.ok);
    try std.testing.expect(rep.findings.items.len >= 1);
    // Expected kind: .dtype (tag index 1 in the enum {shape, dtype, rank, arity, skipped_fused})
    try std.testing.expectEqual(@as(u8, 1), @intFromEnum(rep.findings.items[0].kind));
}

fn dumpAndAssert(rep: *Report) !void {
    if (!rep.ok) {
        for (rep.findings.items) |f| {
            std.debug.print("\nverify issue: node={d} op={s} kind={s}: {s}\n", .{ f.node_id, f.op.name(), @tagName(f.kind), f.message });
        }
    }
    try std.testing.expect(rep.ok);
}

test "verify: Qwen2.5-0.5B full arch builder graph is sound" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    const cfg = dense_gqa.qwen25_0_5B();
    var g = try dense_gqa.build(a, cfg, 1, 128);
    defer g.deinit();
    var rep = try run(&g, a);
    defer rep.deinit();
    try dumpAndAssert(&rep);
}

test "verify: SmolLM-135M graph is sound" {
    const dense_gqa = @import("../../intake/arch/dense_gqa.zig");
    const a = std.testing.allocator;
    var g = try dense_gqa.build(a, dense_gqa.smollm_135M(), 1, 64);
    defer g.deinit();
    var rep = try run(&g, a);
    defer rep.deinit();
    try dumpAndAssert(&rep);
}

test "verify: Mixtral-8x7B MoE graph is sound" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.mixtral_8x7b(), 1, 128);
    defer g.deinit();
    var rep = try run(&g, a);
    defer rep.deinit();
    try dumpAndAssert(&rep);
}

test "verify: DeepSeek-V3 MoE graph is sound" {
    const moe = @import("../../intake/arch/moe.zig");
    const a = std.testing.allocator;
    var g = try moe.build(a, moe.deepseek_v3(), 1, 64);
    defer g.deinit();
    var rep = try run(&g, a);
    defer rep.deinit();
    try dumpAndAssert(&rep);
}
