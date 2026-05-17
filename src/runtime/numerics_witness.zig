const std = @import("std");
const graph_mod = @import("../ir/graph.zig");
const tensor = @import("../ir/tensor.zig");
const family_mod = @import("../ir/family_witness.zig");
const ops = @import("../ir/ops.zig");

pub const DerivationSource = enum {
    op_derived,
    family_derived,
    declared_contract,
};

pub const ToleranceClass = enum {
    exact,
    floating_stable,
    reduction_sensitive,
    opaque_backend,
};

pub const NumericsWitness = struct {
    input_dtype: tensor.DType,
    output_dtype: tensor.DType,
    accumulation_dtype: tensor.DType,
    deterministic: bool,
    stable_reduction_order: bool,
    tolerance_class: ToleranceClass,
    source: DerivationSource = .family_derived,

    pub fn fromNode(g: *const graph_mod.Graph, node_id: graph_mod.NodeId) !NumericsWitness {
        const node = g.getNode(node_id);
        if (node.outputs.len == 0) return error.NodeHasNoOutputs;

        const out_ty = g.getValue(node.outputs[0]).ty;
        const in_ty = if (node.inputs.len > 0) g.getValue(node.inputs[0]).ty else out_ty;
        const family = family_mod.FamilyWitness.fromNode(g, node_id);

        const deterministic = switch (family.effect()) {
            .pure, .async_launch => switch (family) {
                .collective, .opaque_effectful => false,
                else => true,
            },
            .reads_external_state, .writes_external_state => false,
            .host_callback, .collective_barrier, .may_rollback, .nondeterministic => false,
        };

        const stable_order = switch (family) {
            .decode_lane => false,
            .contraction, .reduction, .attention, .collective, .moe_router, .opaque_effectful => false,
            .pointwise, .permutation => true,
            .datadep => |w| w.dense_ordinary,
        };

        const tolerance: ToleranceClass = switch (family) {
            .opaque_effectful => .opaque_backend,
            else => if (!stable_order or !deterministic) .reduction_sensitive else if (in_ty.dtype.isFloat() or out_ty.dtype.isFloat()) .floating_stable else .exact,
        };

        return .{
            .input_dtype = in_ty.dtype,
            .output_dtype = out_ty.dtype,
            .accumulation_dtype = defaultAccumulationDType(node.op, in_ty.dtype),
            .deterministic = deterministic,
            .stable_reduction_order = stable_order,
            .tolerance_class = tolerance,
        };
    }

    pub fn compatibleWith(self: NumericsWitness, required: NumericsWitness) bool {
        if (self.input_dtype != required.input_dtype) return false;
        if (self.output_dtype != required.output_dtype) return false;
        if (precisionRank(self.accumulation_dtype) < precisionRank(required.accumulation_dtype)) return false;
        if (required.deterministic and !self.deterministic) return false;
        if (required.stable_reduction_order and !self.stable_reduction_order) return false;
        if (toleranceRank(self.tolerance_class) > toleranceRank(required.tolerance_class)) return false;
        return true;
    }
};

fn defaultAccumulationDType(op: ops.Op, input_dtype: tensor.DType) tensor.DType {
    return switch (op.mathKind()) {
        .contraction, .reduction, .fused => switch (input_dtype) {
            .f16, .bf16, .q4_0, .q4_k, .q5_k, .q8_0, .q8_k => .f32,
            else => input_dtype,
        },
        else => input_dtype,
    };
}

fn precisionRank(dtype: tensor.DType) u8 {
    return switch (dtype) {
        .bool_ => 0,
        .i8, .u8, .q4_0, .q4_k, .q5_k, .q8_0, .q8_k => 1,
        .f16, .bf16, .i16, .u16 => 2,
        .f32, .i32, .u32 => 3,
        .f64, .i64, .u64 => 4,
    };
}

fn toleranceRank(t: ToleranceClass) u8 {
    return switch (t) {
        .exact => 0,
        .floating_stable => 1,
        .reduction_sensitive => 2,
        .opaque_backend => 3,
    };
}

test "numerics_witness gives f16 matmul f32 accumulation and reduction-sensitive tolerance" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t_in = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t_w = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 1024 }), .f16, .weight);
    const t_out = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 1024 }), .f16, .activation);

    const x = try g.addValue(t_in, graph_mod.NONE, "%x");
    const w = try g.addValue(t_w, graph_mod.NONE, "@w");
    const node_id = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, w }, &[_]tensor.TensorType{t_out});

    const witness = try NumericsWitness.fromNode(&g, node_id);
    try std.testing.expectEqual(tensor.DType.f16, witness.input_dtype);
    try std.testing.expectEqual(tensor.DType.f16, witness.output_dtype);
    try std.testing.expectEqual(tensor.DType.f32, witness.accumulation_dtype);
    try std.testing.expect(witness.deterministic);
    try std.testing.expect(!witness.stable_reduction_order);
    try std.testing.expectEqual(ToleranceClass.reduction_sensitive, witness.tolerance_class);
}

test "numerics_witness keeps pointwise float ops stable" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f32, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const witness = try NumericsWitness.fromNode(&g, node_id);
    try std.testing.expectEqual(tensor.DType.f32, witness.accumulation_dtype);
    try std.testing.expect(witness.deterministic);
    try std.testing.expect(witness.stable_reduction_order);
    try std.testing.expectEqual(ToleranceClass.floating_stable, witness.tolerance_class);
}

test "numerics_witness marks custom opaque as opaque-backend numerics" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 8, 64 }), .f32, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.custom_opaque, .{ .custom_name = "black_box" }, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const witness = try NumericsWitness.fromNode(&g, node_id);
    try std.testing.expect(!witness.deterministic);
    try std.testing.expect(!witness.stable_reduction_order);
    try std.testing.expectEqual(ToleranceClass.opaque_backend, witness.tolerance_class);
}

test "numerics_witness compatibility requires sufficient precision and determinism" {
    const candidate = NumericsWitness{
        .input_dtype = .f16,
        .output_dtype = .f16,
        .accumulation_dtype = .f32,
        .deterministic = true,
        .stable_reduction_order = false,
        .tolerance_class = .reduction_sensitive,
    };
    const weaker_requirement = NumericsWitness{
        .input_dtype = .f16,
        .output_dtype = .f16,
        .accumulation_dtype = .f16,
        .deterministic = true,
        .stable_reduction_order = false,
        .tolerance_class = .reduction_sensitive,
    };
    const stronger_requirement = NumericsWitness{
        .input_dtype = .f16,
        .output_dtype = .f16,
        .accumulation_dtype = .f16,
        .deterministic = true,
        .stable_reduction_order = true,
        .tolerance_class = .reduction_sensitive,
    };

    try std.testing.expect(candidate.compatibleWith(weaker_requirement));
    try std.testing.expect(!candidate.compatibleWith(stronger_requirement));
}
