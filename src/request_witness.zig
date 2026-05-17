const std = @import("std");
const graph_mod = @import("ir/graph.zig");
const tensor = @import("ir/tensor.zig");
const ops = @import("ir/ops.zig");
const family_mod = @import("ir/family_witness.zig");
const numerics_mod = @import("runtime/numerics_witness.zig");

pub const RequestPhase = enum {
    prefill,
    decode,
    verify,
};

pub const RequestClass = enum {
    ordinary_dense,
    frontier_effectful,
    distributed,
    custom_opaque,
};

pub const ShapeWitness = struct {
    input_rank: u8,
    output_rank: u8,
    batch: ?u32,
    seq: ?u32,
    has_dynamic_dims: bool,
};

pub const BucketWitness = struct {
    request_batch: u32,
    request_seq: u32,
    bucket_batch: u32,
    bucket_seq: u32,
    exact: bool,
};

pub const EffectRequirements = struct {
    strongest_effect: ops.EffectKind,
    needs_external_state: bool = false,
    needs_collective: bool = false,
    needs_host_callback: bool = false,
    may_rollback: bool = false,
    nondeterministic: bool = false,
};

pub const PartitionRequirements = struct {
    requires_mesh: bool = false,
    requires_process_isolation: bool = false,
    tp_group: u8 = 0,
};

pub const RequestWitness = struct {
    logical_program_id: []const u8,
    node_id: graph_mod.NodeId,
    phase: RequestPhase,
    request_class: RequestClass,
    shape: ShapeWitness,
    bucket: ?BucketWitness = null,
    family: family_mod.FamilyWitness,
    numerics: numerics_mod.NumericsWitness,
    effects: EffectRequirements,
    partition: PartitionRequirements,
    fingerprint_hash: ?u64 = null,

    pub fn fromNode(g: *const graph_mod.Graph, node_id: graph_mod.NodeId, phase: RequestPhase) !RequestWitness {
        const node = g.getNode(node_id);
        const family = family_mod.FamilyWitness.fromNode(g, node_id);
        const numerics = try numerics_mod.NumericsWitness.fromNode(g, node_id);
        const shape = deriveShapeWitness(g, node);
        const partition = PartitionRequirements{
            .requires_mesh = family.requiresMesh() or node.attrs.requires_cp or node.attrs.tp_group > 0,
            .requires_process_isolation = family.isCustomOpaque(),
            .tp_group = node.attrs.tp_group,
        };
        const effects = EffectRequirements{
            .strongest_effect = family.effect(),
            .needs_external_state = switch (family.effect()) {
                .reads_external_state, .writes_external_state => true,
                else => false,
            },
            .needs_collective = family.effect() == .collective_barrier,
            .needs_host_callback = family.effect() == .host_callback,
            .may_rollback = family.effect() == .may_rollback,
            .nondeterministic = family.effect() == .nondeterministic,
        };

        const request_class: RequestClass = if (partition.requires_process_isolation)
            .custom_opaque
        else if (partition.requires_mesh)
            .distributed
        else if (family.isOrdinaryDenseEligible())
            .ordinary_dense
        else
            .frontier_effectful;

        return .{
            .logical_program_id = if (g.logical_program_id.len > 0) g.logical_program_id else "<anonymous_program>",
            .node_id = node_id,
            .phase = phase,
            .request_class = request_class,
            .shape = shape,
            .family = family,
            .numerics = numerics,
            .effects = effects,
            .partition = partition,
        };
    }

    pub fn withFingerprintHash(self: RequestWitness, fingerprint_hash: u64) RequestWitness {
        var copy = self;
        copy.fingerprint_hash = fingerprint_hash;
        return copy;
    }
};

fn deriveShapeWitness(g: *const graph_mod.Graph, node: graph_mod.Node) ShapeWitness {
    const out_ty = if (node.outputs.len > 0) g.getValue(node.outputs[0]).ty else tensor.TensorType.init(tensor.Shape.init(&[_]i64{}), .f32, .activation);
    const in_ty = if (node.inputs.len > 0) g.getValue(node.inputs[0]).ty else out_ty;

    const primary = if (node.inputs.len > 0) in_ty else out_ty;
    const batch = if (primary.shape.rank > 0 and primary.shape.dims[0] != tensor.DYNAMIC)
        @as(?u32, @intCast(primary.shape.dims[0]))
    else
        null;
    const seq = if (primary.shape.rank > 1 and primary.shape.dims[1] != tensor.DYNAMIC)
        @as(?u32, @intCast(primary.shape.dims[1]))
    else
        null;

    return .{
        .input_rank = in_ty.shape.rank,
        .output_rank = out_ty.shape.rank,
        .batch = batch,
        .seq = seq,
        .has_dynamic_dims = in_ty.shape.hasDynamic() or out_ty.shape.hasDynamic(),
    };
}

test "request_witness derives ordinary dense request truth from flash attention node" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");
    try g.setLogicalProgramId("qwen_dense");

    const node_id = try g.addNode(.flash_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});
    const witness = try RequestWitness.fromNode(&g, node_id, .decode);

    try std.testing.expectEqual(RequestClass.ordinary_dense, witness.request_class);
    try std.testing.expectEqual(@as(?u32, 1), witness.shape.batch);
    try std.testing.expectEqual(@as(?u32, 64), witness.shape.seq);
    try std.testing.expectEqualStrings("qwen_dense", witness.logical_program_id);
    try std.testing.expect(!witness.partition.requires_mesh);
    try std.testing.expect(!witness.partition.requires_process_isolation);
}

test "request_witness keeps paged attention on explicit frontier lane" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");

    const node_id = try g.addNode(.paged_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});
    const witness = try RequestWitness.fromNode(&g, node_id, .decode);

    try std.testing.expectEqual(RequestClass.frontier_effectful, witness.request_class);
    try std.testing.expect(witness.effects.needs_external_state);
    try std.testing.expect(!witness.partition.requires_process_isolation);
}

test "request_witness marks custom opaque requests as isolation-requiring" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 16 }), .f32, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.custom_opaque, .{ .custom_name = "dangerous_op" }, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    const witness = try RequestWitness.fromNode(&g, node_id, .prefill);

    try std.testing.expectEqual(RequestClass.custom_opaque, witness.request_class);
    try std.testing.expect(witness.partition.requires_process_isolation);
    try std.testing.expect(witness.effects.nondeterministic);
}

test "request_witness marks collectives as distributed requests" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 8, 128 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.all_reduce, .{ .tp_group = 4 }, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    const witness = try RequestWitness.fromNode(&g, node_id, .decode);

    try std.testing.expectEqual(RequestClass.distributed, witness.request_class);
    try std.testing.expect(witness.partition.requires_mesh);
    try std.testing.expect(witness.effects.needs_collective);
}
