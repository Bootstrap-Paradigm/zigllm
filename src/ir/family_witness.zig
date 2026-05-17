const std = @import("std");
const graph_mod = @import("graph.zig");
const ops = @import("ops.zig");

pub const ProofStyle = enum {
    op_derived,
    named_opaque_contract,
    custom_opaque_contract,
    request_surface,
};

pub const AttentionVariant = enum {
    standard,
    flash,
    sliding_window,
    flash_decoding,
    mla,
};

pub const CollectiveVariant = enum {
    all_reduce,
    all_gather,
    reduce_scatter,
    all_to_all,
};

pub const OpaqueReason = enum {
    custom_opaque,
    stateful_attention,
    collective_attention,
    rollback_attention,
    unknown_effectful,
};

pub const ContractionWitness = struct {
    op: ops.Op,
    transpose_a: bool,
    transpose_b: bool,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .op_derived,
};

pub const ReductionWitness = struct {
    op: ops.Op,
    reduce_axis: i8,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .op_derived,
};

pub const PointwiseWitness = struct {
    op: ops.Op,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .op_derived,
};

pub const PermutationWitness = struct {
    op: ops.Op,
    axis: i8,
    start: i64,
    end: i64,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .op_derived,
};

pub const DatadepWitness = struct {
    op: ops.Op,
    effect: ops.EffectKind,
    signature_char: u8,
    dense_ordinary: bool,
    proof_style: ProofStyle = .op_derived,
};

pub const AttentionWitness = struct {
    variant: AttentionVariant,
    causal: bool,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .op_derived,
};

pub const CollectiveWitness = struct {
    variant: CollectiveVariant,
    tp_group: u8,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .named_opaque_contract,
};

pub const MoeRouterWitness = struct {
    op: ops.Op,
    num_experts: u32,
    top_k: u32,
    sorted: bool,
    effect: ops.EffectKind,
    signature_char: u8,
    proof_style: ProofStyle = .named_opaque_contract,
};

pub const OpaqueEffectfulWitness = struct {
    op: ops.Op,
    effect: ops.EffectKind,
    name: []const u8,
    reason: OpaqueReason,
    signature_char: u8,
    proof_style: ProofStyle,
};

pub const DecodeLaneWitness = struct {
    causal: bool = true,
    exact: bool = false,
    effect: ops.EffectKind,
    prefix_resident: bool = false,
    signature_char: u8 = 'F',
    proof_style: ProofStyle = .request_surface,
};

pub const FamilyWitness = union(enum) {
    decode_lane: DecodeLaneWitness,
    contraction: ContractionWitness,
    reduction: ReductionWitness,
    pointwise: PointwiseWitness,
    permutation: PermutationWitness,
    datadep: DatadepWitness,
    attention: AttentionWitness,
    collective: CollectiveWitness,
    moe_router: MoeRouterWitness,
    opaque_effectful: OpaqueEffectfulWitness,

    pub fn fromNode(g: *const graph_mod.Graph, node_id: graph_mod.NodeId) FamilyWitness {
        const node = g.getNode(node_id);
        const effect_kind = node.op.effect();
        return switch (node.op) {
            .matmul, .batch_matmul, .conv1d, .conv2d, .expert_gemm => .{ .contraction = .{
                .op = node.op,
                .transpose_a = node.attrs.transpose_a,
                .transpose_b = node.attrs.transpose_b,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .reduce_sum, .reduce_max, .rms_norm, .layer_norm, .softmax => .{ .reduction = .{
                .op = node.op,
                .reduce_axis = node.attrs.reduce_axis,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .add, .sub, .mul, .div, .silu, .gelu, .relu, .exp, .tanh, .sigmoid, .rope, .cast => .{ .pointwise = .{
                .op = node.op,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .transpose, .reshape, .slice, .concat => .{ .permutation = .{
                .op = node.op,
                .axis = node.attrs.axis,
                .start = node.attrs.start,
                .end = node.attrs.end,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .embedding, .gather => .{ .datadep = .{
                .op = node.op,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
                .dense_ordinary = true,
            } },
            .scatter, .topk => .{ .datadep = .{
                .op = node.op,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
                .dense_ordinary = false,
            } },
            .attention => .{ .attention = .{
                .variant = .standard,
                .causal = node.attrs.causal,
                .n_heads = node.attrs.n_heads,
                .n_kv_heads = node.attrs.n_kv_heads,
                .head_dim = node.attrs.head_dim,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .flash_attention => .{ .attention = .{
                .variant = .flash,
                .causal = node.attrs.causal,
                .n_heads = node.attrs.n_heads,
                .n_kv_heads = node.attrs.n_kv_heads,
                .head_dim = node.attrs.head_dim,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .sliding_window_attention => .{ .attention = .{
                .variant = .sliding_window,
                .causal = node.attrs.causal,
                .n_heads = node.attrs.n_heads,
                .n_kv_heads = node.attrs.n_kv_heads,
                .head_dim = node.attrs.head_dim,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .flash_decoding => .{ .attention = .{
                .variant = .flash_decoding,
                .causal = node.attrs.causal,
                .n_heads = node.attrs.n_heads,
                .n_kv_heads = node.attrs.n_kv_heads,
                .head_dim = node.attrs.head_dim,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .mla_attention => .{ .attention = .{
                .variant = .mla,
                .causal = node.attrs.causal,
                .n_heads = node.attrs.n_heads,
                .n_kv_heads = node.attrs.n_kv_heads,
                .head_dim = node.attrs.head_dim,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .paged_attention, .paged_attention_v2, .streaming_attention, .cascade_attention => .{ .opaque_effectful = .{
                .op = node.op,
                .effect = effect_kind,
                .name = node.op.name(),
                .reason = .stateful_attention,
                .signature_char = node.op.sigChar(),
                .proof_style = .named_opaque_contract,
            } },
            .ring_attention => .{ .opaque_effectful = .{
                .op = node.op,
                .effect = effect_kind,
                .name = node.op.name(),
                .reason = .collective_attention,
                .signature_char = node.op.sigChar(),
                .proof_style = .named_opaque_contract,
            } },
            .tree_attention => .{ .opaque_effectful = .{
                .op = node.op,
                .effect = effect_kind,
                .name = node.op.name(),
                .reason = .rollback_attention,
                .signature_char = node.op.sigChar(),
                .proof_style = .named_opaque_contract,
            } },
            .all_reduce => .{ .collective = .{
                .variant = .all_reduce,
                .tp_group = node.attrs.tp_group,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .all_gather => .{ .collective = .{
                .variant = .all_gather,
                .tp_group = node.attrs.tp_group,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .reduce_scatter => .{ .collective = .{
                .variant = .reduce_scatter,
                .tp_group = node.attrs.tp_group,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .all_to_all => .{ .collective = .{
                .variant = .all_to_all,
                .tp_group = node.attrs.tp_group,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .router_gate, .router_topk, .router_permute, .router_combine => .{ .moe_router = .{
                .op = node.op,
                .num_experts = node.attrs.num_experts,
                .top_k = node.attrs.top_k,
                .sorted = node.attrs.router_sorted,
                .effect = effect_kind,
                .signature_char = node.op.sigChar(),
            } },
            .custom_opaque => .{ .opaque_effectful = .{
                .op = node.op,
                .effect = effect_kind,
                .name = if (node.attrs.custom_name.len > 0) node.attrs.custom_name else node.op.name(),
                .reason = .custom_opaque,
                .signature_char = node.op.sigChar(),
                .proof_style = .custom_opaque_contract,
            } },
            .swiglu, .geglu, .rms_norm_matmul_fused, .qkv_proj_fused, .gate_up_fused, .ssm_scan, .wkv => .{ .opaque_effectful = .{
                .op = node.op,
                .effect = effect_kind,
                .name = node.op.name(),
                .reason = .unknown_effectful,
                .signature_char = node.op.sigChar(),
                .proof_style = .named_opaque_contract,
            } },
        };
    }

    pub fn kindName(self: FamilyWitness) []const u8 {
        return switch (self) {
            .decode_lane => "decode_lane",
            .contraction => "contraction",
            .reduction => "reduction",
            .pointwise => "pointwise",
            .permutation => "permutation",
            .datadep => "datadep",
            .attention => "attention",
            .collective => "collective",
            .moe_router => "moe_router",
            .opaque_effectful => "opaque_effectful",
        };
    }

    pub fn effect(self: FamilyWitness) ops.EffectKind {
        return switch (self) {
            .decode_lane => |w| w.effect,
            .contraction => |w| w.effect,
            .reduction => |w| w.effect,
            .pointwise => |w| w.effect,
            .permutation => |w| w.effect,
            .datadep => |w| w.effect,
            .attention => |w| w.effect,
            .collective => |w| w.effect,
            .moe_router => |w| w.effect,
            .opaque_effectful => |w| w.effect,
        };
    }

    pub fn signatureChar(self: FamilyWitness) u8 {
        return switch (self) {
            .decode_lane => |w| w.signature_char,
            .contraction => |w| w.signature_char,
            .reduction => |w| w.signature_char,
            .pointwise => |w| w.signature_char,
            .permutation => |w| w.signature_char,
            .datadep => |w| w.signature_char,
            .attention => |w| w.signature_char,
            .collective => |w| w.signature_char,
            .moe_router => |w| w.signature_char,
            .opaque_effectful => |w| w.signature_char,
        };
    }

    pub fn proofStyle(self: FamilyWitness) ProofStyle {
        return switch (self) {
            .decode_lane => |w| w.proof_style,
            .contraction => |w| w.proof_style,
            .reduction => |w| w.proof_style,
            .pointwise => |w| w.proof_style,
            .permutation => |w| w.proof_style,
            .datadep => |w| w.proof_style,
            .attention => |w| w.proof_style,
            .collective => |w| w.proof_style,
            .moe_router => |w| w.proof_style,
            .opaque_effectful => |w| w.proof_style,
        };
    }

    pub fn requiresOpaqueContract(self: FamilyWitness) bool {
        return switch (self) {
            .opaque_effectful => true,
            else => false,
        };
    }

    pub fn requiresMesh(self: FamilyWitness) bool {
        return switch (self) {
            .collective => true,
            else => false,
        };
    }

    pub fn isCustomOpaque(self: FamilyWitness) bool {
        return switch (self) {
            .opaque_effectful => |w| w.reason == .custom_opaque,
            else => false,
        };
    }

    pub fn isOrdinaryDenseEligible(self: FamilyWitness) bool {
        return switch (self) {
            .decode_lane => |w| switch (w.effect) {
                .pure, .reads_external_state, .writes_external_state => true,
                else => false,
            },
            .contraction, .reduction, .pointwise, .permutation, .attention => true,
            .datadep => |w| w.dense_ordinary,
            .collective, .moe_router, .opaque_effectful => false,
        };
    }

    pub fn compatibleWith(self: FamilyWitness, other: FamilyWitness) bool {
        return switch (self) {
            .decode_lane => |a| switch (other) {
                .decode_lane => |b| a.causal == b.causal and a.exact == b.exact,
                else => false,
            },
            .contraction => |a| switch (other) {
                .contraction => |b| a.op == b.op and a.transpose_a == b.transpose_a and a.transpose_b == b.transpose_b,
                else => false,
            },
            .reduction => |a| switch (other) {
                .reduction => |b| a.op == b.op and a.reduce_axis == b.reduce_axis,
                else => false,
            },
            .pointwise => |a| switch (other) {
                .pointwise => |b| a.op == b.op,
                else => false,
            },
            .permutation => |a| switch (other) {
                .permutation => |b| a.op == b.op and a.axis == b.axis and a.start == b.start and a.end == b.end,
                else => false,
            },
            .datadep => |a| switch (other) {
                .datadep => |b| a.op == b.op,
                else => false,
            },
            .attention => |a| switch (other) {
                .attention => |b| a.variant == b.variant and a.causal == b.causal and a.n_heads == b.n_heads and a.n_kv_heads == b.n_kv_heads and a.head_dim == b.head_dim,
                else => false,
            },
            .collective => |a| switch (other) {
                .collective => |b| a.variant == b.variant and a.tp_group == b.tp_group,
                else => false,
            },
            .moe_router => |a| switch (other) {
                .moe_router => |b| a.op == b.op and a.num_experts == b.num_experts and a.top_k == b.top_k and a.sorted == b.sorted,
                else => false,
            },
            .opaque_effectful => |a| switch (other) {
                .opaque_effectful => |b| a.op == b.op and a.effect == b.effect and std.mem.eql(u8, a.name, b.name),
                else => false,
            },
        };
    }
};

test "family_witness distinguishes flash from paged despite shared signature char" {
    const tensor = @import("tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 64, 512 }), .f16, .activation);
    const q = try g.addValue(t, graph_mod.NONE, "%q");
    const k = try g.addValue(t, graph_mod.NONE, "%k");
    const v = try g.addValue(t, graph_mod.NONE, "%v");

    const flash_id = try g.addNode(.flash_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});
    const paged_id = try g.addNode(.paged_attention, .{ .n_heads = 8, .n_kv_heads = 8, .head_dim = 64 }, &[_]graph_mod.ValueId{ q, k, v }, &[_]tensor.TensorType{t});

    const flash = FamilyWitness.fromNode(&g, flash_id);
    const paged = FamilyWitness.fromNode(&g, paged_id);

    try std.testing.expectEqual(@as(u8, 'F'), flash.signatureChar());
    try std.testing.expectEqual(@as(u8, 'F'), paged.signatureChar());
    try std.testing.expectEqualStrings("attention", flash.kindName());
    try std.testing.expectEqualStrings("opaque_effectful", paged.kindName());
    try std.testing.expect(flash.isOrdinaryDenseEligible());
    try std.testing.expect(!paged.isOrdinaryDenseEligible());
    try std.testing.expect(paged.requiresOpaqueContract());
    try std.testing.expect(!flash.compatibleWith(paged));
}

test "family_witness classifies custom opaque as isolated frontier family" {
    const tensor = @import("tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 1, 16 }), .f32, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.custom_opaque, .{ .custom_name = "router_black_box" }, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const witness = FamilyWitness.fromNode(&g, node_id);
    try std.testing.expectEqualStrings("opaque_effectful", witness.kindName());
    try std.testing.expect(witness.requiresOpaqueContract());
    try std.testing.expect(witness.isCustomOpaque());
    try std.testing.expectEqual(ProofStyle.custom_opaque_contract, witness.proofStyle());
}

test "family_witness marks collectives as mesh-requiring families" {
    const tensor = @import("tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();

    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 8, 128 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%x");
    const node_id = try g.addNode(.all_reduce, .{ .tp_group = 4 }, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});

    const witness = FamilyWitness.fromNode(&g, node_id);
    try std.testing.expectEqualStrings("collective", witness.kindName());
    try std.testing.expect(witness.requiresMesh());
    try std.testing.expect(!witness.isOrdinaryDenseEligible());
}

test "family_witness supports request-surface decode lane compatibility" {
    const plain = FamilyWitness{ .decode_lane = .{
        .causal = true,
        .exact = false,
        .effect = .pure,
        .prefix_resident = true,
    } };
    const paged = FamilyWitness{ .decode_lane = .{
        .causal = true,
        .exact = false,
        .effect = .reads_external_state,
        .prefix_resident = true,
    } };
    const exact = FamilyWitness{ .decode_lane = .{
        .causal = true,
        .exact = true,
        .effect = .host_callback,
        .prefix_resident = false,
    } };

    try std.testing.expectEqualStrings("decode_lane", plain.kindName());
    try std.testing.expect(plain.isOrdinaryDenseEligible());
    try std.testing.expect(plain.compatibleWith(paged));
    try std.testing.expect(!plain.compatibleWith(exact));
    try std.testing.expectEqual(ProofStyle.request_surface, plain.proofStyle());
}
