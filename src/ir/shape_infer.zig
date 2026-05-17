// shape_infer.zig — Per-op shape rules. Pure function on (Op, attrs, inputs).
//
// This is part of the Shape Type System (104:99-163): every op has a rule,
// and the compiler pipeline invokes inferShape when adding a node if output
// TensorTypes aren't explicitly supplied. Rules are total — they either
// produce a TensorType or return an error that's treated as a compile-time
// gate (P1, P2, P4 predictions from the plan).

const std = @import("std");
const tensor = @import("tensor.zig");
const ops = @import("ops.zig");
const permutation = @import("permutation.zig");

pub const ShapeInferError = error{
    RankMismatch,
    DtypeMismatch,
    IncompatibleShape,
    UnsupportedOp,
    MissingAttr,
};

/// Infer output TensorType for a single-output op. Multi-output ops
/// (topk, attention with aux outputs) are handled specially by caller.
pub fn inferOutput(
    op: ops.Op,
    attrs: ops.OpAttrs,
    input_tys: []const tensor.TensorType,
) ShapeInferError!tensor.TensorType {
    return switch (op) {
        .matmul => inferMatmul(attrs, input_tys),
        .batch_matmul => inferBatchMatmul(attrs, input_tys),
        .rms_norm, .layer_norm => inferNormSame(input_tys),
        .softmax => inferNormSame(input_tys),
        .reduce_sum, .reduce_max => inferReduce(attrs, input_tys),
        .add, .sub, .mul, .div => inferBinaryPointwise(input_tys),
        .silu, .gelu, .relu, .exp, .tanh, .sigmoid, .rope => inferUnaryPointwise(input_tys),
        .cast => inferCast(attrs, input_tys),
        .transpose => inferTranspose(attrs, input_tys),
        .reshape => inferReshape(attrs, input_tys),
        .slice => inferSlice(attrs, input_tys),
        .concat => inferConcat(attrs, input_tys),
        .embedding => inferEmbedding(input_tys),
        .attention, .flash_attention, .paged_attention, .paged_attention_v2 => inferAttention(attrs, input_tys),
        .sliding_window_attention, .streaming_attention, .ring_attention, .cascade_attention, .flash_decoding, .tree_attention => inferAttention(attrs, input_tys),
        .mla_attention => inferMlaAttention(attrs, input_tys),
        .swiglu, .geglu => inferGluFused(input_tys),
        .qkv_proj_fused => inferQkvProjFused(attrs, input_tys),
        .gate_up_fused => inferGateUpFused(input_tys),
        .rms_norm_matmul_fused => inferMatmul(attrs, input_tys),
        .all_reduce, .all_gather => inferUnaryPointwise(input_tys), // collectives pass shape (semantics shift)
        .router_gate => inferRouterGate(attrs, input_tys),
        .router_topk => inferRouterTopK(attrs, input_tys),
        .router_permute => inferRouterPermute(attrs, input_tys),
        .expert_gemm => inferExpertGemm(attrs, input_tys),
        .router_combine => inferRouterCombine(input_tys),
        else => ShapeInferError.UnsupportedOp,
    };
}

fn inferRouterGate(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // hidden [B,S,H] @ router_w [H, E] → logits [B, S, E]
    if (in.len < 2) return ShapeInferError.RankMismatch;
    if (attrs.num_experts == 0) return ShapeInferError.MissingAttr;
    const h = in[0];
    if (h.shape.rank != 3) return ShapeInferError.RankMismatch;
    var out: [6]i64 = h.shape.dims;
    out[2] = @intCast(attrs.num_experts);
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out, .rank = 3 },
        h.dtype,
        .activation,
    );
}

fn inferRouterTopK(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // logits [B,S,E] → top_k_indices [B,S,k] (+ scores separate output, not handled here).
    if (in.len == 0) return ShapeInferError.RankMismatch;
    if (attrs.top_k == 0) return ShapeInferError.MissingAttr;
    const logits = in[0];
    if (logits.shape.rank != 3) return ShapeInferError.RankMismatch;
    var out: [6]i64 = logits.shape.dims;
    out[2] = @intCast(attrs.top_k);
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out, .rank = 3 },
        .i32,
        .activation,
    );
}

fn inferRouterPermute(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Scatter tokens into per-expert buffers.
    // Inputs: hidden [B,S,H] + top_k_indices [B,S,k]
    // Output: permuted tokens [num_experts, capacity, H] where capacity ≈
    // B*S*k/num_experts * capacity_factor.
    if (in.len < 2) return ShapeInferError.RankMismatch;
    if (attrs.num_experts == 0) return ShapeInferError.MissingAttr;
    const h = in[0];
    if (h.shape.rank != 3) return ShapeInferError.RankMismatch;
    const tokens: i64 = h.shape.dims[0] * h.shape.dims[1];
    const k: i64 = @intCast(attrs.top_k);
    const e: i64 = @intCast(attrs.num_experts);
    const cap_f = if (attrs.capacity_factor > 0) attrs.capacity_factor else 1.25;
    const capacity: i64 = @intFromFloat(@as(f32, @floatFromInt(tokens * k)) / @as(f32, @floatFromInt(e)) * cap_f);
    return tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ e, capacity, h.shape.dims[2] }),
        h.dtype,
        .activation,
    );
}

fn inferExpertGemm(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Batched GEMM per expert. Inputs: permuted [E, capacity, H] + weight [E, H, I] → [E, capacity, I]
    if (in.len < 2) return ShapeInferError.RankMismatch;
    const x = in[0];
    const w = in[1];
    if (x.shape.rank != 3 or w.shape.rank != 3) return ShapeInferError.RankMismatch;
    if (x.shape.dims[0] != w.shape.dims[0]) return ShapeInferError.IncompatibleShape;
    const inter: i64 = if (attrs.expert_intermediate_size > 0)
        @intCast(attrs.expert_intermediate_size)
    else
        w.shape.dims[2];
    return tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ x.shape.dims[0], x.shape.dims[1], inter }),
        x.dtype,
        .activation,
    );
}

fn inferRouterCombine(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Reverse permute: [E, capacity, H] + routing info → [B, S, H]
    // For shape_infer we need original [B,S,H] hint; accept it as in[1] if present.
    if (in.len >= 2) return tensor.TensorType.init(in[1].shape, in[0].dtype, .activation);
    return ShapeInferError.MissingAttr;
}

fn inferMatmul(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len < 2) return ShapeInferError.RankMismatch;
    const A = in[0];
    const B = in[1];
    if (A.shape.rank < 2 or B.shape.rank != 2) return ShapeInferError.RankMismatch;
    if (A.dtype != B.dtype and !B.dtype.isQuantized()) return ShapeInferError.DtypeMismatch;

    const M_axis = A.shape.rank - 2;
    const K_axis_a = A.shape.rank - 1;
    const M = A.shape.dims[M_axis];
    const K_a = A.shape.dims[K_axis_a];
    const K_b = if (attrs.transpose_b) B.shape.dims[1] else B.shape.dims[0];
    const N = if (attrs.transpose_b) B.shape.dims[0] else B.shape.dims[1];

    // Dynamic dims don't fail compatibility here.
    if (K_a != tensor.DYNAMIC and K_b != tensor.DYNAMIC and K_a != K_b)
        return ShapeInferError.IncompatibleShape;

    var out_dims: [6]i64 = A.shape.dims;
    out_dims[M_axis] = M;
    out_dims[K_axis_a] = N;

    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = A.shape.rank },
        A.dtype, // activation dtype (weight may be quantized, dequant in-kernel)
        .activation,
    );
}

fn inferBatchMatmul(_: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len < 2) return ShapeInferError.RankMismatch;
    const A = in[0];
    const B = in[1];
    if (A.shape.rank != 3 or B.shape.rank != 3) return ShapeInferError.RankMismatch;
    const batch = A.shape.dims[0];
    const M = A.shape.dims[1];
    const K_a = A.shape.dims[2];
    const K_b = B.shape.dims[1];
    const N = B.shape.dims[2];
    if (K_a != tensor.DYNAMIC and K_b != tensor.DYNAMIC and K_a != K_b)
        return ShapeInferError.IncompatibleShape;

    return tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ batch, M, N }),
        A.dtype,
        .activation,
    );
}

fn inferNormSame(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    return tensor.TensorType.init(in[0].shape, in[0].dtype, .activation);
}

fn inferReduce(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    const t = in[0];
    if (t.shape.rank == 0) return ShapeInferError.RankMismatch;
    const axis: usize = if (attrs.reduce_axis < 0)
        t.shape.rank - 1
    else
        @intCast(attrs.reduce_axis);
    if (axis >= t.shape.rank) return ShapeInferError.IncompatibleShape;

    var out_dims: [6]i64 = t.shape.dims;
    out_dims[axis] = 1;
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = t.shape.rank },
        t.dtype,
        .activation,
    );
}

fn inferBinaryPointwise(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len < 2) return ShapeInferError.RankMismatch;
    if (!in[0].shape.compatible(in[1].shape)) return ShapeInferError.IncompatibleShape;
    if (in[0].dtype != in[1].dtype) return ShapeInferError.DtypeMismatch;
    return tensor.TensorType.init(in[0].shape, in[0].dtype, .activation);
}

fn inferUnaryPointwise(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    return tensor.TensorType.init(in[0].shape, in[0].dtype, .activation);
}

fn inferCast(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    const target_dtype: tensor.DType = @enumFromInt(attrs.target_dtype_tag);
    return tensor.TensorType.init(in[0].shape, target_dtype, .activation);
}

fn inferTranspose(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    const t = in[0];
    const perm = if (attrs.perm_rank > 0)
        permutation.Permutation.init(attrs.permutationSlice()) catch return ShapeInferError.IncompatibleShape
    else
        permutation.Permutation.defaultTranspose(t.shape.rank) catch return ShapeInferError.RankMismatch;
    const out_shape = perm.applyShape(t.shape) catch return ShapeInferError.IncompatibleShape;
    return tensor.TensorType.init(out_shape, t.dtype, .activation);
}

fn inferReshape(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    if (attrs.reshape_rank == 0) return ShapeInferError.MissingAttr;
    return tensor.TensorType.init(
        tensor.Shape.init(attrs.reshapeDimsSlice()),
        in[0].dtype,
        .activation,
    );
}

fn inferSlice(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    const t = in[0];
    const axis: usize = if (attrs.axis < 0) t.shape.rank - 1 else @intCast(attrs.axis);
    if (axis >= t.shape.rank) return ShapeInferError.IncompatibleShape;
    var out_dims: [6]i64 = t.shape.dims;
    if (attrs.end > attrs.start) out_dims[axis] = attrs.end - attrs.start;
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = t.shape.rank },
        t.dtype,
        .activation,
    );
}

fn inferConcat(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len == 0) return ShapeInferError.RankMismatch;
    const t0 = in[0];
    const axis: usize = if (attrs.axis < 0) t0.shape.rank - 1 else @intCast(attrs.axis);
    if (axis >= t0.shape.rank) return ShapeInferError.IncompatibleShape;
    var sum: i64 = 0;
    for (in) |t| {
        if (t.shape.rank != t0.shape.rank) return ShapeInferError.RankMismatch;
        if (t.dtype != t0.dtype) return ShapeInferError.DtypeMismatch;
        sum += t.shape.dims[axis];
    }
    var out_dims: [6]i64 = t0.shape.dims;
    out_dims[axis] = sum;
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = t0.shape.rank },
        t0.dtype,
        .activation,
    );
}

fn inferEmbedding(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Inputs: [ids: [...], table: [vocab, hidden]]
    if (in.len < 2) return ShapeInferError.RankMismatch;
    const ids = in[0];
    const table = in[1];
    if (table.shape.rank != 2) return ShapeInferError.RankMismatch;
    const hidden = table.shape.dims[1];
    var out_dims: [6]i64 = ids.shape.dims;
    out_dims[ids.shape.rank] = hidden;
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = ids.shape.rank + 1 },
        table.dtype,
        .activation,
    );
}

fn inferAttention(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Two accepted layouts:
    //   (A) Fused: single input [B, S, qkv_dim] where qkv_dim = n_h*d + 2*n_kv*d.
    //       attrs must carry n_heads + head_dim.
    //   (B) Explicit Q/K/V: three inputs, Q: [B, S, n_heads, head_dim].
    // Output shape for both: [B, S, n_heads * head_dim].
    if (in.len == 0) return ShapeInferError.RankMismatch;
    if (attrs.n_heads == 0 or attrs.head_dim == 0) return ShapeInferError.MissingAttr;
    const hidden: i64 = @intCast(attrs.n_heads * attrs.head_dim);

    if (in.len == 1) {
        const QKV = in[0];
        if (QKV.shape.rank != 3) return ShapeInferError.RankMismatch;
        const B = QKV.shape.dims[0];
        const S = QKV.shape.dims[1];
        return tensor.TensorType.init(
            tensor.Shape.init(&[_]i64{ B, S, hidden }),
            QKV.dtype,
            .activation,
        );
    }

    if (in.len < 3) return ShapeInferError.RankMismatch;
    const Q = in[0];
    if (Q.shape.rank != 4 and Q.shape.rank != 3) return ShapeInferError.RankMismatch;
    const B = Q.shape.dims[0];
    const S = Q.shape.dims[1];
    return tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ B, S, hidden }),
        Q.dtype,
        .activation,
    );
}

fn inferMlaAttention(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // MLA takes (Q [B,S,n_heads*qk_head_dim], KV_b [B,S,n_heads*(qk_nope+v)])
    // Output: [B, S, n_heads * v_head_dim] (= attrs.n_heads * attrs.head_dim here).
    if (in.len < 2) return ShapeInferError.RankMismatch;
    if (attrs.n_heads == 0 or attrs.head_dim == 0) return ShapeInferError.MissingAttr;
    const Q = in[0];
    if (Q.shape.rank != 3) return ShapeInferError.RankMismatch;
    const B = Q.shape.dims[0];
    const S = Q.shape.dims[1];
    const out_width: i64 = @intCast(attrs.n_heads * attrs.head_dim);
    return tensor.TensorType.init(
        tensor.Shape.init(&[_]i64{ B, S, out_width }),
        Q.dtype,
        .activation,
    );
}

fn inferGluFused(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Two accepted layouts:
    //   (A) Fused: single input of width 2*I — output width I (half).
    //   (B) Explicit gate + up: two same-shape inputs, output same shape.
    if (in.len == 0) return ShapeInferError.RankMismatch;
    if (in.len == 1) {
        const fused = in[0];
        if (fused.shape.rank < 1) return ShapeInferError.RankMismatch;
        const last = fused.shape.rank - 1;
        if (@rem(fused.shape.dims[last], 2) != 0) return ShapeInferError.IncompatibleShape;
        var out_dims: [6]i64 = fused.shape.dims;
        out_dims[last] = @divExact(fused.shape.dims[last], 2);
        return tensor.TensorType.init(
            tensor.Shape{ .dims = out_dims, .rank = fused.shape.rank },
            fused.dtype,
            .activation,
        );
    }
    if (!in[0].shape.eql(in[1].shape)) return ShapeInferError.IncompatibleShape;
    return tensor.TensorType.init(in[0].shape, in[0].dtype, .activation);
}

fn inferQkvProjFused(attrs: ops.OpAttrs, in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    // Input: hidden [B,S,H]; weight [H, Q_dim+K_dim+V_dim]
    if (in.len < 2) return ShapeInferError.RankMismatch;
    const h = in[0];
    if (h.shape.rank != 3) return ShapeInferError.RankMismatch;
    const qkv_dim: i64 = @intCast(attrs.n_heads * attrs.head_dim + 2 * attrs.n_kv_heads * attrs.head_dim);
    var out_dims: [6]i64 = h.shape.dims;
    out_dims[2] = qkv_dim;
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = 3 },
        h.dtype,
        .activation,
    );
}

fn inferGateUpFused(in: []const tensor.TensorType) ShapeInferError!tensor.TensorType {
    if (in.len < 2) return ShapeInferError.RankMismatch;
    const h = in[0];
    const w = in[1];
    if (h.shape.rank < 2 or w.shape.rank != 2) return ShapeInferError.RankMismatch;
    var out_dims: [6]i64 = h.shape.dims;
    out_dims[h.shape.rank - 1] = w.shape.dims[1];
    return tensor.TensorType.init(
        tensor.Shape{ .dims = out_dims, .rank = h.shape.rank },
        h.dtype,
        .activation,
    );
}

test "matmul shape inference" {
    const A = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const B = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 512, 2048 }), .f16, .weight);
    const out = try inferOutput(.matmul, .{}, &[_]tensor.TensorType{ A, B });
    try std.testing.expectEqual(@as(u8, 2), out.shape.rank);
    try std.testing.expectEqual(@as(i64, 4), out.shape.dims[0]);
    try std.testing.expectEqual(@as(i64, 2048), out.shape.dims[1]);
    try std.testing.expectEqual(tensor.DType.f16, out.dtype);
}

test "matmul K mismatch rejected" {
    const A = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const B_bad = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 256, 2048 }), .f16, .weight);
    try std.testing.expectError(ShapeInferError.IncompatibleShape, inferOutput(.matmul, .{}, &[_]tensor.TensorType{ A, B_bad }));
}

test "rms_norm preserves shape" {
    const X = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 8, 512 }), .f16, .activation);
    const out = try inferOutput(.rms_norm, .{}, &[_]tensor.TensorType{X});
    try std.testing.expect(X.shape.eql(out.shape));
}

test "attention output flattens heads × head_dim" {
    const Q = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 2, 128, 14, 64 }), .f16, .activation);
    const K = Q;
    const V = Q;
    const out = try inferOutput(.attention, .{ .n_heads = 14, .n_kv_heads = 2, .head_dim = 64 }, &[_]tensor.TensorType{ Q, K, V });
    try std.testing.expectEqual(@as(u8, 3), out.shape.rank);
    try std.testing.expectEqual(@as(i64, 896), out.shape.dims[2]); // 14 * 64
}

test "embedding output = ids rank+1" {
    const ids = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 128 }), .i32, .activation);
    const table = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 151936, 896 }), .f16, .weight);
    const out = try inferOutput(.embedding, .{}, &[_]tensor.TensorType{ ids, table });
    try std.testing.expectEqual(@as(u8, 3), out.shape.rank);
    try std.testing.expectEqual(@as(i64, 4), out.shape.dims[0]);
    try std.testing.expectEqual(@as(i64, 128), out.shape.dims[1]);
    try std.testing.expectEqual(@as(i64, 896), out.shape.dims[2]);
}
