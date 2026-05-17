// signature.zig — Algebraic Signature utilities for Layer 2 matching.
//
// The per-node Algebraic Signature chars are produced by classify.zig:
//   'C' contraction, 'R' reduction, 'P' pointwise, 'T' permutation,
//   'D' datadep, 'F' fused.
//
// This module layers on top to provide:
//   1. Subgraph signature extraction (path [start..end) → string).
//   2. Backward DAG signature mapping (Ouroboros, 134_gpi_synthesis:62-92):
//        forward C (Y=X@W)   → backward C (dX = dY @ W^T)
//        forward P (Y=σ(X))   → backward P (dX = dY * σ'(X))
//        forward R (Y=sum(X)) → backward T (broadcast)     ← key symmetry
//        forward T            → backward T (transpose/reshape are self-inverse)
//        forward D            → backward D (gather↔scatter)
//        forward F            → backward F (fused → fused backward kernel)
//      Running the matcher over the backward DAG with this mapping lets the
//      compiler reuse the same HashMap(signature → []Kernel) index for AD.

const std = @import("std");
const ops = @import("../ops.zig");

pub const SigChar = u8;

/// Forward signature char for an op (delegates to Op.sigChar via mathKind).
pub fn forwardSig(op: ops.Op) SigChar {
    return op.sigChar();
}

/// Backward signature char under the Ouroboros mapping. Running the matcher
/// on a backward DAG produces its own dispatch plan, letting fused backward
/// kernels pattern-match the same way forward ones do.
pub fn backwardSig(op: ops.Op) SigChar {
    return switch (op.mathKind()) {
        .contraction => 'C', // dY = dZ @ W^T is still a contraction
        .pointwise => 'P', // dX = dY * σ'(X) is pointwise
        .reduction => 'T', // backward of sum/mean is a broadcast (permutation-class)
        .permutation => 'T', // transpose / reshape are self-inverse
        .datadep => 'D', // gather ↔ scatter both stay datadep
        .fused => 'F', // composite kernel declares its own backward kernel ref
    };
}

/// Compute the backward signature for a forward signature string.
/// Caller owns returned slice.
///
/// Special case: for chars we can't map without knowing the op (e.g. '?' for
/// unknown math type), we pass the char through unchanged.
pub fn backwardSignature(allocator: std.mem.Allocator, forward_sig: []const SigChar) ![]SigChar {
    const out = try allocator.alloc(SigChar, forward_sig.len);
    for (forward_sig, 0..) |c, i| {
        out[i] = switch (c) {
            'C' => 'C',
            'P' => 'P',
            'R' => 'T',
            'T' => 'T',
            'D' => 'D',
            'F' => 'F',
            else => c,
        };
    }
    return out;
}

/// Borrowed view: return the slice of `global_signature[start..end]` as
/// the signature of a topological subrange of nodes. O(1), no allocation.
pub fn pathSignature(global_signature: []const SigChar, start: usize, end: usize) []const SigChar {
    std.debug.assert(start <= end);
    std.debug.assert(end <= global_signature.len);
    return global_signature[start..end];
}

test "forwardSig round-trips through classify for standard ops" {
    try std.testing.expectEqual(@as(SigChar, 'C'), forwardSig(.matmul));
    try std.testing.expectEqual(@as(SigChar, 'R'), forwardSig(.rms_norm));
    try std.testing.expectEqual(@as(SigChar, 'P'), forwardSig(.silu));
    try std.testing.expectEqual(@as(SigChar, 'T'), forwardSig(.transpose));
    try std.testing.expectEqual(@as(SigChar, 'D'), forwardSig(.embedding));
    try std.testing.expectEqual(@as(SigChar, 'F'), forwardSig(.attention));
}

test "backwardSig flips R to T (reduction → broadcast), identity elsewhere" {
    // Ouroboros: backward of a reduction is a broadcast (permutation-class).
    try std.testing.expectEqual(@as(SigChar, 'T'), backwardSig(.rms_norm));
    try std.testing.expectEqual(@as(SigChar, 'T'), backwardSig(.reduce_sum));

    // Contraction, pointwise, datadep are self-class under AD.
    try std.testing.expectEqual(@as(SigChar, 'C'), backwardSig(.matmul));
    try std.testing.expectEqual(@as(SigChar, 'P'), backwardSig(.silu));
    try std.testing.expectEqual(@as(SigChar, 'D'), backwardSig(.embedding));

    // Fused kernels carry their own backward ref; we preserve the F class.
    try std.testing.expectEqual(@as(SigChar, 'F'), backwardSig(.attention));
}

test "backwardSignature string-level flips R→T and preserves others" {
    const a = std.testing.allocator;

    // Forward "CRP" (matmul → rms_norm → silu) → backward "CTP"
    const bwd = try backwardSignature(a, "CRP");
    defer a.free(bwd);
    try std.testing.expectEqualStrings("CTP", bwd);

    // Forward "RPCPCP" (fused_rms_gate_up) → backward "TPCPCP"
    const bwd2 = try backwardSignature(a, "RPCPCP");
    defer a.free(bwd2);
    try std.testing.expectEqualStrings("TPCPCP", bwd2);
}

test "pathSignature is a borrowed slice, no allocation" {
    const global: []const u8 = "RCPFDT";
    const sub = pathSignature(global, 1, 4);
    try std.testing.expectEqualStrings("CPF", sub);
    try std.testing.expect(sub.ptr == global.ptr + 1);
}
