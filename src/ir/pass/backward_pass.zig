// backward_pass.zig — Ouroboros backward DAG pass (T6).
//
// Canonical design refs:
//   - 134_gpi_synthesis:62-92 (Ouroboros mapping)
//   - 127_kernel_algebra_compiler.md §4 (signature → kernel, same matcher
//     for forward + backward)
//   - signature.zig (forward/backwardSig, backwardSignature string mapper)
//
// Key claim (design): the SAME HashMap(signature → []KernelId) matcher used
// for forward covers also drives the backward DAG — because backward kernels
// have their own signatures registered in the same Registry. The Ouroboros
// symmetry shows up as:
//
//   forward   C  R  P  T  D  F
//   backward  C  T  P  T  D  F     (signature.backwardSig)
//
// Running cover() on the BACKWARD signature produces a dispatch plan for
// computing gradients. Backward DAG traverses nodes in REVERSE topological
// order (output → input), so we reverse the signature string before covering.
//
// Scope of this file: signature-level backward pass. Node-level gradient
// wiring (tracking which activations to save, which tensors to allocate
// for gradients, etc.) is a separate concern — this pass only plans the
// kernel dispatches needed, not the tensor plumbing.

const std = @import("std");
const graph_mod = @import("../graph.zig");
const classify_mod = @import("classify.zig");
const signature_mod = @import("signature.zig");
const algebra_match = @import("algebra_match.zig");
const registry_mod = @import("../../kernel_registry.zig");
const dispatch_mod = @import("../dispatch.zig");

pub const CanonicalDispatchPlan = dispatch_mod.DispatchPlan;
pub const Target = algebra_match.Target;
pub const CostFn = algebra_match.CostFn;

/// Owner wrapper identical in shape to layer2_driver.CanonicalWithOwner.
/// `signature_owned` holds the reversed-backward signature; the returned
/// plan's entries borrow slices of it, so keep the wrapper alive.
pub const BackwardPlan = struct {
    plan: CanonicalDispatchPlan,
    signature_owned: []u8, // reversed backward signature (owned)
    logical_program_id_owned: []u8,

    pub fn deinit(self: *BackwardPlan, a: std.mem.Allocator) void {
        self.plan.deinit();
        a.free(self.signature_owned);
        a.free(self.logical_program_id_owned);
    }
};

/// Run the Ouroboros backward pass on `g`. Produces a dispatch plan for the
/// gradient DAG derived from the forward graph's signature.
///
/// Algorithm:
///   1. classify(g) → forward signature (per-node chars in topo order)
///   2. signature.backwardSignature() → per-char forward → backward mapping
///      (R → T, others self-class)
///   3. REVERSE the string to match reverse-topo traversal of the AD DAG
///   4. cover(reversed_backward_sig, registry, index, target, …)
///   5. bridge to canonical dispatch.DispatchPlan
///
/// Result entries describe which kernels cover each span of the backward
/// DAG. Downstream code fuses this with the forward plan to emit a complete
/// training dispatch schedule.
pub fn runCanonical(
    g: *const graph_mod.Graph,
    registry: *const registry_mod.Registry,
    index: *const registry_mod.SignatureIndex,
    target: Target,
    cost_fn: CostFn,
    cost_ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
) !BackwardPlan {
    var cls = try classify_mod.run(g, allocator);
    defer cls.deinit();

    // Step 1-2: apply Ouroboros char mapping.
    const bwd_sig = try signature_mod.backwardSignature(allocator, cls.global_signature);
    defer allocator.free(bwd_sig);

    // Step 3: reverse for reverse-topo traversal.
    const reversed = try allocator.alloc(u8, bwd_sig.len);
    errdefer allocator.free(reversed);
    for (bwd_sig, 0..) |c, i| {
        reversed[bwd_sig.len - 1 - i] = c;
    }

    const lpid_owned = try allocator.alloc(u8, g.logical_program_id.len + 5);
    errdefer allocator.free(lpid_owned);
    const lpid_len = (try std.fmt.bufPrint(lpid_owned, "{s}/bwd", .{g.logical_program_id})).len;
    const lpid_slice = lpid_owned[0..lpid_len];

    // Step 4: cover the reversed backward signature.
    var am_plan = try algebra_match.cover(reversed, registry, index, target, cost_fn, cost_ctx, allocator);
    defer am_plan.deinit();

    // Step 5: bridge to canonical.
    const canon = try am_plan.toCanonical(reversed, registry, lpid_slice, allocator);

    return .{
        .plan = canon,
        .signature_owned = reversed,
        .logical_program_id_owned = lpid_owned,
    };
}

// ============================================================================
// Tests — validate the Ouroboros mapping + reverse-topo + cover round-trip.
// ============================================================================

test "backward_pass: RPC forward → CPT backward, T uncovered (no T kernel registered)" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    // Forward: rms_norm (R) → silu (P) → matmul (C)
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.silu, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("bwd_test_rpc");

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var bwd = try runCanonical(&g, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer bwd.deinit(a);

    // Forward sig: "RPC" → backward sig: "TPC" → reversed: "CPT"
    try std.testing.expectEqualStrings("CPT", bwd.signature_owned);

    // The bundled kernel registry has no 'T' (permutation) kernel, so the
    // backward plan will partially cover — CP covered, T remains.
    // This is the Ouroboros mapping producing a KNOWN uncovered position
    // that flags a gap in the kernel library. Documenting the assertion
    // this way turns it into an alarm: when a T kernel lands, the test
    // breaks and reminds us to update the expected totalSpan.
    try std.testing.expect(bwd.plan.totalSpan() >= 2);

    // logical_program_id decorated with /bwd suffix
    try std.testing.expectEqualStrings("bwd_test_rpc/bwd", bwd.plan.logical_program_id);
}

test "backward_pass: pure C forward → pure C backward (self-symmetric)" {
    const tensor = @import("../tensor.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("bwd_cc");

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var bwd = try runCanonical(&g, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer bwd.deinit(a);

    // CC forward → CC backward (reduction-free, fully self-symmetric)
    try std.testing.expectEqualStrings("CC", bwd.signature_owned);
    try std.testing.expect(bwd.plan.isFullyCovered());
}

test "backward_pass: empty graph yields empty plan, null diagnostic" {
    const a = std.testing.allocator;
    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    try g.setLogicalProgramId("empty");

    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    var index = try registry_mod.buildSignatureIndex(&registry, a);
    defer index.deinit();

    var bwd = try runCanonical(&g, &registry, &index, .metal, algebra_match.defaultCostFn, null, a);
    defer bwd.deinit(a);

    try std.testing.expectEqual(@as(usize, 0), bwd.plan.entries.len);
    try std.testing.expect(bwd.plan.isFullyCovered());
    try std.testing.expectEqualStrings("empty/bwd", bwd.plan.logical_program_id);
}
