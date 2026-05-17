// cost_registry.zig — smell #5 fix: cost formulas as function pointers, not strings-as-code.
//
// Previously `cost.flops: "6*i*j"` was a string with no parser. Now the
// kernel JSON may declare `resources.flops_formula: "cost_gemm_mnk"` which
// names a Zig function registered here. The CostFn (pluggable in
// algebra_match.cover) can resolve the name → fn pointer → f64.
//
// Fallback: if a kernel's flops_formula string is NOT in the registry,
// CostStore/selector uses a default constant and records the miss as
// evidence (warning, not error).

const std = @import("std");

/// Dimensions passed to a cost formula. Values: M, N, K, B, H, S, D, E, ...
/// Convention: named ints indexed by position. Length 0 = no dims (constant cost).
pub const CostDims = struct {
    values: []const u32 = &.{},

    pub fn get(self: CostDims, idx: usize) u32 {
        if (idx >= self.values.len) return 1;
        return self.values[idx];
    }
};

/// A registered cost formula: name → function(dims) → cost (f64, lower is better).
pub const CostFnRef = struct {
    name: []const u8,
    func: *const fn (dims: CostDims) f64,
};

/// Registry. Build one per compiler instance (entries are comptime — no alloc).
pub const CostRegistry = struct {
    entries: []const CostFnRef,

    pub fn lookup(self: CostRegistry, name: []const u8) ?*const fn (dims: CostDims) f64 {
        for (self.entries) |e| {
            if (std.mem.eql(u8, e.name, name)) return e.func;
        }
        return null;
    }
};

// ============================================================================
// Built-in cost functions
// ============================================================================

/// GEMM: 2*M*N*K FLOPs. dims = [M, N, K].
pub fn costGemmMNK(dims: CostDims) f64 {
    const M = dims.get(0);
    const N = dims.get(1);
    const K = dims.get(2);
    return 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
}

/// Pointwise: N FLOPs (one op per element). dims = [N].
pub fn costPointwiseN(dims: CostDims) f64 {
    return @as(f64, @floatFromInt(dims.get(0)));
}

/// Reduction: N reads, 1 scalar write. dims = [N].
pub fn costReductionN(dims: CostDims) f64 {
    return @as(f64, @floatFromInt(dims.get(0))) + 1.0;
}

/// Attention (roughly): 2*B*H*S*S*D flops + S*D*2/BW memory term.
/// dims = [B, H, S, D].
pub fn costAttentionBHSD(dims: CostDims) f64 {
    const B = dims.get(0);
    const H = dims.get(1);
    const S = dims.get(2);
    const D = dims.get(3);
    const flops = 2.0 * @as(f64, @floatFromInt(B)) * @as(f64, @floatFromInt(H)) * @as(f64, @floatFromInt(S)) * @as(f64, @floatFromInt(S)) * @as(f64, @floatFromInt(D));
    return flops;
}

/// Fixed unit cost (for kernels with no declared formula — fallback).
pub fn costUnit(dims: CostDims) f64 {
    _ = dims;
    return 1.0;
}

/// Default registry shipped with zigllm. Extend by calling `registerCost()`
/// at startup (not yet implemented — comptime list is enough for now).
pub const default_registry: CostRegistry = .{
    .entries = &[_]CostFnRef{
        .{ .name = "cost_gemm_mnk", .func = costGemmMNK },
        .{ .name = "cost_pointwise_n", .func = costPointwiseN },
        .{ .name = "cost_reduction_n", .func = costReductionN },
        .{ .name = "cost_attention_bhsd", .func = costAttentionBHSD },
        .{ .name = "cost_unit", .func = costUnit },
    },
};

// ============================================================================
// Tests
// ============================================================================

test "cost_gemm_mnk: 2*M*N*K" {
    const dims: CostDims = .{ .values = &[_]u32{ 4, 8, 16 } };
    try std.testing.expectEqual(@as(f64, 2.0 * 4 * 8 * 16), costGemmMNK(dims));
}

test "cost_pointwise_n: N" {
    const dims: CostDims = .{ .values = &[_]u32{1000} };
    try std.testing.expectEqual(@as(f64, 1000.0), costPointwiseN(dims));
}

test "cost registry lookup by name" {
    const reg = default_registry;
    const fn_ptr = reg.lookup("cost_gemm_mnk") orelse return error.MissingCostFn;
    const dims: CostDims = .{ .values = &[_]u32{ 2, 2, 2 } };
    try std.testing.expectEqual(@as(f64, 16.0), fn_ptr(dims));
}

test "cost registry returns null for unknown formula" {
    const reg = default_registry;
    try std.testing.expectEqual(@as(?*const fn (dims: CostDims) f64, null), reg.lookup("nonsense_formula"));
}

test "CostDims.get returns 1 for out-of-bounds (safe default)" {
    const dims: CostDims = .{ .values = &[_]u32{5} };
    try std.testing.expectEqual(@as(u32, 5), dims.get(0));
    try std.testing.expectEqual(@as(u32, 1), dims.get(1));
    try std.testing.expectEqual(@as(u32, 1), dims.get(99));
}
