// validator_gemm_zc_test.zig — Compile-only struct-layout tests for
// validator_gemm_zc.zig's MfaGemmParams. Lives as a sibling so test_ir_all.zig
// can pull it in WITHOUT dragging in @import("c") (the full llama.h graph is
// not available in the plain `zig test src/test_ir_all.zig` invocation).
//
// Duplicates the extern struct declaration intentionally — we want this file
// to be a standalone contract with ccv_nnc_mfa_gemm_params_t, independent of
// whatever changes happen inside validator_gemm_zc.zig's implementation.

const std = @import("std");

const MfaGemmParamsContract = extern struct {
    data_type: u64,
    M: u32,
    N: u32,
    K: u32,
    A_trans: u8,
    B_trans: u8,
    D_trans: u8,
    fused_bias: u8,
    register_float: u8,
    use_neural_accelerators: u8,
    batch_dimension: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_c: u32,
    batch_stride_d: u32,
};

test "MfaGemmParams matches ccv_nnc_mfa_gemm_params_t size (48 bytes on 64-bit)" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(MfaGemmParamsContract));
}

test "MfaGemmParams field offsets" {
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(MfaGemmParamsContract, "data_type"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(MfaGemmParamsContract, "M"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(MfaGemmParamsContract, "N"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(MfaGemmParamsContract, "K"));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(MfaGemmParamsContract, "A_trans"));
    try std.testing.expectEqual(@as(usize, 21), @offsetOf(MfaGemmParamsContract, "B_trans"));
    try std.testing.expectEqual(@as(usize, 22), @offsetOf(MfaGemmParamsContract, "D_trans"));
    try std.testing.expectEqual(@as(usize, 23), @offsetOf(MfaGemmParamsContract, "fused_bias"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(MfaGemmParamsContract, "register_float"));
    try std.testing.expectEqual(@as(usize, 25), @offsetOf(MfaGemmParamsContract, "use_neural_accelerators"));
    // 2 bytes of padding here to reach u32 alignment.
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(MfaGemmParamsContract, "batch_dimension"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(MfaGemmParamsContract, "batch_stride_a"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(MfaGemmParamsContract, "batch_stride_b"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(MfaGemmParamsContract, "batch_stride_c"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(MfaGemmParamsContract, "batch_stride_d"));
}
