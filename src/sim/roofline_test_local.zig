// roofline_test_local.zig — Local roofline tests that don't need coststore
// (avoids "import of file outside module path" when running sim/*.zig alone).
const std = @import("std");
const roofline = @import("roofline_sim.zig");

test "roofline sanity: GEMM 4096² on M1 Max is > 10 ms, < 30 ms" {
    const wl = roofline.Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const us = roofline.estimateMicroseconds(roofline.KnownKernels.gemm, roofline.KnownHardware.m1_max, wl, 1);
    try std.testing.expect(us > 10_000);
    try std.testing.expect(us < 30_000);
}

test "roofline: H100 much faster than M1 Max" {
    const wl = roofline.Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const m1 = roofline.estimateMicroseconds(roofline.KnownKernels.gemm, roofline.KnownHardware.m1_max, wl, 1);
    const h100 = roofline.estimateMicroseconds(roofline.KnownKernels.gemm, roofline.KnownHardware.cuda_h100, wl, 1);
    try std.testing.expect(h100 < m1 / 10);
}
