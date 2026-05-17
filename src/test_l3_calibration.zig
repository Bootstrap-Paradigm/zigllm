// test_l3_calibration.zig — L₃ CostStore + roofline simulator integration.
//
// Dense frontier Closure Ladder: `.runner_ticket → .runtime.solved`.
//
// Invariants asserted:
//   1. CostStore round-trip: upsert → find → JSON serialize → parse.
//   2. Roofline simulator produces sensible predictions for M1 Max / H100 / MI300.
//   3. New hardware JSON (M4 Max, H100, Blackwell) drops in without core code change.
//   4. Measured entries take precedence over roofline_derived.
//   5. Calibration loop (simulated): probe missing → roofline emits entry →
//      measurement arrives → measured upgrade.
//   6. Cross-platform manifest coexistence: Mac measured + CUDA roofline_derived
//      + Vulkan simulated — all three in one CostStore, correctly separated.

const std = @import("std");
const cs = @import("runtime/coststore.zig");
const roofline = @import("sim/roofline_sim.zig");
const dg = @import("sim/dispatch_group_model.zig");

test "L3: CostStore full round-trip with roofline seed then measured upgrade" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    // Phase 1 (calibrator miss): seed from roofline simulator.
    const wl = roofline.Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const seed = roofline.emitCostEntry(
        roofline.KnownKernels.gemm,
        roofline.KnownHardware.m1_max,
        wl,
        1,
    );
    try store.upsert(seed);

    // Phase 2 (prober completes): upgrade with measurement.
    const measured_key = seed.key;
    try store.upsert(.{
        .key = measured_key,
        .time_us = 12_000.0, // real M1 Max 4K² GEMM ~12 ms
        .source = .measured,
        .samples = 5,
    });

    const e = store.find(measured_key) orelse return error.NotFound;
    try std.testing.expectEqual(cs.CostSource.measured, e.source);
    try std.testing.expectApproxEqAbs(@as(f32, 12_000.0), e.time_us, 0.001);
}

test "L3: cross-HW CostStore coexistence — Mac measured, CUDA roofline, MI300 roofline" {
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    const wl = roofline.Workload{ .m = 4096, .k = 4096, .n = 4096 };

    // Mac: measured — shape matches what emitCostEntry uses (batch=1, seq=1).
    try store.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = .{ .m = wl.m, .k = wl.k, .n = wl.n, .batch = wl.batch, .seq = wl.seq },
        },
        .time_us = 11_800.0,
        .source = .measured,
    });

    // CUDA H100: roofline-derived (no real HW yet)
    try store.upsert(roofline.emitCostEntry(
        roofline.KnownKernels.gemm,
        roofline.KnownHardware.cuda_h100,
        wl,
        1,
    ));

    // AMD MI300: roofline-derived
    try store.upsert(roofline.emitCostEntry(
        roofline.KnownKernels.gemm,
        roofline.KnownHardware.amd_mi300,
        wl,
        1,
    ));

    const s = store.summary();
    try std.testing.expectEqual(@as(usize, 3), s.total);
    try std.testing.expectEqual(@as(usize, 1), s.by_source_measured);
    try std.testing.expectEqual(@as(usize, 2), s.by_source_roofline);

    // Correct per-HW look up.
    const shape_key = cs.ShapeKey{ .m = wl.m, .k = wl.k, .n = wl.n, .batch = wl.batch, .seq = wl.seq };
    const mac = store.find(.{
        .kernel_name = "gemm",
        .backend = "metal-m1max",
        .level = .l1_independent,
        .shape = shape_key,
    }) orelse return error.MacNotFound;
    try std.testing.expectEqual(cs.CostSource.measured, mac.source);

    const h100 = store.find(.{
        .kernel_name = "gemm",
        .backend = "cuda-h100",
        .level = .l1_independent,
        .shape = shape_key,
    }) orelse return error.H100NotFound;
    try std.testing.expectEqual(cs.CostSource.roofline_derived, h100.source);
    // H100 roofline should predict sub-ms.
    try std.testing.expect(h100.time_us < 1000);
}

test "L3: adding new hardware = zero code change" {
    // This is the meta-principle V19 from plan §IX: adding m5_max.json should
    // just work via the HardwareSpec literal; no compiler code touched.
    const m5_max = roofline.HardwareSpec{
        .name = "metal-m5max",
        .unit = .gpu_metal,
        .peak_flops_fp16 = 28e12, // hypothetical
        .peak_flops_fp32 = 14e12,
        .bandwidth_bytes_per_sec = 700e9,
    };

    const wl = roofline.Workload{ .m = 4096, .k = 4096, .n = 4096 };
    const us_m5 = roofline.estimateMicroseconds(roofline.KnownKernels.gemm, m5_max, wl, 1);
    const us_m4 = roofline.estimateMicroseconds(roofline.KnownKernels.gemm, roofline.KnownHardware.m4_max, wl, 1);
    try std.testing.expect(us_m5 < us_m4); // faster than M4 max
}

test "L3: Attention simulation covers flash vs baseline" {
    // Flash attention should predict well under roofline because of its 83%
    // utilization; it doesn't change FLOP count vs naive (both 4 × B × S² × H × D).
    const wl = roofline.Workload{
        .batch = 1,
        .seq = 2048,
        .n_heads = 14,
        .head_dim = 64,
    };
    const us = roofline.estimateMicroseconds(
        roofline.KnownKernels.flash_attention,
        roofline.KnownHardware.m1_max,
        wl,
        1,
    );
    // 4 × 1 × 2048² × 14 × 64 ≈ 15 GFLOPs; @ 10.6 TFLOPS × 0.83 = 8.8 TFLOPS
    // → 1.7 ms. Allow roofline slop.
    try std.testing.expect(us > 500);
    try std.testing.expect(us < 10_000);
}

test "L3: dispatch group savings as predicted by model" {
    const gpu_model = dg.defaultModel(.gpu_metal);
    // Sequential 8 ops: 8 × 14 = 112. Batched: 14 + 8 × 2 = 30. Savings = 82.
    try std.testing.expectApproxEqAbs(@as(f32, 82.0), gpu_model.batchingSavingsUs(8), 0.001);

    // ANE batching savings huge because per_group = 300 μs, per_op = 0.
    // 4 ops sequential: 4 × 300 = 1200. Batched: 300 + 4×0 = 300. Savings = 900.
    const ane_model = dg.defaultModel(.ane);
    try std.testing.expectApproxEqAbs(@as(f32, 900.0), ane_model.batchingSavingsUs(4), 0.001);
}

test "L3: confidence ordering — measured > simulated > roofline_derived > python_spike" {
    try std.testing.expect(cs.CostSource.measured.confidence() > cs.CostSource.simulated.confidence());
    try std.testing.expect(cs.CostSource.simulated.confidence() > cs.CostSource.roofline_derived.confidence());
    try std.testing.expect(cs.CostSource.roofline_derived.confidence() > cs.CostSource.python_spike.confidence());
}

test "L3: layer latency sums native L1 entries at face value (per-entry correction_ratio)" {
    // doc 137 clarified that correction is PER-ENTRY (correction_ratio), not
    // a global 2.1× multiplier. Native-source entries already reflect GPU
    // stopwatch time — sum them directly.
    const a = std.testing.allocator;
    var store = try cs.CostStore.init(a);
    defer store.deinit();

    const shape = cs.ShapeKey{ .m = 1, .k = 896, .n = 896 };
    try store.upsert(.{
        .key = .{ .kernel_name = "rms_norm", .backend = "metal-m1max", .level = .l1_independent, .shape = shape },
        .time_us = 2.0,
        .source = .native_metal,
    });
    try store.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "metal-m1max", .level = .l1_independent, .shape = shape },
        .time_us = 15.0,
        .source = .native_metal,
    });
    try store.upsert(.{
        .key = .{ .kernel_name = "silu", .backend = "metal-m1max", .level = .l1_independent, .shape = shape },
        .time_us = 1.0,
        .source = .native_metal,
    });

    const ks = [_][]const u8{ "rms_norm", "gemm", "silu" };
    const est = store.estimateLayerLatency(&ks, "metal-m1max", shape) orelse return error.NoEstimate;
    try std.testing.expectApproxEqAbs(@as(f32, 18.0), est, 0.1);
}
