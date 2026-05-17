// test_calibration_supervisor.zig — Wave 7.2 property tests for
// CalibrationSupervisor v2.
//
// Each test CS.P1-CS.P14+ corresponds to a property in plan §7.2.
// Pure Zig + std. No HTTP, no llama.cpp. Mirrors the discipline of
// Wave 7.1's `test_grammar_cache.zig`.
//
// Run with:
//   zig build test-calibration-supervisor
//   # or directly:
//   zig test experiments/zigllm/src/test_calibration_supervisor.zig

const std = @import("std");
const testing = std.testing;
const atomic = std.atomic;

const super = @import("runtime/calibration_supervisor.zig");
const cs = @import("runtime/coststore.zig");

const CalibrationSupervisor = super.CalibrationSupervisor;
const SupervisorSpec = super.SupervisorSpec;
const ProbeDef = super.ProbeDef;
const ProbeSample = super.ProbeSample;
const State = super.State;
const LoadLevel = super.LoadLevel;

// ---------------------------------------------------------------------
// Shared probe fixtures.
// ---------------------------------------------------------------------

fn sampleFnAlwaysFalse(_: ?*anyopaque, _: *ProbeSample) bool {
    return false;
}

fn samplerGemm(_: ?*anyopaque, out: *ProbeSample) bool {
    out.* = .{
        .kernel_name = "gemm",
        .shape = .{ .m = 1, .k = 896, .n = 896 },
        .latency_us = 10.0,
        .epoch_ns = 0,
        .bs = 1,
    };
    return true;
}

fn aggregatorMean(samples: []const ProbeSample) f32 {
    var sum: f32 = 0;
    for (samples) |s| sum += s.latency_us;
    return sum / @as(f32, @floatFromInt(samples.len));
}

const probe_gemm: ProbeDef = .{
    .name = "gemm",
    .sampler_fn = samplerGemm,
    .aggregator_fn = aggregatorMean,
};

const probe_noop: ProbeDef = .{
    .name = "noop",
    .sampler_fn = sampleFnAlwaysFalse,
    .aggregator_fn = aggregatorMean,
};

// Tiny Spec — small ring so ring-overflow test is practical.
const TinySpec: SupervisorSpec = .{
    .ring_capacity = 8,
    .max_restarts = 3,
    .adaptive_downsample_factor = 4,
    .min_samples_before_throttle = 0,
    .probes = &.{probe_gemm},
};

// Larger Spec for stress tests.
const StressSpec: SupervisorSpec = .{
    .ring_capacity = 1024,
    .max_restarts = 3,
    .adaptive_downsample_factor = 4,
    .min_samples_before_throttle = 0,
    .probes = &.{probe_gemm},
};

fn makeSampleGemm() ProbeSample {
    return .{
        .kernel_name = "gemm",
        .shape = .{ .m = 1, .k = 896, .n = 896 },
        .latency_us = 12.5,
        .epoch_ns = 0,
        .bs = 1,
    };
}

// ---------------------------------------------------------------------
// CS.P1 — start/stop lifecycle: start OK, stop clears
// ---------------------------------------------------------------------
test "CS.P1 start/stop lifecycle: state transitions work" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try testing.expectEqual(State.idle, sup.status().state);
    try sup.start();
    try testing.expectEqual(State.running, sup.status().state);
    sup.stop();
    try testing.expectEqual(State.idle, sup.status().state);
    try sup.start();
    try testing.expectEqual(State.running, sup.status().state);
}

// ---------------------------------------------------------------------
// CS.P2 — double-start returns error.AlreadyStarted (no leak)
// ---------------------------------------------------------------------
test "CS.P2 double-start: errors + no leak" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();
    const result = sup.start();
    try testing.expectError(error.AlreadyStarted, result);
    // State must still be Running; no rollback.
    try testing.expectEqual(State.running, sup.status().state);
}

// ---------------------------------------------------------------------
// CS.P3 — sample atomic: 4 threads concurrent sample, counter accurate
// ---------------------------------------------------------------------
test "CS.P3 sample atomic: concurrent writers keep counter accurate" {
    const Sup = CalibrationSupervisor(StressSpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    const ThreadCtx = struct {
        sup_ref: *Sup,
        sample_count: u32,
    };
    const thread_count: u32 = 4;
    const per_thread: u32 = 250;

    const threadFn = struct {
        fn run(tctx: *ThreadCtx) void {
            var i: u32 = 0;
            while (i < tctx.sample_count) : (i += 1) {
                tctx.sup_ref.sample(probe_gemm, makeSampleGemm());
            }
        }
    }.run;

    var contexts: [thread_count]ThreadCtx = undefined;
    var threads: [thread_count]std.Thread = undefined;
    for (&contexts, 0..) |*c, i| {
        c.* = .{ .sup_ref = &sup, .sample_count = per_thread };
        threads[i] = try std.Thread.spawn(.{}, threadFn, .{c});
    }
    for (threads) |t| t.join();

    // Total samples seen by the supervisor must equal threads × per_thread.
    // samples_total counts every accepted sample (post-throttle). With
    // min_samples_before_throttle=0 and load_signal default .low, all are
    // accepted.
    const st = sup.status();
    try testing.expectEqual(
        @as(u64, thread_count * per_thread),
        st.samples_total,
    );
}

// ---------------------------------------------------------------------
// CS.P4 — restart-on-crash: up to 3 restarts happen
// ---------------------------------------------------------------------
test "CS.P4 restart-on-crash: up to max_restarts restarts" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    // Crash 1, 2 — still Running, restart counter bumps.
    sup.recordWorkerCrash();
    try testing.expectEqual(State.running, sup.status().state);
    try testing.expectEqual(@as(u64, 1), sup.status().worker_restarts);

    sup.recordWorkerCrash();
    try testing.expectEqual(State.running, sup.status().state);
    try testing.expectEqual(@as(u64, 2), sup.status().worker_restarts);

    // Crash 3 — hits max_restarts=3. Supervisor tips into Degraded on
    // this boundary.
    sup.recordWorkerCrash();
    try testing.expectEqual(State.degraded, sup.status().state);
    try testing.expectEqual(@as(u64, 3), sup.status().worker_restarts);
}

// ---------------------------------------------------------------------
// CS.P5 — degraded mode: 4th crash no-op; sample() is no-op
// ---------------------------------------------------------------------
test "CS.P5 degraded mode: sample() is a no-op" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();
    sup.recordWorkerCrash();
    sup.recordWorkerCrash();
    sup.recordWorkerCrash();
    try testing.expectEqual(State.degraded, sup.status().state);

    // 4th crash - supervisor stays in Degraded (not re-entering).
    // But we still count the restart attempt.
    sup.recordWorkerCrash();
    try testing.expectEqual(State.degraded, sup.status().state);
    // worker_restarts must not bump again — recordWorkerCrash guards
    // on Running.
    try testing.expectEqual(@as(u64, 3), sup.status().worker_restarts);

    // In Degraded, sample() drops.
    sup.sample(probe_gemm, makeSampleGemm());
    sup.sample(probe_gemm, makeSampleGemm());
    const st = sup.status();
    try testing.expectEqual(@as(u64, 0), st.samples_total);
    try testing.expect(st.samples_dropped >= 2);
}

// ---------------------------------------------------------------------
// CS.P6 — adaptive sampling: high load reduces sample acceptance
// ---------------------------------------------------------------------
fn highLoadSignal(_: *const cs.CostStore) LoadLevel {
    return .high;
}

test "CS.P6 adaptive sampling: high-load signal reduces accepts" {
    const ThrottleSpec: SupervisorSpec = .{
        .ring_capacity = 1024,
        .max_restarts = 3,
        .adaptive_downsample_factor = 4, // drop 3 of every 4
        .min_samples_before_throttle = 0, // throttle starts immediately
        .probes = &.{probe_gemm},
        .load_signal_fn = highLoadSignal,
    };
    const Sup = CalibrationSupervisor(ThrottleSpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    const n: u32 = 400;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        sup.sample(probe_gemm, makeSampleGemm());
    }

    const st = sup.status();
    // With factor=4, roughly n/4 should be accepted; rest dropped.
    // Allow generous slack since the exact modular counter walk is
    // deterministic: out of 400 samples, 100 are accepted and 300
    // dropped.
    try testing.expectEqual(@as(u64, 100), st.samples_total);
    try testing.expectEqual(@as(u64, 300), st.samples_dropped);
}

// ---------------------------------------------------------------------
// CS.P7 — bounded buffer: N > ring_capacity → oldest dropped, counter tracks
// ---------------------------------------------------------------------
test "CS.P7 bounded buffer: overflow drops oldest, drop counter tracks" {
    const Sup = CalibrationSupervisor(TinySpec); // ring_capacity=8

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    // Push 32 samples into an 8-slot ring without draining. samples_total
    // counts all 32; when step() runs, it must detect overflow and bump
    // samples_dropped by (32 - 8) = 24.
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        sup.sample(probe_gemm, makeSampleGemm());
    }

    try testing.expectEqual(@as(u64, 32), sup.status().samples_total);

    // step() detects the overrun and bumps samples_dropped.
    try sup.step();

    try testing.expect(sup.status().samples_dropped >= 24);
}

// ---------------------------------------------------------------------
// CS.P8 — atomic swap CostStore: reader sees consistent state during upsert
// ---------------------------------------------------------------------
test "CS.P8 atomic swap CostStore: step upserts without corrupting" {
    const Sup = CalibrationSupervisor(StressSpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    // Sample, step, check store has a gemm entry. The reader (find)
    // must see either "no entry yet" or a fully-formed entry — never
    // a torn / half-written CostEntry. Zig's CostStore is single-writer
    // here (step()); we validate the end state is well-formed.
    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        sup.sample(probe_gemm, makeSampleGemm());
    }
    try sup.step();

    const found = store.find(.{
        .kernel_name = "gemm",
        .backend = "live-supervisor",
        .level = .l1_independent,
        .shape = .{ .m = 1, .k = 896, .n = 896 },
        .bs = 1,
    });
    try testing.expect(found != null);
    try testing.expectApproxEqAbs(@as(f32, 12.5), found.?.time_us, 0.01);
    try testing.expectEqual(cs.CostSource.measured, found.?.source);
}

// ---------------------------------------------------------------------
// CS.P9 — schema v1 JSON round-trip: metrics JSON has expected shape
// ---------------------------------------------------------------------
test "CS.P9 schema v1 JSON: writeMetricsJson emits required fields" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();
    sup.sample(probe_gemm, makeSampleGemm());

    var buf: [1024]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try sup.writeMetricsJson(fbs.writer());
    const out = fbs.getWritten();

    try testing.expect(std.mem.indexOf(u8, out, "\"schema_version\":1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"state\":\"running\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"samples_total\":1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"ring_capacity\":8") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"worker_restarts\":0") != null);
}

// ---------------------------------------------------------------------
// CS.P10 — extension: register a new ProbeDef; supervisor loop iterates it
// ---------------------------------------------------------------------
fn samplerExtra(_: ?*anyopaque, out: *ProbeSample) bool {
    out.* = .{
        .kernel_name = "extra",
        .shape = .{ .m = 2, .k = 2, .n = 2 },
        .latency_us = 5.0,
        .epoch_ns = 0,
        .bs = 2,
    };
    return true;
}

fn aggregatorSum(samples: []const ProbeSample) f32 {
    var sum: f32 = 0;
    for (samples) |s| sum += s.latency_us;
    return sum;
}

const probe_extra: ProbeDef = .{
    .name = "extra",
    .sampler_fn = samplerExtra,
    .aggregator_fn = aggregatorSum,
};

test "CS.P10 extension: new ProbeDef iterates without supervisor edit" {
    // Build a Spec that includes both the original and a new probe —
    // zero supervisor-code edits needed.
    const TwoProbeSpec: SupervisorSpec = .{
        .ring_capacity = 32,
        .max_restarts = 3,
        .adaptive_downsample_factor = 4,
        .min_samples_before_throttle = 0,
        .probes = &.{ probe_gemm, probe_extra },
    };
    const Sup = CalibrationSupervisor(TwoProbeSpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    // Submit samples for BOTH probes.
    sup.sample(probe_gemm, .{
        .kernel_name = "gemm",
        .shape = .{ .m = 1, .k = 896, .n = 896 },
        .latency_us = 10.0,
        .bs = 1,
    });
    sup.sample(probe_extra, .{
        .kernel_name = "extra",
        .shape = .{ .m = 2, .k = 2, .n = 2 },
        .latency_us = 20.0,
        .bs = 2,
    });
    sup.sample(probe_extra, .{
        .kernel_name = "extra",
        .shape = .{ .m = 2, .k = 2, .n = 2 },
        .latency_us = 30.0,
        .bs = 2,
    });
    try sup.step();

    // Both probes must land entries in the store.
    const gemm_entry = store.find(.{
        .kernel_name = "gemm",
        .backend = "live-supervisor",
        .level = .l1_independent,
        .shape = .{ .m = 1, .k = 896, .n = 896 },
        .bs = 1,
    });
    const extra_entry = store.find(.{
        .kernel_name = "extra",
        .backend = "live-supervisor",
        .level = .l1_independent,
        .shape = .{ .m = 2, .k = 2, .n = 2 },
        .bs = 2,
    });
    try testing.expect(gemm_entry != null);
    try testing.expect(extra_entry != null);
    // extra aggregator is sum: 20 + 30 = 50
    try testing.expectApproxEqAbs(@as(f32, 50.0), extra_entry.?.time_us, 0.01);
}

// ---------------------------------------------------------------------
// CS.P11 — metrics exposed: required counters readable
// ---------------------------------------------------------------------
test "CS.P11 metrics exposed: samples_per_sec/restarts/degraded/dropped" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();
    sup.sample(probe_gemm, makeSampleGemm());
    sup.sample(probe_gemm, makeSampleGemm());
    sup.recordWorkerCrash();

    const m = sup.metrics();
    try testing.expectEqual(super.SCHEMA_VERSION, m.schema_version);
    try testing.expectEqual(State.running, m.state);
    try testing.expectEqual(@as(u64, 2), m.samples_total);
    try testing.expectEqual(@as(u64, 1), m.worker_restarts);
    try testing.expectEqual(@as(u64, 0), m.degraded_mode_entries);
    // samples_dropped can be 0 here (ring is large enough).
    // cost_delta_count starts at 0; only bumps on step() upserts.
    try testing.expectEqual(@as(u64, 0), m.cost_delta_count);
}

// ---------------------------------------------------------------------
// CS.P12 — sample hot path is zero-alloc
// ---------------------------------------------------------------------
test "CS.P12 sample hot path is zero-alloc: 1000 calls, no alloc" {
    const Sup = CalibrationSupervisor(StressSpec);

    // Use testing.allocator — it panics / fails the test on any alloc
    // that isn't freed. We install it on the store (for boot), then
    // verify sample() itself makes no allocations by using a
    // purposely-tight allocator wrapper.
    var tracking: TrackingAllocator = .{
        .inner = testing.allocator,
    };
    const tracking_allocator = tracking.allocator();

    var store = try cs.CostStore.init(tracking_allocator);
    defer store.deinit();

    var sup = try Sup.init(tracking_allocator, &store);
    defer sup.deinit();

    try sup.start();

    const before = tracking.alloc_count;
    var i: u32 = 0;
    while (i < 1000) : (i += 1) {
        sup.sample(probe_gemm, makeSampleGemm());
    }
    const after = tracking.alloc_count;

    try testing.expectEqual(before, after);
}

const TrackingAllocator = struct {
    inner: std.mem.Allocator,
    alloc_count: usize = 0,

    pub fn allocator(self: *TrackingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocImpl,
                .resize = resizeImpl,
                .remap = remapImpl,
                .free = freeImpl,
            },
        };
    }

    fn allocImpl(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *TrackingAllocator = @ptrCast(@alignCast(ctx));
        self.alloc_count += 1;
        return self.inner.vtable.alloc(self.inner.ptr, len, alignment, ra);
    }

    fn resizeImpl(
        ctx: *anyopaque,
        buf: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ra: usize,
    ) bool {
        const self: *TrackingAllocator = @ptrCast(@alignCast(ctx));
        return self.inner.vtable.resize(self.inner.ptr, buf, alignment, new_len, ra);
    }

    fn remapImpl(
        ctx: *anyopaque,
        buf: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ra: usize,
    ) ?[*]u8 {
        const self: *TrackingAllocator = @ptrCast(@alignCast(ctx));
        return self.inner.vtable.remap(self.inner.ptr, buf, alignment, new_len, ra);
    }

    fn freeImpl(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *TrackingAllocator = @ptrCast(@alignCast(ctx));
        self.inner.vtable.free(self.inner.ptr, buf, alignment, ra);
    }
};

// ---------------------------------------------------------------------
// CS.P13 — stop is idempotent
// ---------------------------------------------------------------------
test "CS.P13 stop is idempotent: stop + stop = OK" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    sup.stop(); // stop while idle — no error
    try testing.expectEqual(State.idle, sup.status().state);

    try sup.start();
    sup.stop();
    sup.stop();
    sup.stop(); // multiple stops — no panic
    try testing.expectEqual(State.idle, sup.status().state);
}

// ---------------------------------------------------------------------
// CS.P14 — sample ignored when not started
// ---------------------------------------------------------------------
test "CS.P14 sample ignored when not started: drops bump, total stays 0" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    // Never call start(). All samples should be dropped.
    sup.sample(probe_gemm, makeSampleGemm());
    sup.sample(probe_gemm, makeSampleGemm());
    sup.sample(probe_gemm, makeSampleGemm());

    const st = sup.status();
    try testing.expectEqual(State.idle, st.state);
    try testing.expectEqual(@as(u64, 0), st.samples_total);
    try testing.expectEqual(@as(u64, 3), st.samples_dropped);
}

// ---------------------------------------------------------------------
// CS.P15 — step() in idle is a no-op (does not write CostStore)
// ---------------------------------------------------------------------
test "CS.P15 step() while idle is a safe no-op" {
    const Sup = CalibrationSupervisor(TinySpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    // Never start. step() must be safe.
    try sup.step();
    try testing.expect(sup.metrics().samples_upserted == 0);
}

// ---------------------------------------------------------------------
// CS.P16 — Below-warmup threshold: throttling is disabled
// ---------------------------------------------------------------------
test "CS.P16 min_samples_before_throttle: warmup accepts all" {
    const WarmupSpec: SupervisorSpec = .{
        .ring_capacity = 1024,
        .max_restarts = 3,
        .adaptive_downsample_factor = 4,
        .min_samples_before_throttle = 50, // warmup N = 50
        .probes = &.{probe_gemm},
        .load_signal_fn = highLoadSignal, // pretend we're always under load
    };
    const Sup = CalibrationSupervisor(WarmupSpec);

    var store = try cs.CostStore.init(testing.allocator);
    defer store.deinit();

    var sup = try Sup.init(testing.allocator, &store);
    defer sup.deinit();

    try sup.start();

    // First 50 samples should all be accepted (below warmup threshold).
    var i: u32 = 0;
    while (i < 50) : (i += 1) {
        sup.sample(probe_gemm, makeSampleGemm());
    }

    const st = sup.status();
    try testing.expectEqual(@as(u64, 50), st.samples_total);
    try testing.expectEqual(@as(u64, 0), st.samples_dropped);
}
