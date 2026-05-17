const std = @import("std");
const algebra_embed = @import("modes/algebra_embed_provider.zig");

const AlgebraEmbedProvider = algebra_embed.AlgebraEmbedProvider;
const RuntimeHook = algebra_embed.RuntimeHook;
const Request = algebra_embed.Request;
const Result = algebra_embed.Result;
const Job = algebra_embed.Job;
const AlgebraRoute = algebra_embed.AlgebraRoute;
const Status = algebra_embed.Status;

const FakeRuntime = struct {
    call_count: usize = 0,

    const vtable = RuntimeHook.VTable{
        .embed = &embedImpl,
    };

    fn hook(self: *FakeRuntime) RuntimeHook {
        return .{
            .name = "algebra/fake-live",
            .impl = self,
            .vtable = &vtable,
        };
    }

    fn embedImpl(impl: *anyopaque, jobs: []const Job) anyerror!void {
        const self: *FakeRuntime = @ptrCast(@alignCast(impl));
        self.call_count += 1;
        for (jobs) |job| {
            for (job.result.vec, 0..) |*v, i| {
                v.* = @as(f32, @floatFromInt(job.request.text.len + i));
            }
            job.result.tokens = @intCast(job.request.text.len);
            job.result.err = null;
        }
    }
};

const FailingRuntime = struct {
    const vtable = RuntimeHook.VTable{
        .embed = &embedImpl,
    };

    fn hook() RuntimeHook {
        return .{
            .name = "algebra/fail",
            .impl = undefined,
            .vtable = &vtable,
        };
    }

    fn embedImpl(_: *anyopaque, jobs: []const Job) anyerror!void {
        for (jobs) |job| job.result.err = error.InputTooLong;
        return error.InputTooLong;
    }
};

test "initScaffold records algebra route but remains honest scaffold" {
    var adapter = try AlgebraEmbedProvider.initScaffold(.{
        .n_dim = 4,
        .numeric = .f16,
    });

    try std.testing.expectEqual(Status.scaffold, adapter.status());
    try std.testing.expectEqual(AlgebraRoute.llama_cpp, adapter.route());
    try std.testing.expectEqualStrings("llama_cpp", adapter.routeName());
    try std.testing.expect(adapter.pendingWiringReason() != null);
}

test "unsupported embedding numeric rejects adapter construction" {
    try std.testing.expectError(
        error.UnsupportedEmbeddingNumeric,
        AlgebraEmbedProvider.initScaffold(.{
            .n_dim = 8,
            .numeric = .i8,
        }),
    );
}

test "scaffold provider marks jobs as not wired" {
    var adapter = try AlgebraEmbedProvider.initScaffold(.{
        .n_dim = 4,
        .numeric = .f16,
    });
    const provider = adapter.provider();

    var vec = [_]f32{ 0, 0, 0, 0 };
    var result = Result{ .vec = vec[0..] };
    const job = Job{
        .request = Request.of("hello"),
        .result = &result,
    };

    try std.testing.expectError(error.ProviderFailed, provider.embed(&.{job}));
    try std.testing.expect(result.err != null);
    try std.testing.expect(result.err.? == error.AlgebraEmbeddingNotWired);
    try std.testing.expectEqual(@as(u32, 0), result.tokens);
}

test "live runtime hook makes provider callable without touching retrieval core" {
    var runtime = FakeRuntime{};
    var adapter = try AlgebraEmbedProvider.initLive(.{
        .name = "algebra/live",
        .n_dim = 4,
        .max_batch = 8,
        .numeric = .f16,
    }, runtime.hook());
    const provider = adapter.provider();

    var vec_a = [_]f32{ 0, 0, 0, 0 };
    var vec_b = [_]f32{ 0, 0, 0, 0 };
    var result_a = Result{ .vec = vec_a[0..] };
    var result_b = Result{ .vec = vec_b[0..] };
    const jobs = [_]Job{
        .{ .request = Request.of("a"), .result = &result_a },
        .{ .request = Request.of("hello"), .result = &result_b },
    };

    try provider.embed(jobs[0..]);
    try std.testing.expectEqual(@as(usize, 1), runtime.call_count);
    try std.testing.expectEqual(Status.borrowed_engine, adapter.status());
    try std.testing.expect(adapter.pendingWiringReason() == null);
    try std.testing.expectEqual(@as(u32, 1), result_a.tokens);
    try std.testing.expectEqual(@as(u32, 5), result_b.tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), result_a.vec[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), result_a.vec[3], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), result_b.vec[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), result_b.vec[3], 1e-6);
}

test "runtime errors are preserved per job and mapped to provider contract" {
    var adapter = try AlgebraEmbedProvider.initLive(.{
        .n_dim = 4,
        .numeric = .f16,
    }, FailingRuntime.hook());
    const provider = adapter.provider();

    var vec = [_]f32{ 0, 0, 0, 0 };
    var result = Result{ .vec = vec[0..] };
    const job = Job{
        .request = Request.of("this is too long"),
        .result = &result,
    };

    try std.testing.expectError(error.InputTooLong, provider.embed(&.{job}));
    try std.testing.expect(result.err != null);
    try std.testing.expect(result.err.? == error.InputTooLong);
}

test "explicit live truth status can distinguish native and dequantized lanes" {
    const cases = [_]struct {
        status: Status,
        init: *const fn (algebra_embed.Options, RuntimeHook) anyerror!AlgebraEmbedProvider,
    }{
        .{ .status = .native_dense_fp, .init = AlgebraEmbedProvider.initLiveNativeDense },
        .{ .status = .native_quantized, .init = AlgebraEmbedProvider.initLiveNativeQuantized },
        .{ .status = .dequant_then_dense, .init = AlgebraEmbedProvider.initLiveDequantized },
    };

    for (cases) |case| {
        var runtime = FakeRuntime{};
        var adapter = try case.init(.{
            .name = "algebra/truthful-live",
            .n_dim = 4,
            .max_batch = 8,
            .numeric = .f16,
        }, runtime.hook());
        const provider = adapter.provider();

        var vec = [_]f32{ 0, 0, 0, 0 };
        var result = Result{ .vec = vec[0..] };
        const job = Job{
            .request = Request.of("hi"),
            .result = &result,
        };

        try provider.embed(&.{job});
        try std.testing.expectEqual(case.status, adapter.status());
        try std.testing.expect(adapter.isLive());
        try std.testing.expect(adapter.pendingWiringReason() == null);
        try std.testing.expectEqual(@as(usize, 1), runtime.call_count);
        try std.testing.expectEqual(@as(u32, 2), result.tokens);
    }
}

test "scaffold status cannot be smuggled through live init" {
    var runtime = FakeRuntime{};
    try std.testing.expectError(
        error.InvalidRuntimeStatus,
        AlgebraEmbedProvider.initLiveWithStatus(.{
            .n_dim = 4,
            .numeric = .f16,
        }, runtime.hook(), .scaffold),
    );
}
