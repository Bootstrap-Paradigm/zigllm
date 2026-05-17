// algebra_embed_provider.zig — minimal glue: algebra embedding lane → retrieval.Provider.
//
// Why this file exists:
//   - retrieval.Provider wants a synchronous `embed(jobs)` vtable today.
//   - the algebra runtime does NOT yet expose a stable `embedBatch`/`n_dim`
//     retrieval seam comparable to `engine.Engine.embedBatch`.
//   - touching retrieval core or shared backend hot files to fake that seam
//     would be dishonest and conflict-prone.
//
// So this adapter does two things and no more:
//   1. It binds retrieval.Provider to the algebra capability algebra
//      (`UnifiedAlgebraBackend.routeOp(.embedding, numeric)`), so the
//      provider shape knows which algebra lane would own embedding.
//   2. It accepts an OPTIONAL tiny runtime hook. With no hook, the provider
//      is an honest scaffold that marks results as not wired. With a hook,
//      it becomes live without changing retrieval/ core files.
//
// Non-goals:
//   - no fake multi-provider fallback chain inside the adapter
//   - no direct dependency on backend_algebra.zig or IREE runtime objects
//   - no changes to retrieval/bm25/vector_store/analyzer shared files

const std = @import("std");
const retrieval = @import("retrieval");
const embed_provider = retrieval.embed_provider;
const algebra = @import("../backend_algebra_unified.zig");

pub const Provider = embed_provider.Provider;
pub const Job = embed_provider.Job;
pub const Request = embed_provider.Request;
pub const Result = embed_provider.Result;
pub const EmbedError = embed_provider.EmbedError;

pub const NumericClass = algebra.NumericClass;
pub const AlgebraRoute = algebra.Provider;
const UnifiedAlgebraBackend = algebra.UnifiedAlgebraBackend;

pub const InitError = error{
    ZeroDimension,
    ZeroBatch,
    UnsupportedEmbeddingNumeric,
    InvalidRuntimeStatus,
};

pub const Status = enum {
    scaffold,
    borrowed_engine,
    native_dense_fp,
    native_quantized,
    dequant_then_dense,
};

pub const Options = struct {
    /// Human-readable provider name. Borrowed; caller owns the bytes.
    name: []const u8 = "algebra/embed",
    /// Output vector dimension expected by retrieval.Provider.
    n_dim: u32,
    /// Scheduler-visible upper bound. Future live wiring should set this
    /// from the concrete algebra runtime, not from folklore.
    max_batch: u32 = 32,
    /// Upper bound on total tokens per call. Defaults to "no practical
    /// bound declared yet" so scheduler-level chunking can still operate.
    max_tokens_per_call: u32 = std.math.maxInt(u32),
    /// Numeric family for the algebra `.embedding` op. This is the
    /// execution-lane numeric, not the output vector dtype.
    numeric: NumericClass = .f16,
};

/// Minimal future-wiring seam. The real runtime is expected to live
/// elsewhere (likely another modes/ glue file) and adapt its own objects to
/// this hook, instead of pulling retrieval imports down into backend/.
pub const RuntimeHook = struct {
    /// Human-readable runtime/provider name. Borrowed.
    name: []const u8,
    impl: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Fill every job's `result.vec` and `result.tokens`.
        /// Return specific errors when possible (`InputTooLong`,
        /// `BatchTooLarge`, `LengthMismatch`, `NDimMismatch`); the adapter
        /// maps them to retrieval.Provider's coarse contract while keeping
        /// the original error in each `job.result.err`.
        embed: *const fn (impl: *anyopaque, jobs: []const Job) anyerror!void,
    };
};

pub const AlgebraEmbedProvider = struct {
    name: []const u8,
    n_dim: u32,
    max_batch: u32,
    max_tokens_per_call: u32,
    numeric: NumericClass,
    planned_route: AlgebraRoute,
    status_kind: Status,
    runtime: ?RuntimeHook = null,

    const vtable = Provider.VTable{
        .embed = &embedImpl,
    };

    pub fn initScaffold(options: Options) InitError!AlgebraEmbedProvider {
        return init(options, null, .scaffold);
    }

    pub fn initLive(options: Options, runtime: RuntimeHook) InitError!AlgebraEmbedProvider {
        return initLiveWithStatus(options, runtime, .borrowed_engine);
    }

    pub fn initLiveBorrowed(options: Options, runtime: RuntimeHook) InitError!AlgebraEmbedProvider {
        return initLiveWithStatus(options, runtime, .borrowed_engine);
    }

    pub fn initLiveNativeDense(options: Options, runtime: RuntimeHook) InitError!AlgebraEmbedProvider {
        return initLiveWithStatus(options, runtime, .native_dense_fp);
    }

    pub fn initLiveNativeQuantized(options: Options, runtime: RuntimeHook) InitError!AlgebraEmbedProvider {
        return initLiveWithStatus(options, runtime, .native_quantized);
    }

    pub fn initLiveDequantized(options: Options, runtime: RuntimeHook) InitError!AlgebraEmbedProvider {
        return initLiveWithStatus(options, runtime, .dequant_then_dense);
    }

    pub fn initLiveWithStatus(
        options: Options,
        runtime: RuntimeHook,
        truth_status: Status,
    ) InitError!AlgebraEmbedProvider {
        return init(options, runtime, truth_status);
    }

    fn init(
        options: Options,
        runtime: ?RuntimeHook,
        truth_status: Status,
    ) InitError!AlgebraEmbedProvider {
        if (options.n_dim == 0) return error.ZeroDimension;
        if (options.max_batch == 0) return error.ZeroBatch;
        if ((runtime == null) != (truth_status == .scaffold)) return error.InvalidRuntimeStatus;

        const selected_route = UnifiedAlgebraBackend.routeOp(.embedding, options.numeric) orelse
            return error.UnsupportedEmbeddingNumeric;

        const provider_name = if (runtime) |rt|
            if (rt.name.len != 0) rt.name else options.name
        else
            options.name;

        return .{
            .name = provider_name,
            .n_dim = options.n_dim,
            .max_batch = options.max_batch,
            .max_tokens_per_call = options.max_tokens_per_call,
            .numeric = options.numeric,
            .planned_route = selected_route,
            .status_kind = truth_status,
            .runtime = runtime,
        };
    }

    pub fn provider(self: *AlgebraEmbedProvider) Provider {
        return .{
            .name = self.name,
            .n_dim = self.n_dim,
            .max_batch = self.max_batch,
            .max_tokens_per_call = self.max_tokens_per_call,
            .vtable = &vtable,
            .impl = self,
        };
    }

    pub fn status(self: *const AlgebraEmbedProvider) Status {
        return self.status_kind;
    }

    pub fn isLive(self: *const AlgebraEmbedProvider) bool {
        return self.status_kind != .scaffold;
    }

    pub fn route(self: *const AlgebraEmbedProvider) AlgebraRoute {
        return self.planned_route;
    }

    pub fn routeName(self: *const AlgebraEmbedProvider) []const u8 {
        return self.planned_route.name();
    }

    pub fn pendingWiringReason(self: *const AlgebraEmbedProvider) ?[]const u8 {
        if (self.isLive()) return null;
        return "algebra embedding route exists, but no retrieval-facing runtime embed hook is wired yet";
    }

    fn embedImpl(impl: *anyopaque, jobs: []const Job) EmbedError!void {
        const self: *AlgebraEmbedProvider = @ptrCast(@alignCast(impl));

        if (self.runtime) |runtime| {
            runtime.vtable.embed(runtime.impl, jobs) catch |err| {
                for (jobs) |job| {
                    if (job.result.err == null) job.result.err = err;
                }
                return mapRuntimeError(err);
            };
            return;
        }

        for (jobs) |job| {
            job.result.err = error.AlgebraEmbeddingNotWired;
            job.result.tokens = 0;
        }
        return error.ProviderFailed;
    }
};

fn mapRuntimeError(err: anyerror) EmbedError {
    if (err == error.NDimMismatch) return error.NDimMismatch;
    if (err == error.EmptyInput) return error.EmptyInput;
    if (err == error.InputTooLong) return error.InputTooLong;
    if (err == error.BatchTooLarge) return error.BatchTooLarge;
    if (err == error.LengthMismatch) return error.LengthMismatch;
    return error.ProviderFailed;
}
