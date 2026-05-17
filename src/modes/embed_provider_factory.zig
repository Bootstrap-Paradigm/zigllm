const std = @import("std");
const build_config = @import("config");
const engine_mod = @import("engine");
const retrieval = @import("retrieval");
const llamacpp_provider = @import("llamacpp_provider.zig");
const algebra_backend = if (build_config.backend == .algebra) @import("../backend_algebra.zig") else void;

const use_algebra_provider = build_config.backend == .algebra;

pub const Engine = engine_mod.Engine;
pub const EngineConfig = engine_mod.EngineConfig;
pub const Provider = retrieval.Provider;
pub const Job = retrieval.EmbedJob;
pub const TokenBudgetWitness = retrieval.embed_provider.TokenBudgetWitness;

pub const Kind = enum {
    llama_cpp,
    algebra,
};

fn llamaTokenUpperBound(text: []const u8) u32 {
    const extra: usize = if (text.len > 0) 1 else 0;
    const total = text.len + extra;
    return @intCast(@min(total, std.math.maxInt(u32)));
}

pub const EmbedProviderInstance = if (use_algebra_provider) struct {
    allocator: std.mem.Allocator,
    name_buf: []u8,
    owned_engine: ?*Engine = null,
    runtime: algebra_backend.EmbeddingRuntime,
    /// Truthful runtime witness for the currently wired algebra-owned
    /// embedding shell. Today this may still report borrowed execution.
    witness: algebra_backend.EmbeddingWitness,

    const vtable = Provider.VTable{
        .embed = &embedImpl,
    };

    fn pendingInitErrorFromPlan(plan: algebra_backend.EmbeddingArtifactPlan) anyerror {
        if (plan.route_admission) |route| switch (route) {
            .deferred => |deferred| return switch (deferred.admission_reason) {
                .quantized_embedding_needs_concrete_scheme => error.QuantizedEmbeddingNeedsConcreteScheme,
                .quantized_embedding_needs_layout_tag => error.QuantizedEmbeddingNeedsLayoutTag,
                .quantized_embedding_provider_admission_pending => error.QuantizedEmbeddingProviderAdmissionPending,
                else => error.EmbeddingArtifactRuntimePending,
            },
            .blocked => return error.EmbeddingArtifactBlocked,
            .admitted => {},
        };

        return switch (plan.import_runtime_class) {
            .config_only_scaffold => error.ConfigOnlyEmbeddingArtifact,
            else => error.EmbeddingArtifactRuntimePending,
        };
    }

    pub fn init(
        allocator: std.mem.Allocator,
        label: []const u8,
        engine: *Engine,
        max_batch: u32,
    ) !@This() {
        const name_buf = try allocator.dupe(u8, label);
        errdefer allocator.free(name_buf);

        const model_path = std.mem.sliceTo(engine.cfg.model_path, 0);
        const plan = algebra_backend.planEmbeddingArtifactPath(allocator, model_path) catch null;
        var runtime: algebra_backend.EmbeddingRuntime = undefined;
        if (plan) |admission_plan| {
            runtime = switch (admission_plan.disposition) {
                .native_dense_fp => algebra_backend.EmbeddingRuntime.initNativeDense(allocator, engine, max_batch) catch |err| switch (err) {
                    error.NativeDenseEmbeddingRequiresDenseFloatingWeights => try algebra_backend.EmbeddingRuntime.initBorrowedWithOptions(allocator, engine, max_batch, .{
                        .declared_numeric = admission_plan.weight_truth.numeric,
                    }),
                    else => return err,
                },
                .borrowed_engine => try algebra_backend.EmbeddingRuntime.initBorrowedWithOptions(allocator, engine, max_batch, .{
                    .declared_numeric = admission_plan.weight_truth.numeric,
                }),
                .pending => {
                    std.log.err("algebra embed runtime pending for {s}: {s}", .{ model_path, admission_plan.runtime_reason });
                    return pendingInitErrorFromPlan(admission_plan);
                },
            };
        } else {
            runtime = algebra_backend.EmbeddingRuntime.initNativeDense(allocator, engine, max_batch) catch |err| switch (err) {
                error.NativeDenseEmbeddingRequiresDenseFloatingWeights => try algebra_backend.EmbeddingRuntime.initBorrowed(allocator, engine, max_batch),
                else => return err,
            };
        }
        errdefer runtime.deinit();

        return .{
            .allocator = allocator,
            .name_buf = name_buf,
            .owned_engine = null,
            .witness = try runtime.embeddingWitness(),
            .runtime = runtime,
        };
    }

    pub fn initFromConfig(
        allocator: std.mem.Allocator,
        label: []const u8,
        cfg: EngineConfig,
        max_batch: u32,
    ) !@This() {
        const name_buf = try allocator.dupe(u8, label);
        errdefer allocator.free(name_buf);

        var owned_engine: ?*Engine = null;
        errdefer if (owned_engine) |eng| {
            eng.deinit();
            allocator.destroy(eng);
        };

        const model_path = std.mem.sliceTo(cfg.model_path, 0);
        const plan = try algebra_backend.planEmbeddingArtifactPath(allocator, model_path);
        var runtime: algebra_backend.EmbeddingRuntime = undefined;
        switch (plan.disposition) {
            .native_dense_fp => {
                runtime = algebra_backend.EmbeddingRuntime.initNativeDenseFromConfig(allocator, cfg, max_batch) catch |err| switch (err) {
                    error.NativeDenseEmbeddingRequiresDenseFloatingWeights => blk: {
                        const eng = try allocator.create(Engine);
                        errdefer allocator.destroy(eng);
                        eng.* = try Engine.init(allocator, cfg);
                        owned_engine = eng;
                        break :blk try algebra_backend.EmbeddingRuntime.initBorrowedWithOptions(allocator, eng, max_batch, .{
                            .declared_numeric = plan.weight_truth.numeric,
                        });
                    },
                    else => return err,
                };
            },
            .borrowed_engine => {
                const eng = try allocator.create(Engine);
                errdefer allocator.destroy(eng);
                eng.* = try Engine.init(allocator, cfg);
                owned_engine = eng;
                runtime = try algebra_backend.EmbeddingRuntime.initBorrowedWithOptions(allocator, eng, max_batch, .{
                    .declared_numeric = plan.weight_truth.numeric,
                });
            },
            .pending => {
                std.log.err("algebra embed runtime pending for {s}: {s}", .{ model_path, plan.runtime_reason });
                return pendingInitErrorFromPlan(plan);
            },
        }
        errdefer runtime.deinit();

        return .{
            .allocator = allocator,
            .name_buf = name_buf,
            .owned_engine = owned_engine,
            .witness = try runtime.embeddingWitness(),
            .runtime = runtime,
        };
    }

    pub fn deinit(self: *@This()) void {
        self.runtime.deinit();
        if (self.owned_engine) |eng| {
            eng.deinit();
            self.allocator.destroy(eng);
        }
        self.allocator.free(self.name_buf);
    }

    pub fn provider(self: *@This()) Provider {
        return .{
            .name = self.name_buf,
            .n_dim = self.witness.n_dim,
            .max_batch = self.witness.max_batch,
            .max_tokens_per_call = self.witness.max_tokens_per_call,
            .vtable = &vtable,
            .impl = &self.runtime,
        };
    }

    pub fn kind(_: *const @This()) Kind {
        return .algebra;
    }

    pub fn embeddingWitness(self: *const @This()) algebra_backend.EmbeddingWitness {
        return self.witness;
    }

    pub fn executionTruth(self: *const @This()) algebra_backend.EmbeddingExecutionTruth {
        return self.witness.execution_truth;
    }

    pub fn weightTruth(self: *const @This()) algebra_backend.EmbeddingWeightTruth {
        return self.witness.weight_truth;
    }

    pub fn tokenBudgetWitness(self: *const @This()) TokenBudgetWitness {
        return switch (self.witness.token_budget_witness) {
            .upper_bound => .upper_bound,
            // Even if a future algebra runtime can prove exact counts,
            // the current request staging lane still only materialises
            // one cheap budget hint. Downgrade here rather than lie.
            .exact => .upper_bound,
        };
    }

    pub fn tokenBudgetHint(self: *const @This(), text: []const u8) u32 {
        return self.runtime.tokenUpperBound(text);
    }

    pub fn name(self: *@This()) []const u8 {
        return self.provider().name;
    }

    fn embedImpl(impl: *anyopaque, jobs: []const Job) retrieval.embed_provider.EmbedError!void {
        const runtime: *algebra_backend.EmbeddingRuntime = @ptrCast(@alignCast(impl));
        const N = jobs.len;
        if (N > runtime.batch_texts.len) return error.BatchTooLarge;

        for (jobs, 0..) |job, i| {
            runtime.batch_texts[i] = job.request.text;
            runtime.batch_out_vecs[i] = job.result.vec;
        }

        runtime.embedBatch(
            runtime.batch_texts[0..N],
            runtime.batch_out_vecs[0..N],
            runtime.batch_tok_counts[0..N],
        ) catch |err| {
            const mapped: anyerror = err;
            for (jobs) |job| job.result.err = err;
            return switch (mapped) {
                error.NDimMismatch => error.NDimMismatch,
                error.EmptyInput => error.EmptyInput,
                error.InputTooLong => error.InputTooLong,
                error.Tokenize => error.InputTooLong,
                error.BatchTooLarge => error.BatchTooLarge,
                error.BatchFull => if (N == 1) error.InputTooLong else error.BatchTooLarge,
                error.LengthMismatch => error.LengthMismatch,
                else => error.ProviderFailed,
            };
        };

        for (jobs, 0..) |job, i| {
            job.result.tokens = @intCast(runtime.batch_tok_counts[i]);
            job.result.err = null;
        }
    }
} else struct {
    inner: *llamacpp_provider.LlamaCppProvider,

    pub fn init(
        allocator: std.mem.Allocator,
        label: []const u8,
        engine: *Engine,
        max_batch: u32,
    ) !@This() {
        return .{
            .inner = try llamacpp_provider.LlamaCppProvider.init(allocator, label, engine, max_batch),
        };
    }

    pub fn deinit(self: *@This()) void {
        self.inner.deinit();
    }

    pub fn provider(self: *@This()) Provider {
        return self.inner.provider();
    }

    pub fn kind(_: *const @This()) Kind {
        return .llama_cpp;
    }

    pub fn tokenBudgetWitness(self: *const @This()) TokenBudgetWitness {
        _ = self;
        return .upper_bound;
    }

    pub fn tokenBudgetHint(self: *const @This(), text: []const u8) u32 {
        _ = self;
        return llamaTokenUpperBound(text);
    }

    pub fn name(self: *@This()) []const u8 {
        return self.provider().name;
    }
};

pub fn init(
    allocator: std.mem.Allocator,
    label: []const u8,
    engine: *Engine,
    max_batch: u32,
) !EmbedProviderInstance {
    return EmbedProviderInstance.init(allocator, label, engine, max_batch);
}

pub fn initFromConfig(
    allocator: std.mem.Allocator,
    label: []const u8,
    cfg: EngineConfig,
    max_batch: u32,
) !EmbedProviderInstance {
    if (!use_algebra_provider) @compileError("initFromConfig is only available under -Dbackend=algebra");
    return EmbedProviderInstance.initFromConfig(allocator, label, cfg, max_batch);
}
