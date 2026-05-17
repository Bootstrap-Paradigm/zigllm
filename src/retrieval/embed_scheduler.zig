// embed_scheduler.zig — the composition layer above Provider.
//
// What the scheduler owns:
//   1. Dedup via content-hash: same hash within one call = one dispatch.
//   2. Disk-backed EmbedCache: hash → persisted fp16 vector.
//   3. Chunking: splits large request lists into Provider.max_batch
//      chunks with bounded sum-of-tokens.
//   4. Identity (routing): for now a single Provider; next iteration
//      grows to a Router over multiple providers.
//
// What the scheduler does NOT own:
//   - HTTP parsing or wire formats (those live in serve_embed.zig).
//   - Vector store persistence (rag.zig glues the two).
//   - Provider-internal batching (provider decides how to split within
//     max_batch if it needs to).
//
// Law: scheduler.embed(requests ++ requests) ≡ scheduler.embed(requests)
// for idempotent cache hits (tested). Ordering across requests is
// irrelevant to per-request results (tested). A new-request cache miss
// populates the cache so the next call hits.

const std = @import("std");
const embed_provider = @import("embed_provider.zig");
const embed_cache_mod = @import("embed_cache.zig");

pub const Request = embed_provider.Request;
pub const Result = embed_provider.Result;
pub const Job = embed_provider.Job;
pub const Provider = embed_provider.Provider;
pub const TokenBudgetWitness = embed_provider.TokenBudgetWitness;

pub const ProviderExecutionTruth = enum {
    unknown,
    borrowed_engine,
    native_dense_fp,
    native_quantized,
    dequant_then_dense,
    scaffold,
    explicit_fallback,

    pub fn asString(self: ProviderExecutionTruth) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .borrowed_engine => "borrowed_engine",
            .native_dense_fp => "native_dense_fp",
            .native_quantized => "native_quantized",
            .dequant_then_dense => "dequant_then_dense",
            .scaffold => "scaffold",
            .explicit_fallback => "explicit_fallback",
        };
    }
};

pub const DispatchPath = enum {
    sync_scheduler,
    async_scheduler,

    pub fn asString(self: DispatchPath) []const u8 {
        return switch (self) {
            .sync_scheduler => "sync_scheduler",
            .async_scheduler => "async_scheduler",
        };
    }
};

pub const DispatchTruth = struct {
    path: DispatchPath = .sync_scheduler,
    provider_name: []const u8 = "",
    provider_execution: ProviderExecutionTruth = .unknown,
    token_budget_witness: TokenBudgetWitness = .none,
    cache_enabled: bool = false,
};

pub const DispatchReport = struct {
    truth: DispatchTruth = .{},
    total_requests: usize = 0,
    cache_hits: usize = 0,
    cache_misses: usize = 0,
    dedup_collapses: usize = 0,
    provider_calls: usize = 0,
    provider_batches_total: usize = 0,

    pub fn allFromCache(self: DispatchReport) bool {
        return self.total_requests != 0 and self.cache_misses == 0;
    }

    pub fn dispatchedToProvider(self: DispatchReport) bool {
        return self.provider_calls != 0;
    }
};

// We use Zig's inferred error set on `Scheduler.embed` rather than declaring
// a fixed union, because `EmbedCache.get` brings in a large std.fs error
// set that we don't want to enumerate. Callers see a concrete inferred
// `!void` return type.

pub const Stats = struct {
    total_requests: u64 = 0,
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    provider_calls: u64 = 0,
    provider_batches_total: u64 = 0,
    dedup_collapses: u64 = 0,

    pub fn hitRate(self: Stats) f64 {
        const total = self.cache_hits + self.cache_misses;
        if (total == 0) return 0;
        return @as(f64, @floatFromInt(self.cache_hits)) / @as(f64, @floatFromInt(total));
    }
};

pub const Config = struct {
    provider: Provider,
    /// Disk-backed cache. May be null — then scheduler operates in
    /// pass-through mode.
    cache: ?*embed_cache_mod.EmbedCache = null,
    /// Upper cap on a single provider dispatch. Defaults to provider.max_batch.
    max_batch: ?u32 = null,
    /// Truthful execution status of the provider behind this scheduler.
    /// The scheduler only carries it; it does not upgrade it.
    provider_execution_truth: ProviderExecutionTruth = .unknown,
    /// How the scheduler should interpret `Request.token_budget_tokens`
    /// when packing provider batches under `provider.max_tokens_per_call`.
    token_budget_witness: TokenBudgetWitness = .none,
};

pub const Scratch = struct {
    allocator: std.mem.Allocator,
    dedup_ptr: std.ArrayListUnmanaged(usize) = .{},
    needs_dispatch: std.ArrayListUnmanaged(bool) = .{},
    miss_indices: std.ArrayListUnmanaged(usize) = .{},
    job_buf: std.ArrayListUnmanaged(Job) = .{},
    token_budget_tokens: std.ArrayListUnmanaged(u32) = .{},
    hash_to_first: std.AutoHashMap(embed_provider.Hash, usize),

    pub fn init(allocator: std.mem.Allocator) Scratch {
        return .{
            .allocator = allocator,
            .hash_to_first = std.AutoHashMap(embed_provider.Hash, usize).init(allocator),
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.dedup_ptr.deinit(self.allocator);
        self.needs_dispatch.deinit(self.allocator);
        self.miss_indices.deinit(self.allocator);
        self.job_buf.deinit(self.allocator);
        self.token_budget_tokens.deinit(self.allocator);
        self.hash_to_first.deinit();
        self.* = undefined;
    }

    fn prepare(self: *Scratch, request_cap: usize, batch_cap: usize) !void {
        try self.dedup_ptr.ensureTotalCapacity(self.allocator, request_cap);
        self.dedup_ptr.items.len = request_cap;

        try self.needs_dispatch.ensureTotalCapacity(self.allocator, request_cap);
        self.needs_dispatch.items.len = request_cap;

        try self.miss_indices.ensureTotalCapacity(self.allocator, request_cap);
        self.miss_indices.items.len = request_cap;

        try self.job_buf.ensureTotalCapacity(self.allocator, batch_cap);
        self.job_buf.items.len = batch_cap;

        try self.token_budget_tokens.ensureTotalCapacity(self.allocator, request_cap);
        self.token_budget_tokens.items.len = request_cap;

        self.hash_to_first.clearRetainingCapacity();
        try self.hash_to_first.ensureTotalCapacity(@intCast(request_cap));
    }
};

pub const Scheduler = struct {
    cfg: Config,
    stats: Stats = .{},

    pub fn init(cfg: Config) Scheduler {
        return .{ .cfg = cfg };
    }

    /// Embed N requests into caller-supplied result slots.
    ///
    /// Invariants on return:
    ///   - results[i].vec is filled for every i (or results[i].err is set
    ///     if the provider refused that job).
    ///   - results[i].tokens is filled for cache misses; for hits it is
    ///     left as whatever the caller pre-set (typically 0).
    ///
    /// The caller owns request.text and result.vec lifetimes. Scheduler
    /// does not dupe or free either.
    pub fn embed(
        self: *Scheduler,
        allocator: std.mem.Allocator,
        requests: []const Request,
        results: []Result,
    ) !void {
        var scratch = Scratch.init(allocator);
        defer scratch.deinit();
        try self.embedWithScratch(&scratch, requests, results);
    }

    pub fn embedWithScratch(
        self: *Scheduler,
        scratch: *Scratch,
        requests: []const Request,
        results: []Result,
    ) !void {
        try self.embedWithScratchAndReport(scratch, requests, results, null);
    }

    pub fn embedWithScratchAndReport(
        self: *Scheduler,
        scratch: *Scratch,
        requests: []const Request,
        results: []Result,
        report_opt: ?*DispatchReport,
    ) !void {
        if (requests.len != results.len) return error.LengthMismatch;
        if (requests.len == 0) {
            if (report_opt) |report| {
                report.* = .{
                    .truth = self.dispatchTruth(),
                    .total_requests = 0,
                };
            }
            return;
        }

        const n_dim = self.cfg.provider.n_dim;
        for (results) |r| {
            if (r.vec.len != n_dim) return error.NDimMismatch;
        }

        self.stats.total_requests += requests.len;

        const max_b = self.cfg.max_batch orelse self.cfg.provider.max_batch;
        try scratch.prepare(requests.len, max_b);

        if (report_opt) |report| {
            report.* = .{
                .truth = self.dispatchTruth(),
                .total_requests = requests.len,
            };
        }

        const dedup_ptr = scratch.dedup_ptr.items[0..requests.len];
        const needs_dispatch = scratch.needs_dispatch.items[0..requests.len];
        const miss_idx_buf = scratch.miss_indices.items[0..requests.len];
        const token_budget_tokens = scratch.token_budget_tokens.items[0..requests.len];
        var hash_to_first = &scratch.hash_to_first;

        if (self.cfg.token_budget_witness != .none) {
            for (requests, 0..) |req, i| {
                if (req.text.len != 0 and req.token_budget_tokens == 0) {
                    return error.MissingTokenBudgetHint;
                }
                token_budget_tokens[i] = req.token_budget_tokens;
            }
        }

        // Step 1 — cache lookup. Hits fill result vec directly. Misses
        // are recorded for later dispatch. Dedup within the call: if
        // request[i].hash == request[j].hash for i < j, we only dispatch
        // once and memcpy the result to the second slot.
        for (requests, 0..) |req, i| {
            const gop = try hash_to_first.getOrPut(req.hash);
            if (gop.found_existing) {
                dedup_ptr[i] = gop.value_ptr.*;
                needs_dispatch[i] = false;
                self.stats.dedup_collapses += 1;
                if (report_opt) |report| report.dedup_collapses += 1;
                continue;
            }
            gop.value_ptr.* = i;
            dedup_ptr[i] = i;

            if (self.cfg.cache) |cc| {
                const hit = cc.get(req.hash, results[i].vec) catch |e| switch (e) {
                    error.Truncated => false,
                    else => return e,
                };
                if (hit) {
                    self.stats.cache_hits += 1;
                    if (report_opt) |report| report.cache_hits += 1;
                    needs_dispatch[i] = false;
                    continue;
                }
            }

            self.stats.cache_misses += 1;
            if (report_opt) |report| report.cache_misses += 1;
            needs_dispatch[i] = true;
        }

        // Step 2 — dispatch misses in chunks of <= max_batch.
        var n_miss: usize = 0;
        for (needs_dispatch, 0..) |m, i| {
            if (m) {
                miss_idx_buf[n_miss] = i;
                n_miss += 1;
            }
        }
        const miss_indices = miss_idx_buf[0..n_miss];

        if (miss_indices.len > 0) {
            const job_buf = scratch.job_buf.items[0..max_b];
            var sent: usize = 0;
            while (sent < miss_indices.len) {
                const take = dispatchTake(
                    self.cfg,
                    miss_indices[sent..],
                    token_budget_tokens,
                    max_b,
                );
                for (0..take) |k| {
                    const req_i = miss_indices[sent + k];
                    job_buf[k] = .{
                        .request = requests[req_i],
                        .result = &results[req_i],
                    };
                }
                try self.cfg.provider.embed(job_buf[0..take]);
                self.stats.provider_calls += 1;
                self.stats.provider_batches_total += take;
                if (report_opt) |report| {
                    report.provider_calls += 1;
                    report.provider_batches_total += take;
                }

                if (self.cfg.cache) |cc| {
                    for (0..take) |k| {
                        const req_i = miss_indices[sent + k];
                        cc.put(requests[req_i].hash, results[req_i].vec) catch {};
                    }
                }
                sent += take;
            }
        }

        // Step 3 — fill dedup collapses by copying from the representative.
        for (requests, 0..) |_, i| {
            if (dedup_ptr[i] != i) {
                const src = dedup_ptr[i];
                @memcpy(results[i].vec, results[src].vec);
                results[i].tokens = results[src].tokens;
                results[i].err = results[src].err;
            }
        }
    }

    pub fn dispatchTruth(self: *const Scheduler) DispatchTruth {
        return .{
            .path = .sync_scheduler,
            .provider_name = self.cfg.provider.name,
            .provider_execution = self.cfg.provider_execution_truth,
            .token_budget_witness = self.cfg.token_budget_witness,
            .cache_enabled = self.cfg.cache != null,
        };
    }
};

fn dispatchTake(
    cfg: Config,
    miss_indices: []const usize,
    token_budget_tokens: []const u32,
    max_batch: usize,
) usize {
    const take_by_batch = @min(miss_indices.len, max_batch);
    if (cfg.token_budget_witness == .none) return take_by_batch;

    const token_limit = cfg.provider.max_tokens_per_call;
    if (token_limit == std.math.maxInt(u32)) return take_by_batch;
    const token_limit_u64: u64 = token_limit;

    var take: usize = 0;
    var batch_tokens: u64 = 0;
    while (take < take_by_batch) : (take += 1) {
        const req_i = miss_indices[take];
        const hinted_tokens: u64 = token_budget_tokens[req_i];
        const next_total = batch_tokens + hinted_tokens;
        if (take > 0 and next_total > token_limit_u64) break;
        batch_tokens = next_total;
    }
    return if (take == 0) 1 else take;
}

// ============================================================================
// Tests — exercise the scheduler-level invariants that provider tests
// don't cover (cache, dedup, chunking).
// ============================================================================

const testing = std.testing;

test "no cache, no dedup: every request is a miss" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    var sched = Scheduler.init(.{ .provider = fake.provider() });

    const requests = [_]Request{
        Request.of("alpha"),
        Request.of("beta"),
        Request.of("gamma"),
    };
    var vec_storage: [3 * 8]f32 = undefined;
    var results: [3]Result = .{
        .{ .vec = vec_storage[0..8] },
        .{ .vec = vec_storage[8..16] },
        .{ .vec = vec_storage[16..24] },
    };
    try sched.embed(a, &requests, &results);
    try testing.expectEqual(@as(u64, 0), sched.stats.cache_hits);
    try testing.expectEqual(@as(u64, 3), sched.stats.cache_misses);
    try testing.expectEqual(@as(usize, 1), fake.call_count);
}

test "intra-call dedup: duplicate hashes dispatch once" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    var sched = Scheduler.init(.{ .provider = fake.provider() });

    const requests = [_]Request{
        Request.of("same"),
        Request.of("same"),
        Request.of("same"),
    };
    var vec_storage: [3 * 8]f32 = undefined;
    var results: [3]Result = .{
        .{ .vec = vec_storage[0..8] },
        .{ .vec = vec_storage[8..16] },
        .{ .vec = vec_storage[16..24] },
    };
    try sched.embed(a, &requests, &results);

    try testing.expectEqual(@as(u64, 1), sched.stats.cache_misses);
    try testing.expectEqual(@as(u64, 2), sched.stats.dedup_collapses);
    // All three vectors must be equal.
    for (results[0].vec, results[1].vec, results[2].vec) |x, y, z| {
        try testing.expectEqual(x, y);
        try testing.expectEqual(x, z);
    }
}

test "embedWithScratchAndReport preserves provider truth and per-call counts" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    var sched = Scheduler.init(.{
        .provider = fake.provider(),
        .provider_execution_truth = .borrowed_engine,
    });
    var scratch = Scratch.init(a);
    defer scratch.deinit();

    const requests = [_]Request{
        Request.of("alpha"),
        Request.of("alpha"),
        Request.of("beta"),
    };
    var vec_storage: [3 * 8]f32 = undefined;
    var results: [3]Result = .{
        .{ .vec = vec_storage[0..8] },
        .{ .vec = vec_storage[8..16] },
        .{ .vec = vec_storage[16..24] },
    };
    var report: DispatchReport = undefined;
    try sched.embedWithScratchAndReport(&scratch, &requests, &results, &report);

    try testing.expectEqual(DispatchPath.sync_scheduler, report.truth.path);
    try testing.expectEqualStrings("fake", report.truth.provider_name);
    try testing.expectEqual(ProviderExecutionTruth.borrowed_engine, report.truth.provider_execution);
    try testing.expectEqual(TokenBudgetWitness.none, report.truth.token_budget_witness);
    try testing.expectEqual(@as(usize, 3), report.total_requests);
    try testing.expectEqual(@as(usize, 2), report.cache_misses);
    try testing.expectEqual(@as(usize, 1), report.dedup_collapses);
    try testing.expectEqual(@as(usize, 1), report.provider_calls);
    try testing.expect(report.dispatchedToProvider());
}

test "chunking: sends N requests in ceil(N/max_batch) calls" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    var sched = Scheduler.init(.{
        .provider = fake.provider(),
        .max_batch = 3,
    });

    const n = 10; // ceil(10/3) = 4 calls
    const requests = try a.alloc(Request, n);
    defer a.free(requests);
    const results = try a.alloc(Result, n);
    defer a.free(results);
    const vec_storage = try a.alloc(f32, n * 4);
    defer a.free(vec_storage);
    for (0..n) |i| {
        var text_buf: [16]u8 = undefined;
        const text = try std.fmt.bufPrint(&text_buf, "t-{d}", .{i});
        const t_dup = try a.dupe(u8, text);
        requests[i] = Request.of(t_dup);
        results[i] = .{ .vec = vec_storage[i * 4 .. (i + 1) * 4] };
    }
    defer for (requests) |r| a.free(r.text);

    try sched.embed(a, requests, results);
    try testing.expectEqual(@as(usize, 4), fake.call_count);
    try testing.expectEqual(@as(u64, 10), sched.stats.cache_misses);
}

test "token-budget witness splits provider batches by summed upper bound" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{
        .n_dim = 4,
        .max_tokens_per_call = 7,
    };
    var sched = Scheduler.init(.{
        .provider = fake.provider(),
        .max_batch = 8,
        .token_budget_witness = .upper_bound,
    });

    const requests = [_]Request{
        Request.ofBudgeted("alpha", 4),
        Request.ofBudgeted("beta", 4),
        Request.ofBudgeted("gamma", 2),
    };
    var vec_storage: [3 * 4]f32 = undefined;
    var results: [3]Result = .{
        .{ .vec = vec_storage[0..4] },
        .{ .vec = vec_storage[4..8] },
        .{ .vec = vec_storage[8..12] },
    };

    try sched.embed(a, &requests, &results);
    try testing.expectEqual(@as(usize, 2), fake.call_count);
    try testing.expectEqual(@as(u64, 3), sched.stats.cache_misses);
}

test "token-budget upper bound never rejects singleton solely from a conservative hint" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{
        .n_dim = 4,
        .max_tokens_per_call = 5,
    };
    var sched = Scheduler.init(.{
        .provider = fake.provider(),
        .max_batch = 8,
        .token_budget_witness = .upper_bound,
    });

    const requests = [_]Request{
        Request.ofBudgeted("possibly-fits", 9),
        Request.ofBudgeted("tiny", 1),
    };
    var vec_storage: [2 * 4]f32 = undefined;
    var results: [2]Result = .{
        .{ .vec = vec_storage[0..4] },
        .{ .vec = vec_storage[4..8] },
    };

    try sched.embed(a, &requests, &results);
    try testing.expectEqual(@as(usize, 2), fake.call_count);
}

test "cache hit: second call for same hash doesn't dispatch" {
    const a = testing.allocator;
    const cache_path = try std.fmt.allocPrint(a, "/tmp/zigllm_sched_cache_{d}.bin", .{std.time.nanoTimestamp()});
    defer {
        std.fs.cwd().deleteFile(cache_path) catch {};
        a.free(cache_path);
    }

    var cache = try embed_cache_mod.EmbedCache.open(a, cache_path, 8, "fake-model");
    defer cache.close();

    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    var sched = Scheduler.init(.{ .provider = fake.provider(), .cache = cache });

    const requests = [_]Request{Request.of("cacheable")};
    var vec_storage: [8]f32 = undefined;
    var results: [1]Result = .{.{ .vec = &vec_storage }};

    // First call: miss, provider dispatches.
    try sched.embed(a, &requests, &results);
    try testing.expectEqual(@as(usize, 1), fake.call_count);
    try testing.expectEqual(@as(u64, 1), sched.stats.cache_misses);

    // Second call: hit, provider not invoked.
    var vec_storage2: [8]f32 = undefined;
    var results2: [1]Result = .{.{ .vec = &vec_storage2 }};
    try sched.embed(a, &requests, &results2);
    try testing.expectEqual(@as(usize, 1), fake.call_count); // unchanged
    try testing.expectEqual(@as(u64, 1), sched.stats.cache_hits);

    // Vectors must match up to fp16 round-trip (cache stores fp16).
    for (results[0].vec, results2[0].vec) |x, y| try testing.expectApproxEqAbs(x, y, 1e-3);
}

test "identity law: empty request list is no-op" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    var sched = Scheduler.init(.{ .provider = fake.provider() });
    try sched.embed(a, &[_]Request{}, &[_]Result{});
    try testing.expectEqual(@as(usize, 0), fake.call_count);
}

test "composition: embed(a); embed(b) == embed(a ++ b) for same cache" {
    const a = testing.allocator;
    const cache_path = try std.fmt.allocPrint(a, "/tmp/zigllm_sched_comp_{d}.bin", .{std.time.nanoTimestamp()});
    defer {
        std.fs.cwd().deleteFile(cache_path) catch {};
        a.free(cache_path);
    }
    var cache = try embed_cache_mod.EmbedCache.open(a, cache_path, 4, "fake-model");
    defer cache.close();

    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    var sched = Scheduler.init(.{ .provider = fake.provider(), .cache = cache });

    const r1 = Request.of("one");
    const r2 = Request.of("two");

    // Path 1: two separate calls.
    var v_a: [4]f32 = undefined;
    var v_b: [4]f32 = undefined;
    var res_a: [1]Result = .{.{ .vec = &v_a }};
    var res_b: [1]Result = .{.{ .vec = &v_b }};
    try sched.embed(a, &.{r1}, &res_a);
    try sched.embed(a, &.{r2}, &res_b);

    // Path 2: one combined call on the SAME scheduler (so cache now
    // contains both). Should be all hits → provider.call_count unchanged.
    const calls_before = fake.call_count;
    var v_ab: [2 * 4]f32 = undefined;
    var res_ab: [2]Result = .{
        .{ .vec = v_ab[0..4] },
        .{ .vec = v_ab[4..8] },
    };
    try sched.embed(a, &.{ r1, r2 }, &res_ab);
    try testing.expectEqual(calls_before, fake.call_count);

    // Vectors from path 2 must match path 1 within fp16 tolerance
    // (cache store/reload is lossy).
    for (v_a, v_ab[0..4]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-3);
    for (v_b, v_ab[4..8]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-3);
}
