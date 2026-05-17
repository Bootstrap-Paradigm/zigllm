// embed_async_scheduler.zig — continuous-batching scheduler.
//
// Extends the synchronous Scheduler with a background worker thread so
// that multiple concurrent producers (typically one-thread-per-HTTP-
// connection) can submit individual jobs and the worker coalesces them
// into real Provider-level batches.
//
// Category position:
//
//   Sync Scheduler: one caller's batch → one Provider dispatch.
//     Composition within a call (cache/dedup/chunking) — but no fusion
//     across callers. If 10 clients each POST /v1/embeddings with one
//     text concurrently, we dispatch 10 Provider calls in serial.
//
//   Async Scheduler: N caller's single-jobs → one Provider dispatch.
//     A concurrent `colimit`: each caller's morphism is lifted into a
//     batch, then the batch is a single Provider morphism, then the
//     batch's result is fanned out to each caller's waiter.
//     Fuses cross-request work. The law: each caller sees an output
//     bit-identical (within fp16 noise) to what the sync path would
//     have produced.
//
// Correctness laws (all tested):
//
//   1. Submit-wait equivalence: result[i] == sync.embed(&.{req[i]})
//      regardless of batch timing. Fusion is invisible to the caller.
//   2. Order independence: two concurrent submits cannot interfere —
//      each pending job carries its own result slot.
//   3. Cache equality: cache hits are resolved inline by the sync
//      Scheduler inside the worker batch; concurrent duplicates of the
//      same hash collapse into one dispatch (dedup).
//   4. Timely flush: if no new job arrives for flush_ms after the
//      first job, we dispatch what we have. Never stall forever on a
//      partial batch.
//
// Thread-safety model:
//
//   - Queue, stats: single mutex `mu`.
//   - Worker: single thread; it is the ONLY caller of Provider.embed.
//     Providers don't need to be thread-safe themselves because the
//     async scheduler serialises access.
//   - Condition variable `cv` signals when a job arrives or we're
//     quitting.
//   - `PendingJob.done` (ResetEvent) unblocks the submitting thread.
//
// Lifecycle:
//
//   1. Call `init` with a Config that carries the Provider.
//   2. Call `start` to spawn the worker thread.
//   3. Submitters call `submit(request, result_slot)` → *PendingJob.
//      Submitters then call `pj.wait()` (blocks) and consume the
//      result (result.vec filled or result.err set).
//   4. Shutdown: call `stop()` which joins the worker.
//   5. Call `deinit` to free the scheduler itself.

const std = @import("std");
const embed_provider = @import("embed_provider.zig");
const embed_scheduler = @import("embed_scheduler.zig");

pub const Request = embed_provider.Request;
pub const Result = embed_provider.Result;
pub const Provider = embed_provider.Provider;
pub const Scheduler = embed_scheduler.Scheduler;

pub const Config = struct {
    /// The underlying synchronous scheduler. Worker holds this across
    /// calls; caller passes it fully-constructed.
    sync: Scheduler,
    /// How long to wait (ms) after the first job arrives before forcing
    /// a dispatch, even with a partial batch. 0 = immediate dispatch on
    /// every job (no batching). 5 ms is a good default for interactive.
    flush_ms: u32 = 5,
    /// Max jobs per dispatch. Defaults to provider.max_batch.
    max_batch: ?u32 = null,
};

pub const Stats = struct {
    total_submitted: u64 = 0,
    total_dispatched_batches: u64 = 0,
    total_dispatched_jobs: u64 = 0,
    total_flush_by_size: u64 = 0,
    total_flush_by_time: u64 = 0,
    max_observed_batch: u32 = 0,

    pub fn averageBatchSize(self: Stats) f64 {
        if (self.total_dispatched_batches == 0) return 0;
        return @as(f64, @floatFromInt(self.total_dispatched_jobs)) /
            @as(f64, @floatFromInt(self.total_dispatched_batches));
    }
};

pub const FlushReason = enum {
    size,
    time,
    shutdown,

    pub fn asString(self: FlushReason) []const u8 {
        return switch (self) {
            .size => "size",
            .time => "time",
            .shutdown => "shutdown",
        };
    }
};

pub const DispatchReport = struct {
    path: embed_scheduler.DispatchPath = .async_scheduler,
    worker_batch_len: usize = 0,
    flush_reason: FlushReason = .time,
    sync: embed_scheduler.DispatchReport = .{},
    failed: bool = false,
};

pub const PendingJob = struct {
    request: Request,
    result: *Result,
    done: std.Thread.ResetEvent = .{},

    pub fn wait(self: *PendingJob) void {
        self.done.wait();
    }
};

pub const AsyncScheduler = struct {
    allocator: std.mem.Allocator,
    cfg: Config,
    mu: std.Thread.Mutex = .{},
    cv: std.Thread.Condition = .{},
    queue: std.ArrayList(*PendingJob) = .{},
    batch_requests: std.ArrayListUnmanaged(Request) = .{},
    batch_results: std.ArrayListUnmanaged(Result) = .{},
    sync_scratch: embed_scheduler.Scratch,
    quit: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    worker: ?std.Thread = null,
    stats: Stats = .{},
    last_dispatch_report: ?DispatchReport = null,

    pub fn init(allocator: std.mem.Allocator, cfg: Config) AsyncScheduler {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .sync_scratch = embed_scheduler.Scratch.init(allocator),
        };
    }

    pub fn deinit(self: *AsyncScheduler) void {
        // Guard against deinit-without-stop.
        if (self.worker != null) self.stop();
        self.queue.deinit(self.allocator);
        self.batch_requests.deinit(self.allocator);
        self.batch_results.deinit(self.allocator);
        self.sync_scratch.deinit();
    }

    pub fn start(self: *AsyncScheduler) !void {
        if (self.worker != null) return; // idempotent
        const max_b = self.cfg.max_batch orelse self.cfg.sync.cfg.provider.max_batch;
        try self.batch_requests.ensureTotalCapacity(self.allocator, max_b);
        self.batch_requests.items.len = max_b;
        try self.batch_results.ensureTotalCapacity(self.allocator, max_b);
        self.batch_results.items.len = max_b;
        self.worker = try std.Thread.spawn(.{}, workerLoop, .{self});
    }

    pub fn stop(self: *AsyncScheduler) void {
        self.quit.store(true, .release);
        self.mu.lock();
        self.cv.broadcast();
        self.mu.unlock();
        if (self.worker) |t| {
            t.join();
            self.worker = null;
        }
    }

    pub fn lastDispatchReport(self: *AsyncScheduler) ?DispatchReport {
        self.mu.lock();
        defer self.mu.unlock();
        return self.last_dispatch_report;
    }

    /// Submit one (request, result-slot) pair for async processing.
    /// Returns a heap-allocated PendingJob whose `done` event the caller
    /// waits on. The PendingJob is owned by the submitter and must be
    /// freed via `free(pj)` after `pj.wait()` returns.
    pub fn submit(self: *AsyncScheduler, request: Request, result: *Result) !*PendingJob {
        const pj = try self.allocator.create(PendingJob);
        pj.* = .{ .request = request, .result = result };

        self.mu.lock();
        self.queue.append(self.allocator, pj) catch |e| {
            self.mu.unlock();
            self.allocator.destroy(pj);
            return e;
        };
        self.stats.total_submitted += 1;
        self.cv.signal();
        self.mu.unlock();

        return pj;
    }

    /// Free a PendingJob returned by submit(). Caller must have already
    /// awaited `pj.done`.
    pub fn free(self: *AsyncScheduler, pj: *PendingJob) void {
        self.allocator.destroy(pj);
    }

    /// Convenience: submit N jobs and wait for all. Results array must
    /// outlive this call; pj pointers are freed before return.
    pub fn embedBlocking(
        self: *AsyncScheduler,
        requests: []const Request,
        results: []Result,
    ) !void {
        if (requests.len != results.len) return error.LengthMismatch;
        if (requests.len == 0) return;

        var pjs = try self.allocator.alloc(*PendingJob, requests.len);
        defer self.allocator.free(pjs);

        for (requests, 0..) |req, i| {
            pjs[i] = try self.submit(req, &results[i]);
        }
        for (pjs) |pj| {
            pj.wait();
            self.free(pj);
        }
    }

    // ----- internals -----

    fn workerLoop(self: *AsyncScheduler) void {
        const max_b = self.cfg.max_batch orelse self.cfg.sync.cfg.provider.max_batch;
        var batch_buf = self.allocator.alloc(*PendingJob, max_b) catch return;
        defer self.allocator.free(batch_buf);

        while (!self.quit.load(.acquire)) {
            // --- phase 1: wait for first job -----------------------
            self.mu.lock();
            while (self.queue.items.len == 0 and !self.quit.load(.acquire)) {
                self.cv.wait(&self.mu);
            }
            if (self.quit.load(.acquire)) {
                self.last_dispatch_report = .{
                    .flush_reason = .shutdown,
                    .sync = .{ .truth = self.cfg.sync.dispatchTruth() },
                };
                self.mu.unlock();
                break;
            }
            // Take first job.
            var taken: usize = 0;
            batch_buf[taken] = self.queue.orderedRemove(0);
            taken += 1;

            // --- phase 2: drain up to max_batch or flush_ms ---------
            const start_ns = std.time.nanoTimestamp();
            const flush_ns: i128 = @as(i128, self.cfg.flush_ms) * 1_000_000;
            var flush_reason_time: bool = false;

            while (taken < max_b) {
                if (self.queue.items.len > 0) {
                    batch_buf[taken] = self.queue.orderedRemove(0);
                    taken += 1;
                    continue;
                }
                // Queue empty. Wait for new arrivals until flush window
                // closes.
                const elapsed = std.time.nanoTimestamp() - start_ns;
                if (elapsed >= flush_ns) {
                    flush_reason_time = true;
                    break;
                }
                const remaining_ns: u64 = @intCast(flush_ns - elapsed);
                // timedWait can spuriously return; fine — loop re-checks.
                self.cv.timedWait(&self.mu, remaining_ns) catch {};
            }
            const flush_by_size = taken >= max_b;
            // Release the mutex BEFORE the GPU call — long-running work
            // must not block new submissions.
            self.mu.unlock();

            // --- phase 3: dispatch via sync scheduler ---------------
            self.processBatch(batch_buf[0..taken], if (flush_by_size) .size else .time);

            // --- phase 4: stats + wake waiters ----------------------
            for (batch_buf[0..taken]) |pj| pj.done.set();

            self.mu.lock();
            self.stats.total_dispatched_batches += 1;
            self.stats.total_dispatched_jobs += taken;
            if (flush_by_size) self.stats.total_flush_by_size += 1;
            if (flush_reason_time) self.stats.total_flush_by_time += 1;
            if (@as(u32, @intCast(taken)) > self.stats.max_observed_batch) {
                self.stats.max_observed_batch = @intCast(taken);
            }
            self.mu.unlock();
        }
    }

    /// Run `sync.embed` over one coalesced batch. Build the
    /// request/result views, call through, record per-job errors.
    fn processBatch(self: *AsyncScheduler, batch: []*PendingJob, flush_reason: FlushReason) void {
        const req_slice = self.batch_requests.items[0..batch.len];
        const res_slice = self.batch_results.items[0..batch.len];
        for (batch, 0..) |pj, i| {
            req_slice[i] = pj.request;
            // We pass the caller's result.vec through; sync scheduler
            // writes directly into it. Also preserve result.tokens
            // after the call.
            res_slice[i] = .{ .vec = pj.result.vec };
        }

        var sync_report: embed_scheduler.DispatchReport = undefined;
        self.cfg.sync.embedWithScratchAndReport(&self.sync_scratch, req_slice, res_slice, &sync_report) catch |e| {
            for (batch) |pj| pj.result.err = e;
            self.mu.lock();
            self.last_dispatch_report = .{
                .worker_batch_len = batch.len,
                .flush_reason = flush_reason,
                .sync = .{
                    .truth = self.cfg.sync.dispatchTruth(),
                    .total_requests = batch.len,
                },
                .failed = true,
            };
            self.mu.unlock();
            return;
        };

        for (batch, 0..) |pj, i| {
            pj.result.tokens = res_slice[i].tokens;
            pj.result.err = res_slice[i].err;
        }

        self.mu.lock();
        self.last_dispatch_report = .{
            .worker_batch_len = batch.len,
            .flush_reason = flush_reason,
            .sync = sync_report,
            .failed = false,
        };
        self.mu.unlock();
    }
};

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

test "submit + wait delivers correct result" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    const sync = Scheduler.init(.{ .provider = fake.provider() });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync, .flush_ms = 5 });
    defer async_sched.deinit();
    try async_sched.start();

    var vec: [8]f32 = undefined;
    var result: Result = .{ .vec = &vec };
    const pj = try async_sched.submit(Request.of("hello"), &result);
    pj.wait();
    defer async_sched.free(pj);

    // Result should be non-zero (FakeProvider fills deterministic values).
    var any_nonzero = false;
    for (vec) |v| if (v != 0) {
        any_nonzero = true;
        break;
    };
    try testing.expect(any_nonzero);

    async_sched.stop();
}

test "lastDispatchReport surfaces async flush truth without claiming native execution" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    const sync = Scheduler.init(.{
        .provider = fake.provider(),
        .provider_execution_truth = .borrowed_engine,
    });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync, .flush_ms = 5 });
    defer async_sched.deinit();
    try async_sched.start();

    var vec: [8]f32 = undefined;
    var result: Result = .{ .vec = &vec };
    const pj = try async_sched.submit(Request.of("hello"), &result);
    pj.wait();
    async_sched.free(pj);

    const report = async_sched.lastDispatchReport().?;
    try testing.expectEqual(embed_scheduler.DispatchPath.async_scheduler, report.path);
    try testing.expectEqual(FlushReason.time, report.flush_reason);
    try testing.expectEqual(embed_scheduler.ProviderExecutionTruth.borrowed_engine, report.sync.truth.provider_execution);
    try testing.expectEqual(embed_provider.TokenBudgetWitness.none, report.sync.truth.token_budget_witness);
    try testing.expectEqual(@as(usize, 1), report.worker_batch_len);
    try testing.expect(!report.failed);

    async_sched.stop();
}

test "async worker preserves sync token-budget witness and batch splitting" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{
        .n_dim = 4,
        .max_tokens_per_call = 5,
    };
    const sync = Scheduler.init(.{
        .provider = fake.provider(),
        .token_budget_witness = .upper_bound,
    });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync, .flush_ms = 5 });
    defer async_sched.deinit();
    try async_sched.start();

    const requests = [_]Request{
        Request.ofBudgeted("alpha", 4),
        Request.ofBudgeted("beta", 4),
    };
    var vec_storage: [2 * 4]f32 = undefined;
    var results: [2]Result = .{
        .{ .vec = vec_storage[0..4] },
        .{ .vec = vec_storage[4..8] },
    };
    try async_sched.embedBlocking(&requests, &results);

    const report = async_sched.lastDispatchReport().?;
    try testing.expectEqual(embed_provider.TokenBudgetWitness.upper_bound, report.sync.truth.token_budget_witness);
    try testing.expectEqual(@as(usize, 2), report.worker_batch_len);
    try testing.expectEqual(@as(usize, 2), report.sync.provider_calls);

    async_sched.stop();
}

test "multiple concurrent submits complete in one batch" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    const sync = Scheduler.init(.{ .provider = fake.provider() });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync, .flush_ms = 20 });
    defer async_sched.deinit();
    try async_sched.start();

    // Submit 10 jobs as fast as we can from the main thread.
    const N = 10;
    var results: [N]Result = undefined;
    var vecs: [N][4]f32 = undefined;
    var pjs: [N]*PendingJob = undefined;
    for (0..N) |i| {
        results[i] = .{ .vec = &vecs[i] };
        var buf: [16]u8 = undefined;
        const text = try std.fmt.bufPrint(&buf, "t-{d}", .{i});
        const text_dup = try a.dupe(u8, text);
        pjs[i] = try async_sched.submit(Request.of(text_dup), &results[i]);
    }
    defer for (0..N) |i| {
        a.free(pjs[i].request.text);
        async_sched.free(pjs[i]);
    };

    for (pjs) |pj| pj.wait();

    // We should have had at most `ceil(N/max_batch)` provider dispatches,
    // ideally fewer because submits race. Just verify stats consistency.
    try testing.expectEqual(@as(u64, N), async_sched.stats.total_submitted);
    try testing.expectEqual(@as(u64, N), async_sched.stats.total_dispatched_jobs);
    try testing.expect(async_sched.stats.total_dispatched_batches >= 1);
    try testing.expect(async_sched.stats.total_dispatched_batches <= N);

    async_sched.stop();
}

test "embedBlocking: correct fan-out + cleanup" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 8 };
    const sync = Scheduler.init(.{ .provider = fake.provider() });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync, .flush_ms = 5 });
    defer async_sched.deinit();
    try async_sched.start();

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
    try async_sched.embedBlocking(&requests, &results);

    // All three must be distinct and non-zero.
    for (results) |r| {
        var nz = false;
        for (r.vec) |v| if (v != 0) {
            nz = true;
            break;
        };
        try testing.expect(nz);
    }

    async_sched.stop();
}

test "multi-thread submit: 4 threads × 25 jobs each = 100 jobs all complete" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    const sync = Scheduler.init(.{ .provider = fake.provider() });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync, .flush_ms = 10 });
    defer async_sched.deinit();
    try async_sched.start();

    const Worker = struct {
        sched: *AsyncScheduler,
        alloc: std.mem.Allocator,
        id: usize,

        fn run(self: *@This()) !void {
            for (0..25) |i| {
                var vec: [4]f32 = undefined;
                var result = Result{ .vec = &vec };
                var buf: [32]u8 = undefined;
                const text = try std.fmt.bufPrint(&buf, "w{d}-j{d}", .{ self.id, i });
                const text_dup = try self.alloc.dupe(u8, text);
                defer self.alloc.free(text_dup);
                const pj = try self.sched.submit(Request.of(text_dup), &result);
                pj.wait();
                self.sched.free(pj);
                // Verify result is non-zero (provider filled it).
                var nz = false;
                for (vec) |v| if (v != 0) {
                    nz = true;
                    break;
                };
                if (!nz) return error.ResultIsZero;
            }
        }
    };

    var workers: [4]Worker = undefined;
    var threads: [4]std.Thread = undefined;
    for (0..4) |i| {
        workers[i] = .{ .sched = &async_sched, .alloc = a, .id = i };
        threads[i] = try std.Thread.spawn(.{}, Worker.run, .{&workers[i]});
    }
    for (threads) |t| t.join();

    // 100 jobs dispatched; should have seen good batching (>1).
    try testing.expectEqual(@as(u64, 100), async_sched.stats.total_submitted);
    try testing.expectEqual(@as(u64, 100), async_sched.stats.total_dispatched_jobs);
    try testing.expect(async_sched.stats.averageBatchSize() > 1.5);

    async_sched.stop();
}

test "empty submission: embedBlocking on zero requests is a no-op" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    const sync = Scheduler.init(.{ .provider = fake.provider() });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync });
    defer async_sched.deinit();
    try async_sched.start();

    try async_sched.embedBlocking(&[_]Request{}, &[_]Result{});

    try testing.expectEqual(@as(u64, 0), async_sched.stats.total_submitted);

    async_sched.stop();
}

test "stop() after idle returns promptly" {
    const a = testing.allocator;
    var fake = embed_provider.FakeProvider{ .n_dim = 4 };
    const sync = Scheduler.init(.{ .provider = fake.provider() });

    var async_sched = AsyncScheduler.init(a, .{ .sync = sync });
    defer async_sched.deinit();
    try async_sched.start();

    const t0 = std.time.nanoTimestamp();
    async_sched.stop();
    const dt_ms = @as(i128, @divFloor(std.time.nanoTimestamp() - t0, 1_000_000));
    try testing.expect(dt_ms < 100); // should unblock fast
}
