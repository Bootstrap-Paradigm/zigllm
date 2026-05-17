// embed_async_bench.zig — measure the continuous-batching payoff.
//
// Spawns N producer threads that each submit M single-text jobs to a
// shared AsyncScheduler driving a real LlamaCppProvider. Measures
// observed batch size, total wall-clock, and per-request latency
// quantiles. Compares against a baseline where each producer calls the
// synchronous Scheduler directly (no fusion).
//
// Expected pattern: async wins when `producers * flush_ms` is long
// enough to fill batches. With 8 producers and 5 ms flush window, we
// routinely see avg batch sizes in the 4-16 range, delivering real
// cross-request amortisation on small models.
//
// Usage:
//   embed-async-bench --model EMBED.gguf [--producers 8] [--jobs-per 20]
//                     [--flush-ms 5] [--mode async|sync]

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const retrieval = @import("retrieval");
const llamacpp_provider = @import("llamacpp_provider");
const gpu_layer_policy = @import("gpu_layer_policy");

const Engine = engine_mod.Engine;
const Scheduler = retrieval.Scheduler;
const AsyncScheduler = retrieval.AsyncScheduler;
const Request = retrieval.EmbedRequest;
const Result = retrieval.EmbedResult;

fn silentLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}

fn nsNow() i128 {
    return std.time.nanoTimestamp();
}
fn msSince(t0: i128) f64 {
    return @as(f64, @floatFromInt(nsNow() - t0)) / 1_000_000.0;
}

fn genText(alloc: std.mem.Allocator, worker_id: u32, idx: u32, tokens: u32) ![]u8 {
    const words = [_][]const u8{
        "machine",   "learning", "transformer", "attention", "memory",     "bandwidth",
        "quantized", "weights",  "model",       "inference", "embedding",  "vector",
        "batched",   "decode",   "kernel",      "metal",     "compute",    "graph",
        "pooled",    "cosine",   "similarity",  "hybrid",    "sparse",     "dense",
        "retrieval", "corpus",   "chunk",       "semantic",  "throughput", "latency",
    };
    var buf = std.ArrayList(u8){};
    defer buf.deinit(alloc);
    var i: u32 = 0;
    // Roughly 1 word ~ 1.2 tokens for BGE tokenizer.
    const words_needed = (tokens * 10) / 12;
    // Make text unique per (worker, idx) so cache doesn't trivialise.
    try buf.writer(alloc).print("w{d}_j{d} ", .{ worker_id, idx });
    while (i < words_needed) : (i += 1) {
        const w = words[(worker_id * 131 + idx * 17 + i * 7) % words.len];
        try buf.appendSlice(alloc, w);
        try buf.append(alloc, ' ');
    }
    return try buf.toOwnedSlice(alloc);
}

const AsyncWorker = struct {
    sched: *AsyncScheduler,
    alloc: std.mem.Allocator,
    id: u32,
    jobs_per: u32,
    tokens_per: u32,
    n_embd: u32,
    submit_times_ns: []i64,
    complete_times_ns: []i64,

    fn run(self: *AsyncWorker) void {
        for (0..self.jobs_per) |i| {
            const text = genText(self.alloc, self.id, @intCast(i), self.tokens_per) catch continue;
            defer self.alloc.free(text);
            const vec = self.alloc.alloc(f32, self.n_embd) catch continue;
            defer self.alloc.free(vec);
            var result = Result{ .vec = vec };

            const submit_t = nsNow();
            const pj = self.sched.submit(Request.of(text), &result) catch continue;
            self.submit_times_ns[i] = @intCast(submit_t);

            pj.wait();
            self.complete_times_ns[i] = @intCast(nsNow());
            self.sched.free(pj);
        }
    }
};

const SyncWorker = struct {
    sched: *Scheduler,
    mu: *std.Thread.Mutex, // serialises sync scheduler calls (not thread-safe)
    alloc: std.mem.Allocator,
    id: u32,
    jobs_per: u32,
    tokens_per: u32,
    n_embd: u32,
    submit_times_ns: []i64,
    complete_times_ns: []i64,

    fn run(self: *SyncWorker) void {
        for (0..self.jobs_per) |i| {
            const text = genText(self.alloc, self.id, @intCast(i), self.tokens_per) catch continue;
            defer self.alloc.free(text);
            const vec = self.alloc.alloc(f32, self.n_embd) catch continue;
            defer self.alloc.free(vec);

            const submit_t = nsNow();
            self.submit_times_ns[i] = @intCast(submit_t);

            self.mu.lock();
            var req = [_]Request{Request.of(text)};
            var res = [_]Result{.{ .vec = vec }};
            self.sched.embed(self.alloc, &req, &res) catch {};
            self.mu.unlock();

            self.complete_times_ns[i] = @intCast(nsNow());
        }
    }
};

fn percentileMs(sorted_ns: []i64, pct: f64) f64 {
    if (sorted_ns.len == 0) return 0;
    const idx: usize = @intFromFloat(@as(f64, @floatFromInt(sorted_ns.len - 1)) * pct);
    return @as(f64, @floatFromInt(sorted_ns[idx])) / 1_000_000.0;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var args = std.process.args();
    _ = args.next();

    var model_path: ?[]const u8 = null;
    var n_producers: u32 = 8;
    var jobs_per: u32 = 20;
    var flush_ms: u32 = 5;
    var tokens_per: u32 = 100;
    var mode_str: []const u8 = "both";
    var max_batch: u32 = 32;
    var auto_fit = false;
    var flash_attn: engine_mod.FlashAttentionMode = .auto;

    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--model")) model_path = args.next();
        if (std.mem.eql(u8, a, "--producers")) n_producers = std.fmt.parseInt(u32, args.next() orelse "8", 10) catch 8;
        if (std.mem.eql(u8, a, "--jobs-per")) jobs_per = std.fmt.parseInt(u32, args.next() orelse "20", 10) catch 20;
        if (std.mem.eql(u8, a, "--flush-ms")) flush_ms = std.fmt.parseInt(u32, args.next() orelse "5", 10) catch 5;
        if (std.mem.eql(u8, a, "--tokens")) tokens_per = std.fmt.parseInt(u32, args.next() orelse "100", 10) catch 100;
        if (std.mem.eql(u8, a, "--mode")) mode_str = args.next() orelse "both";
        if (std.mem.eql(u8, a, "--max-batch")) max_batch = std.fmt.parseInt(u32, args.next() orelse "32", 10) catch 32;
        if (std.mem.eql(u8, a, "--auto-fit")) auto_fit = true;
        if (std.mem.eql(u8, a, "--flash-attn")) {
            const mode = args.next() orelse {
                std.debug.print("ERROR: --flash-attn requires auto|on|off\n", .{});
                return;
            };
            flash_attn = engine_mod.FlashAttentionMode.parse(mode) orelse {
                std.debug.print("ERROR: --flash-attn must be auto|on|off\n", .{});
                return;
            };
        }
    }
    const mp = model_path orelse {
        std.debug.print(
            "usage: embed-async-bench --model X.gguf [--producers N] [--jobs-per M] [--flush-ms T] [--tokens K] [--mode async|sync|both] [--max-batch B] [--auto-fit] [--flash-attn auto|on|off]\n",
            .{},
        );
        return;
    };

    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    const mp_z = try alloc.dupeZ(u8, mp);
    defer alloc.free(mp_z);

    const n_ctx = @max(max_batch * (tokens_per + 32), 4096);
    const gpu_layers = if (auto_fit)
        gpu_layer_policy.autoFit(mp_z, n_ctx)
    else
        gpu_layer_policy.defaultSelection(n_ctx);
    if (gpu_layers.auto_fit_attempted) {
        if (gpu_layers.auto_fit_succeeded) {
            std.debug.print(
                "[embed-async][auto-fit] n_gpu_layers={d}, n_ctx={d}\n",
                .{ gpu_layers.n_gpu_layers, gpu_layers.n_ctx },
            );
        } else if (gpu_layers.fit_status_code) |status_code| {
            std.debug.print("[embed-async][auto-fit] failed (status={d}), using defaults\n", .{status_code});
        }
    }
    std.debug.print(
        "[embed-async][load-policy] flash_attn={s}, n_gpu_layers={d}, n_ctx={d}\n",
        .{ flash_attn.label(), gpu_layers.n_gpu_layers, gpu_layers.n_ctx },
    );

    var eng = try Engine.init(alloc, .{
        .model_path = mp_z,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = max_batch,
        .flash_attn = flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    });
    defer eng.deinit();

    const n_embd = eng.nEmbd();

    var provider_impl = try llamacpp_provider.LlamaCppProvider.init(alloc, "bench", &eng, max_batch);
    defer provider_impl.deinit();
    const provider = provider_impl.provider();

    const total_jobs = n_producers * jobs_per;

    std.debug.print(
        "\n[async-bench] model={s} n_embd={d} producers={d} jobs/prod={d} total={d} flush_ms={d} tokens/job={d} max_batch={d}\n\n",
        .{ std.fs.path.basename(mp), n_embd, n_producers, jobs_per, total_jobs, flush_ms, tokens_per, max_batch },
    );

    const do_async = std.mem.eql(u8, mode_str, "async") or std.mem.eql(u8, mode_str, "both");
    const do_sync = std.mem.eql(u8, mode_str, "sync") or std.mem.eql(u8, mode_str, "both");

    // Warm-up: one provider call so first timed batch isn't the first ever.
    {
        const v: []f32 = try alloc.alloc(f32, n_embd);
        defer alloc.free(v);
        var sync_warm = Scheduler.init(.{ .provider = provider });
        var req = [_]Request{Request.of("warm")};
        var res = [_]Result{.{ .vec = v }};
        try sync_warm.embed(alloc, &req, &res);
    }

    if (do_sync) {
        var sync_sched = Scheduler.init(.{ .provider = provider });
        var mu = std.Thread.Mutex{};

        const submit_times = try alloc.alloc(i64, total_jobs);
        defer alloc.free(submit_times);
        const complete_times = try alloc.alloc(i64, total_jobs);
        defer alloc.free(complete_times);

        const workers = try alloc.alloc(SyncWorker, n_producers);
        defer alloc.free(workers);
        const threads = try alloc.alloc(std.Thread, n_producers);
        defer alloc.free(threads);

        const t0 = nsNow();
        for (0..n_producers) |i| {
            const base = i * jobs_per;
            workers[i] = .{
                .sched = &sync_sched,
                .mu = &mu,
                .alloc = alloc,
                .id = @intCast(i),
                .jobs_per = jobs_per,
                .tokens_per = tokens_per,
                .n_embd = n_embd,
                .submit_times_ns = submit_times[base .. base + jobs_per],
                .complete_times_ns = complete_times[base .. base + jobs_per],
            };
            threads[i] = try std.Thread.spawn(.{}, SyncWorker.run, .{&workers[i]});
        }
        for (threads) |t| t.join();
        const wall_ms = msSince(t0);

        var lat_ns = try alloc.alloc(i64, total_jobs);
        defer alloc.free(lat_ns);
        for (0..total_jobs) |i| lat_ns[i] = complete_times[i] - submit_times[i];
        std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));

        std.debug.print(
            "[sync]   wall={d:.1}ms  throughput={d:.0}/s  lat(p50/p90/p99)={d:.2}/{d:.2}/{d:.2}ms\n",
            .{ wall_ms, @as(f64, @floatFromInt(total_jobs)) * 1000.0 / wall_ms, percentileMs(lat_ns, 0.5), percentileMs(lat_ns, 0.9), percentileMs(lat_ns, 0.99) },
        );
    }

    if (do_async) {
        const sync_sched = Scheduler.init(.{ .provider = provider });
        var async_sched = AsyncScheduler.init(alloc, .{
            .sync = sync_sched,
            .flush_ms = flush_ms,
            .max_batch = max_batch,
        });
        defer async_sched.deinit();
        try async_sched.start();

        const submit_times = try alloc.alloc(i64, total_jobs);
        defer alloc.free(submit_times);
        const complete_times = try alloc.alloc(i64, total_jobs);
        defer alloc.free(complete_times);

        const workers = try alloc.alloc(AsyncWorker, n_producers);
        defer alloc.free(workers);
        const threads = try alloc.alloc(std.Thread, n_producers);
        defer alloc.free(threads);

        const t0 = nsNow();
        for (0..n_producers) |i| {
            const base = i * jobs_per;
            workers[i] = .{
                .sched = &async_sched,
                .alloc = alloc,
                .id = @intCast(i),
                .jobs_per = jobs_per,
                .tokens_per = tokens_per,
                .n_embd = n_embd,
                .submit_times_ns = submit_times[base .. base + jobs_per],
                .complete_times_ns = complete_times[base .. base + jobs_per],
            };
            threads[i] = try std.Thread.spawn(.{}, AsyncWorker.run, .{&workers[i]});
        }
        for (threads) |t| t.join();
        const wall_ms = msSince(t0);

        var lat_ns = try alloc.alloc(i64, total_jobs);
        defer alloc.free(lat_ns);
        for (0..total_jobs) |i| lat_ns[i] = complete_times[i] - submit_times[i];
        std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));

        std.debug.print(
            "[async]  wall={d:.1}ms  throughput={d:.0}/s  lat(p50/p90/p99)={d:.2}/{d:.2}/{d:.2}ms\n",
            .{ wall_ms, @as(f64, @floatFromInt(total_jobs)) * 1000.0 / wall_ms, percentileMs(lat_ns, 0.5), percentileMs(lat_ns, 0.9), percentileMs(lat_ns, 0.99) },
        );
        std.debug.print(
            "         batches={d}  jobs_dispatched={d}  avg_batch={d:.2}  max_batch={d}  flush_by_time={d}  flush_by_size={d}\n",
            .{
                async_sched.stats.total_dispatched_batches,
                async_sched.stats.total_dispatched_jobs,
                async_sched.stats.averageBatchSize(),
                async_sched.stats.max_observed_batch,
                async_sched.stats.total_flush_by_time,
                async_sched.stats.total_flush_by_size,
            },
        );

        async_sched.stop();
    }
}
