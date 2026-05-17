// serve_embed.zig — embedding + RAG HTTP server.
//
// Deliberately separate from serve.zig (chat server):
//   - One process = one model. Chat and embed are different models.
//   - One focus per file: no SSE, no MCP, no prefix cache, no admission policy.
//   - Single-request loop with a non-blocking listener. Embedding is fast
//     enough that we don't need the multi-stream decode shell from serve.zig,
//     but we still want explicit listener/bootstrap/shutdown policy.
//
// Endpoints (all POST unless noted):
//   /v1/embeddings               OpenAI-compatible
//   /v1/rag/ingest               zigllm-native
//   /v1/rag/search               zigllm-native
//   /v1/rag/delete               zigllm-native
//   /v1/rag/stats?collection=X   GET
//
// All requests and responses are JSON. Errors return HTTP 4xx/5xx with a
// `{"error":"..."}` body. No auth (localhost-only binding by default,
// with opt-in bind_host / bind_all for explicit exposure).

const std = @import("std");
const build_config = @import("config");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const http_request_reader = @import("../http_request_reader.zig");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const request_ingress_budget = @import("../runtime/request_ingress_budget.zig");
const request_lease = @import("../runtime/request_lease.zig");
const Engine = engine_mod.Engine;
const AllocGuard = engine_mod.AllocGuard;
const retrieval = @import("retrieval");
const embed_provider_factory = @import("embed_provider_factory.zig");
const listener_bootstrap = @import("../runtime/http_listener_bootstrap.zig");
const READ_CHUNK = 64 * 1024;
const RequestScratchAlignment = 64;

fn printListenerBanner(listener: *const listener_bootstrap.BootstrappedListener) void {
    switch (listener.source) {
        .bound => {
            std.debug.print(
                "Listener: direct-bind {s} (backlog {d}, reuse_address={}, reuse_port={})\n",
                .{ listener.displayAddress(), listener.kernel_backlog, listener.reuse_address, listener.reuse_port },
            );
        },
        .inherited_fd => {
            std.debug.print(
                "Listener: inherited fd {d} on {s} (bind/backlog owned by supervisor)\n",
                .{ listener.inherited_fd.?, listener.displayAddress() },
            );
        },
    }
    if (listener.publicFacing()) {
        std.debug.print(
            "Edge boundary: public listener detected; keep TLS/auth/rate-limit/WAF outside the embed worker\n",
            .{},
        );
    } else {
        std.debug.print("Edge boundary: loopback/internal embed listener\n", .{});
    }
}

fn printDispatchTruth(truth: retrieval.embed_scheduler.DispatchTruth) void {
    std.debug.print(
        "Embedding dispatch truth: path={s} provider={s} execution={s} token_budget={s} cache={}\n",
        .{
            truth.path.asString(),
            truth.provider_name,
            truth.provider_execution.asString(),
            truth.token_budget_witness.asString(),
            truth.cache_enabled,
        },
    );
}

pub const ServeEmbedConfig = struct {
    model_path: [:0]const u8,
    port: u16 = 8090,
    n_ctx: u32 = 4096,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    /// HTTP request body ceiling for embed + RAG endpoints. Null means
    /// "use the serve-embed default ingress contract".
    max_http_body_bytes: ?usize = null,
    /// Directory under which collections are stored, one subdir per name.
    rag_root: []const u8 = "./zigllm_rag",
    /// Explicit bind address/IP literal. Hostnames are not supported here.
    /// When set, overrides bind_all.
    bind_host: ?[]const u8 = null,
    /// When true, bind to 0.0.0.0 instead of 127.0.0.1. Use with care.
    bind_all: bool = false,
    listen_backlog: u31 = 128,
    listen_fd: ?std.posix.fd_t = null,
    reuse_address: bool = true,
    reuse_port: bool = false,
    graceful_shutdown_timeout_ms: u32 = 30_000,
};

const RetainedRequestScratch = struct {
    alloc: std.mem.Allocator,
    backing: ?[]align(RequestScratchAlignment) u8 = null,

    fn init(alloc: std.mem.Allocator) RetainedRequestScratch {
        return .{ .alloc = alloc };
    }

    fn deinit(self: *RetainedRequestScratch) void {
        if (self.backing) |backing| self.alloc.free(backing);
        self.* = undefined;
    }

    fn acquire(
        self: *RetainedRequestScratch,
        witness: request_lease.RequestScratchWitness,
    ) !request_lease.RequestScratchLease {
        if (witness.required_bytes == 0) {
            var empty: [0]u8 = .{};
            return request_lease.RequestScratchLease.acquire(witness, empty[0..]);
        }
        if (self.backing) |backing| {
            if (backing.len >= witness.required_bytes) {
                return request_lease.RequestScratchLease.acquire(witness, backing);
            }
            self.alloc.free(backing);
        }
        self.backing = try self.alloc.alignedAlloc(
            u8,
            .fromByteUnits(RequestScratchAlignment),
            witness.required_bytes,
        );
        return request_lease.RequestScratchLease.acquire(witness, self.backing.?);
    }
};

const RetainedRequestArena = struct {
    arena: std.heap.ArenaAllocator,

    fn init(alloc: std.mem.Allocator) RetainedRequestArena {
        return .{ .arena = std.heap.ArenaAllocator.init(alloc) };
    }

    fn deinit(self: *RetainedRequestArena) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn reset(self: *RetainedRequestArena) void {
        _ = self.arena.reset(.retain_capacity);
    }

    fn allocator(self: *RetainedRequestArena) std.mem.Allocator {
        return self.arena.allocator();
    }
};

const RetainedResponseBuffer = struct {
    alloc: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .{},

    fn init(alloc: std.mem.Allocator) RetainedResponseBuffer {
        return .{ .alloc = alloc };
    }

    fn deinit(self: *RetainedResponseBuffer) void {
        self.bytes.deinit(self.alloc);
        self.* = undefined;
    }

    fn reset(self: *RetainedResponseBuffer) *std.ArrayList(u8) {
        self.bytes.clearRetainingCapacity();
        return &self.bytes;
    }
};

const ResidentCollectionRegistry = struct {
    alloc: std.mem.Allocator,
    rag_root: []const u8,
    n_embd: u32,
    model_id: []const u8,
    stores: std.StringHashMap(*retrieval.VectorStore),

    fn init(
        alloc: std.mem.Allocator,
        rag_root: []const u8,
        n_embd: u32,
        model_id: []const u8,
    ) ResidentCollectionRegistry {
        return .{
            .alloc = alloc,
            .rag_root = rag_root,
            .n_embd = n_embd,
            .model_id = model_id,
            .stores = std.StringHashMap(*retrieval.VectorStore).init(alloc),
        };
    }

    fn deinit(self: *ResidentCollectionRegistry) void {
        var it = self.stores.iterator();
        while (it.next()) |entry| {
            self.alloc.free(entry.key_ptr.*);
            entry.value_ptr.*.close();
        }
        self.stores.deinit();
        self.* = undefined;
    }

    fn getOrOpen(
        self: *ResidentCollectionRegistry,
        collection: []const u8,
        create: bool,
    ) !*retrieval.VectorStore {
        if (self.stores.get(collection)) |store| return store;

        const key = try self.alloc.dupe(u8, collection);
        errdefer self.alloc.free(key);

        const dir_path = try std.fs.path.join(self.alloc, &.{ self.rag_root, collection });
        defer self.alloc.free(dir_path);

        const store = try retrieval.VectorStore.open(self.alloc, dir_path, .{
            .n_dim = self.n_embd,
            .model_id = self.model_id,
            .create = create,
        });
        errdefer store.close();

        try self.stores.put(key, store);
        return store;
    }
};

const EmbeddingsStage = struct {
    inputs: [][]const u8,
    requests: []retrieval.EmbedRequest,
    results: []retrieval.EmbedResult,
    vec_storage: []f32,

    fn witness(
        n_inputs: usize,
        n_embd: u32,
    ) request_lease.ScratchError!request_lease.RequestScratchWitness {
        var scratch_witness: request_lease.RequestScratchWitness = .{};
        try scratch_witness.reserveSlice([]const u8, n_inputs);
        try scratch_witness.reserveSlice(retrieval.EmbedRequest, n_inputs);
        try scratch_witness.reserveSlice(retrieval.EmbedResult, n_inputs);
        const vec_count = std.math.mul(usize, n_inputs, @as(usize, @intCast(n_embd))) catch
            return error.ScratchSizeOverflow;
        try scratch_witness.reserveSlice(f32, vec_count);
        return scratch_witness;
    }

    fn claim(
        lease: *request_lease.RequestScratchLease,
        n_inputs: usize,
        n_embd: u32,
    ) request_lease.ScratchError!EmbeddingsStage {
        const vec_count = std.math.mul(usize, n_inputs, @as(usize, @intCast(n_embd))) catch
            return error.ScratchSizeOverflow;
        return .{
            .inputs = try lease.claimSlice([]const u8, n_inputs),
            .requests = try lease.claimSlice(retrieval.EmbedRequest, n_inputs),
            .results = try lease.claimSlice(retrieval.EmbedResult, n_inputs),
            .vec_storage = try lease.claimSlice(f32, vec_count),
        };
    }

    fn vec(self: *const EmbeddingsStage, index: usize, n_embd: u32) []f32 {
        const width: usize = @intCast(n_embd);
        const start = index * width;
        return self.vec_storage[start .. start + width];
    }
};

pub fn run(alloc: std.mem.Allocator, config: ServeEmbedConfig) !void {
    c.llama_log_set(silentLog, null);
    c.ggml_backend_load_all();

    // Match rag.zig's ingest batch so a single process can ingest via HTTP.
    // Keep in sync with INGEST_BATCH there (16 on M1 Max is the sweet spot
    // per Phase B benchmarks; tunable later without API churn).
    const INGEST_BATCH: u32 = 16;
    const needed_ctx: u32 = @max(config.n_ctx, INGEST_BATCH * 768);

    const gpu_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.model_path,
        needed_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("serve-embed", config.flash_attn.label(), gpu_layers);
    const ingress_capacity = request_ingress_budget.EmbedIngressCapacity.resolve(
        config.max_http_body_bytes,
    ) catch |err| {
        switch (err) {
            error.EmbedHttpBodyLimitMustBePositive => {
                std.debug.print("[serve-embed] invalid ingress contract: max_http_body_bytes must be > 0\n", .{});
            },
            error.EmbedHttpBodyLimitExceedsHardCap => {
                std.debug.print(
                    "[serve-embed] invalid ingress contract: max_http_body_bytes ({?d}) must be <= embed_http_body_hard_cap_bytes ({d})\n",
                    .{ config.max_http_body_bytes, request_ingress_budget.embed_http_body_hard_cap_bytes },
                );
            },
        }
        return err;
    };

    const embed_engine_cfg: engine_mod.EngineConfig = .{
        .model_path = config.model_path,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = INGEST_BATCH,
        .flash_attn = config.flash_attn,
        .embeddings = true,
        .pooling_type = c.LLAMA_POOLING_TYPE_MEAN,
        // REQUIRED for multi-seq batched pooled-embedding correctness.
        .attention_type = c.LLAMA_ATTENTION_TYPE_NON_CAUSAL,
    };
    var maybe_eng: ?Engine = null;
    defer if (maybe_eng) |*eng| eng.deinit();

    const model_id = std.fs.path.basename(std.mem.sliceTo(config.model_path, 0));

    // Build the retrieval provider through the composition-layer factory so
    // the live shell can truthfully inherit algebra-owned provider/runtime
    // wiring when that backend is active.
    var provider_impl = if (build_config.backend == .algebra)
        try embed_provider_factory.initFromConfig(alloc, model_id, embed_engine_cfg, INGEST_BATCH)
    else blk: {
        maybe_eng = try Engine.init(alloc, embed_engine_cfg);
        break :blk try embed_provider_factory.init(alloc, model_id, &maybe_eng.?, INGEST_BATCH);
    };
    defer provider_impl.deinit();
    const provider = provider_impl.provider();
    const n_embd = provider.n_dim;
    const provider_execution_truth: retrieval.embed_scheduler.ProviderExecutionTruth = if (build_config.backend == .algebra)
        switch (provider_impl.executionTruth()) {
            .borrowed_engine => .borrowed_engine,
            .native_dense_fp => .native_dense_fp,
            .native_quantized => .native_quantized,
            .dequant_then_dense => .dequant_then_dense,
        }
    else
        .borrowed_engine;

    // Persistent content-hash embedding cache shared across all requests.
    const cache_filename = try std.fmt.allocPrint(alloc, "embed_{s}.bin", .{model_id});
    defer alloc.free(cache_filename);
    const cache_path = try std.fs.path.join(alloc, &.{ config.rag_root, "cache", cache_filename });
    defer alloc.free(cache_path);
    const cache_opt: ?*retrieval.embed_cache.EmbedCache = retrieval.embed_cache.EmbedCache.open(
        alloc,
        cache_path,
        n_embd,
        model_id,
    ) catch |e| switch (e) {
        error.ModelMismatch, error.NDimMismatch, error.WrongMagic, error.WrongVersion => blk: {
            std.fs.cwd().deleteFile(cache_path) catch {};
            break :blk try retrieval.embed_cache.EmbedCache.open(alloc, cache_path, n_embd, model_id);
        },
        else => null,
    };
    defer if (cache_opt) |cc| cc.close();

    var scheduler = retrieval.Scheduler.init(.{
        .provider = provider,
        .cache = cache_opt,
        .provider_execution_truth = provider_execution_truth,
        .token_budget_witness = provider_impl.tokenBudgetWitness(),
    });
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(alloc);
    defer scheduler_scratch.deinit();

    listener_bootstrap.prepareForServe();
    const bind = listener_bootstrap.defaultBindHost(config.bind_host, config.bind_all);
    var listener = try listener_bootstrap.bootstrap(.{
        .label = "serve-embed",
        .bind_host = bind,
        .port = config.port,
        .kernel_backlog = config.listen_backlog,
        .listen_fd = config.listen_fd,
        .reuse_address = config.reuse_address,
        .reuse_port = config.reuse_port,
    });
    defer listener.deinit();

    std.debug.print(
        "\n=== zigllm serve-embed on http://{s} ===\n",
        .{listener.displayAddress()},
    );
    std.debug.print("Model: {s} (n_embd={d})\n", .{ config.model_path, n_embd });
    std.debug.print("Ingress contract: max_http_body_bytes={d}\n", .{ingress_capacity.max_http_body_bytes});
    std.debug.print("RAG root: {s}\n", .{config.rag_root});
    printDispatchTruth(scheduler.dispatchTruth());
    printListenerBanner(&listener);
    std.debug.print("Endpoints: POST /v1/embeddings, /v1/rag/ingest, /v1/rag/search, /v1/rag/delete; GET /v1/rag/stats\n\n", .{});

    // One request at a time, so the HTTP body buffer and scheduler scratch
    // can be retained across calls without cross-request aliasing.
    const request_buf = try alloc.alloc(u8, ingress_capacity.max_http_body_bytes);
    defer alloc.free(request_buf);
    const emb_scratch = try alloc.alloc(f32, n_embd);
    defer alloc.free(emb_scratch);
    var request_alloc_guard = AllocGuard.init(alloc);
    var request_arena = RetainedRequestArena.init(request_alloc_guard.allocator());
    defer request_arena.deinit();
    var request_scratch = RetainedRequestScratch.init(alloc);
    defer request_scratch.deinit();
    var response_scratch = RetainedResponseBuffer.init(alloc);
    defer response_scratch.deinit();
    var collections = ResidentCollectionRegistry.init(alloc, config.rag_root, n_embd, model_id);
    defer collections.deinit();

    const ctx: RequestContext = .{
        .alloc = alloc,
        .request_alloc = alloc,
        .request_alloc_guard = &request_alloc_guard,
        .request_arena = &request_arena,
        .request_token_budget_witness = provider_impl.tokenBudgetWitness(),
        .scheduler = &scheduler,
        .scheduler_scratch = &scheduler_scratch,
        .request_scratch = &request_scratch,
        .response_scratch = &response_scratch,
        .collections = &collections,
        .request_buf = request_buf,
        .n_embd = n_embd,
        .model_id = model_id,
        .rag_root = config.rag_root,
        .emb_scratch = emb_scratch,
        .ingest_batch = INGEST_BATCH,
        .ingress_capacity = ingress_capacity,
    };

    // One request at a time — embedding work is serial on a single context
    // anyway. The listener is non-blocking, so shutdown stops admission
    // immediately; the current request remains non-preemptive.
    var drain = listener_bootstrap.DrainController{ .timeout_ms = config.graceful_shutdown_timeout_ms };
    var shutdown_announced = false;
    var request_inflight = false;
    server_loop: while (true) {
        if (drain.observe() and !shutdown_announced) {
            shutdown_announced = true;
            listener.close();
            std.debug.print(
                "[serve-embed] shutdown requested; listener closed. The current request, if any, will finish before exit.\n",
                .{},
            );
        }

        if (drain.active() and !request_inflight) break;

        const conn = listener_bootstrap.acceptConnection(&listener.server) catch |e| switch (e) {
            error.WouldBlock => {
                std.Thread.sleep(1_000_000);
                continue :server_loop;
            },
            else => {
                std.debug.print("[serve-embed] accept failed: {s}\n", .{@errorName(e)});
                std.Thread.sleep(1_000_000);
                continue :server_loop;
            },
        };
        request_inflight = true;
        defer request_inflight = false;
        defer conn.stream.close();
        handleConn(ctx, conn.stream) catch |e| switch (e) {
            error.ShutdownRequested => break :server_loop,
            else => {
                std.debug.print("[serve-embed] handler error: {s}\n", .{@errorName(e)});
            },
        };

        if (drain.active() and drain.expired()) {
            std.debug.print(
                "[serve-embed] graceful timeout elapsed; the worker will exit at the next request boundary.\n",
                .{},
            );
        }
    }

    std.debug.print("[serve-embed] shutdown requested; exiting listener loop\n", .{});
}

const RequestContext = struct {
    alloc: std.mem.Allocator,
    request_alloc: std.mem.Allocator,
    request_alloc_guard: *AllocGuard,
    request_arena: *RetainedRequestArena,
    request_token_budget_witness: retrieval.embed_provider.TokenBudgetWitness,
    scheduler: *retrieval.Scheduler,
    scheduler_scratch: *retrieval.embed_scheduler.Scratch,
    request_scratch: *RetainedRequestScratch,
    response_scratch: *RetainedResponseBuffer,
    collections: *ResidentCollectionRegistry,
    request_buf: []u8,
    n_embd: u32,
    model_id: []const u8,
    rag_root: []const u8,
    emb_scratch: []f32,
    ingest_batch: u32,
    ingress_capacity: request_ingress_budget.EmbedIngressCapacity,
};

fn llamaEmbedTokenUpperBound(text: []const u8) u32 {
    const extra: usize = if (text.len > 0) 1 else 0;
    const total = text.len + extra;
    return @intCast(@min(total, std.math.maxInt(u32)));
}

fn makeEmbedRequest(ctx: RequestContext, text: []const u8) !retrieval.EmbedRequest {
    const prepared = try retrieval.dense_text.prepare(ctx.request_alloc, text);
    return switch (ctx.request_token_budget_witness) {
        .none => retrieval.EmbedRequest.of(prepared.text),
        .upper_bound, .exact => retrieval.EmbedRequest.ofBudgeted(
            prepared.text,
            llamaEmbedTokenUpperBound(prepared.text),
        ),
    };
}

fn handleConn(ctx: RequestContext, stream: std.net.Stream) !void {
    ctx.request_alloc_guard.reset();
    ctx.request_arena.reset();
    var request_ctx = ctx;
    request_ctx.request_alloc = ctx.request_arena.allocator();

    const request = http_request_reader.readRequestWithAbort(
        stream,
        request_ctx.request_buf,
        {},
        struct {
            fn check(_: void) bool {
                return listener_bootstrap.shutdownRequested();
            }
        }.check,
    ) catch |err| switch (err) {
        error.Aborted => return error.ShutdownRequested,
        error.MalformedRequest => return writeBadRequest(request_ctx, stream, "malformed http request"),
        error.RequestTooLarge => return writeRequestTooLarge(request_ctx, stream),
    };

    if (std.mem.eql(u8, request.method, "POST") and std.mem.eql(u8, request.path, "/v1/embeddings")) {
        return handleEmbeddings(request_ctx, stream, request.body);
    }
    if (std.mem.eql(u8, request.method, "POST") and std.mem.eql(u8, request.path, "/v1/rag/ingest")) {
        return handleRagIngest(request_ctx, stream, request.body);
    }
    if (std.mem.eql(u8, request.method, "POST") and std.mem.eql(u8, request.path, "/v1/rag/search")) {
        return handleRagSearch(request_ctx, stream, request.body);
    }
    if (std.mem.eql(u8, request.method, "POST") and std.mem.eql(u8, request.path, "/v1/rag/explain")) {
        return handleRagExplain(request_ctx, stream, request.body);
    }
    if (std.mem.eql(u8, request.method, "POST") and std.mem.eql(u8, request.path, "/v1/rag/delete")) {
        return handleRagDelete(request_ctx, stream, request.body);
    }
    if (std.mem.eql(u8, request.method, "GET") and std.mem.startsWith(u8, request.path, "/v1/rag/stats")) {
        return handleRagStats(request_ctx, stream, request.path);
    }
    try writeNotFound(request_ctx, stream);
}

fn embedQueryWithScheduler(
    ctx: RequestContext,
    query: []const u8,
    report_opt: ?*retrieval.embed_scheduler.DispatchReport,
) !void {
    const texts = [_][]const u8{query};
    const out_vecs = [_][]f32{ctx.emb_scratch};
    try embedBatchWithScheduler(ctx, texts[0..], out_vecs[0..], null, report_opt);
}

fn embedBatchWithScheduler(
    ctx: RequestContext,
    texts: []const []const u8,
    out_vecs: []const []f32,
    token_counts_opt: ?[]u32,
    report_opt: ?*retrieval.embed_scheduler.DispatchReport,
) !void {
    if (texts.len != out_vecs.len) return error.LengthMismatch;
    if (token_counts_opt) |token_counts| {
        if (token_counts.len != texts.len) return error.LengthMismatch;
    }
    if (texts.len == 0) {
        if (report_opt) |report| {
            report.* = .{
                .truth = ctx.scheduler.dispatchTruth(),
                .total_requests = 0,
            };
        }
        return;
    }

    var stack_requests: [64]retrieval.EmbedRequest = undefined;
    var stack_results: [64]retrieval.EmbedResult = undefined;
    const use_stack = texts.len <= stack_requests.len;

    var requests: []retrieval.EmbedRequest = undefined;
    var results: []retrieval.EmbedResult = undefined;
    if (use_stack) {
        requests = stack_requests[0..texts.len];
        results = stack_results[0..texts.len];
    } else {
        requests = try ctx.request_alloc.alloc(retrieval.EmbedRequest, texts.len);
        defer ctx.request_alloc.free(requests);
        results = try ctx.request_alloc.alloc(retrieval.EmbedResult, texts.len);
        defer ctx.request_alloc.free(results);
    }

    for (texts, out_vecs, 0..) |text, out_vec, i| {
        requests[i] = try makeEmbedRequest(ctx, text);
        results[i] = .{ .vec = out_vec };
    }

    try ctx.scheduler.embedWithScratchAndReport(ctx.scheduler_scratch, requests, results, report_opt);

    if (token_counts_opt) |token_counts| {
        for (results, 0..) |result, i| token_counts[i] = result.tokens;
    }
}

// ============================================================================
// Handlers
// ============================================================================

/// OpenAI-compatible embeddings. Body:
///   { "model": "...", "input": "..." | ["...", ...] }
/// Response:
///   { "object": "list", "data":[{"object":"embedding","index":i,"embedding":[...]}],
///     "model":"...", "usage":{"prompt_tokens":N,"total_tokens":N} }
fn handleEmbeddings(ctx: RequestContext, stream: std.net.Stream, body: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, ctx.request_alloc, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) {
        return writeBadRequest(ctx, stream, "empty 'input' field");
    }

    const obj = parsed.value.object;
    const input_v = obj.get("input") orelse return writeBadRequest(ctx, stream, "empty 'input' field");
    const n_inputs = countInputStrings(input_v);
    if (n_inputs == 0) {
        return writeBadRequest(ctx, stream, "empty 'input' field");
    }

    const use_base64 = if (obj.get("encoding_format")) |fmt|
        fmt == .string and std.mem.eql(u8, fmt.string, "base64")
    else
        false;

    const resp = ctx.response_scratch.reset();
    var w = resp.writer(ctx.alloc);

    try w.writeAll("{\"object\":\"list\",\"data\":[");

    // All embeddings flow through the Scheduler: cache → dedup → chunk
    // → provider.embed. Handlers never touch the engine directly. This
    // is the architectural contract — cross-request batching, routing
    // policies, and ANE/MFA fallbacks can be added to Scheduler without
    // touching HTTP handlers.
    var stage_lease = try ctx.request_scratch.acquire(try EmbeddingsStage.witness(n_inputs, ctx.n_embd));
    var stage = try EmbeddingsStage.claim(&stage_lease, n_inputs, ctx.n_embd);
    fillInputSlices(input_v, stage.inputs);
    var dispatch_report: retrieval.embed_scheduler.DispatchReport = undefined;
    for (stage.inputs, 0..) |text, i_req| {
        stage.requests[i_req] = try makeEmbedRequest(ctx, text);
        stage.results[i_req] = .{ .vec = stage.vec(i_req, ctx.n_embd) };
    }

    ctx.scheduler.embedWithScratchAndReport(ctx.scheduler_scratch, stage.requests, stage.results, &dispatch_report) catch |e| switch (e) {
        error.EmptyInput => {
            try writeBadRequest(ctx, stream, "empty input element");
            return;
        },
        else => return e,
    };
    std.debug.assert(dispatch_report.total_requests == n_inputs);

    var total_tokens: usize = 0;
    for (stage.results, 0..) |r, idx| {
        total_tokens += r.tokens;
        if (idx > 0) try w.writeByte(',');
        if (use_base64) {
            // fp32 little-endian bytes, base64-encoded (standard alphabet
            // with padding). This path is ~10× faster than "{d:.6}" for
            // n_embd=1024 vectors and is OpenAI-compatible.
            try w.print("{{\"object\":\"embedding\",\"index\":{d},\"embedding\":\"", .{idx});
            try writeVecAsBase64(w, r.vec);
            try w.writeAll("\"}");
        } else {
            try w.print("{{\"object\":\"embedding\",\"index\":{d},\"embedding\":[", .{idx});
            for (r.vec, 0..) |v, k| {
                if (k > 0) try w.writeByte(',');
                try w.print("{d:.6}", .{v});
            }
            try w.writeAll("]}");
        }
    }

    try w.print("],\"model\":\"", .{});
    try writeJsonEscaped(w, ctx.model_id);
    try w.print("\",\"usage\":{{\"prompt_tokens\":{d},\"total_tokens\":{d}}}}}", .{ total_tokens, total_tokens });

    try writeOk(ctx, stream, "application/json", resp.items);
}

/// Ingest body:
///   { "collection":"X", "docs":[{"id?":..., "text":"...", "metadata?":{}}],
///     "chunk": { "bytes": 2048, "overlap": 256 } }
fn handleRagIngest(ctx: RequestContext, stream: std.net.Stream, body: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, ctx.request_alloc, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    const collection = (obj.get("collection") orelse return writeBadRequest(ctx, stream, "missing collection")).string;
    const docs_v = obj.get("docs") orelse return writeBadRequest(ctx, stream, "missing docs");
    if (docs_v != .array) return writeBadRequest(ctx, stream, "docs not array");

    var chunk_bytes: u32 = 2048;
    var overlap_bytes: u32 = 256;
    if (obj.get("chunk")) |ch| if (ch == .object) {
        if (ch.object.get("bytes")) |v| if (v == .integer) {
            chunk_bytes = @intCast(v.integer);
        };
        if (ch.object.get("overlap")) |v| if (v == .integer) {
            overlap_bytes = @intCast(v.integer);
        };
    };

    const store = try ctx.collections.getOrOpen(collection, true);

    var total_added: u32 = 0;
    var total_skipped: u32 = 0;
    var total_chunks: u32 = 0;

    // Scratch: chunks + embeddings for one doc at a time.
    var vec_arena = std.heap.ArenaAllocator.init(ctx.request_alloc);
    defer vec_arena.deinit();

    for (docs_v.array.items) |doc_v| {
        if (doc_v != .object) continue;
        const d = doc_v.object;
        const text_v = d.get("text") orelse continue;
        if (text_v != .string) continue;
        const text = text_v.string;

        const doc_id: []const u8 = if (d.get("id")) |idv| switch (idv) {
            .string => |s| s,
            else => "",
        } else "";

        const metadata_json: []const u8 = if (d.get("metadata")) |mv| switch (mv) {
            .string => |s| s,
            else => "{}",
        } else "{}";

        const chunks = try retrieval.chunker.chunk(ctx.request_alloc, text, .{
            .target_bytes = chunk_bytes,
            .overlap_bytes = overlap_bytes,
        });
        defer ctx.request_alloc.free(chunks);
        total_chunks += @intCast(chunks.len);

        _ = vec_arena.reset(.retain_capacity);
        const va = vec_arena.allocator();

        const inputs_buf = try va.alloc(retrieval.AddInput, chunks.len);
        const vecs_buf = try va.alloc([]const f32, chunks.len);
        const batch_texts = try va.alloc([]const u8, ctx.ingest_batch);
        const batch_vecs = try va.alloc([]f32, ctx.ingest_batch);
        const vec_width: usize = @intCast(ctx.n_embd);
        const vec_scalar_count = try std.math.mul(usize, chunks.len, vec_width);
        const doc_vec_storage = try va.alloc(f32, vec_scalar_count);

        // Batched embedding over INGEST_BATCH chunks at a time, but the
        // actual model dispatch still flows through the scheduler so cache,
        // dedup, and future routing truth remain centralised.
        var chunk_i: usize = 0;
        while (chunk_i < chunks.len) {
            const take = @min(chunks.len - chunk_i, ctx.ingest_batch);
            for (0..take) |j| {
                const vec_index = chunk_i + j;
                const vec_start = vec_index * vec_width;
                batch_texts[j] = chunks[vec_index].slice(text);
                batch_vecs[j] = doc_vec_storage[vec_start .. vec_start + vec_width];
            }

            try embedBatchWithScheduler(ctx, batch_texts[0..take], batch_vecs[0..take], null, null);

            for (0..take) |j| {
                vecs_buf[chunk_i + j] = batch_vecs[j];
                inputs_buf[chunk_i + j] = .{
                    .text = batch_texts[j],
                    .doc_id = doc_id,
                    .chunk_idx = @intCast(chunk_i + j),
                    .metadata_json = metadata_json,
                };
            }
            chunk_i += take;
        }

        const res = try store.add(inputs_buf, vecs_buf, va);
        total_added += res.added;
        total_skipped += res.skipped_existing;
    }

    const out = ctx.response_scratch.reset();
    var w = out.writer(ctx.alloc);
    try w.print(
        "{{\"collection\":\"{s}\",\"added\":{d},\"skipped_existing\":{d},\"total_chunks\":{d},\"n_active\":{d}}}",
        .{ collection, total_added, total_skipped, total_chunks, store.countActive() },
    );
    try writeOk(ctx, stream, "application/json", out.items);
}

/// Search body:
///   { "collection":"X", "query":"...", "k": 5, "mode": "dense"|"hybrid" }
/// `mode` defaults to "hybrid" (dense + bm25, fused by RRF k=60).
fn handleRagSearch(ctx: RequestContext, stream: std.net.Stream, body: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, ctx.request_alloc, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    const collection = (obj.get("collection") orelse return writeBadRequest(ctx, stream, "missing collection")).string;
    const query = (obj.get("query") orelse return writeBadRequest(ctx, stream, "missing query")).string;
    const k: u32 = if (obj.get("k")) |v| switch (v) {
        .integer => @intCast(v.integer),
        else => 5,
    } else 5;
    const want_hybrid = blk: {
        if (obj.get("mode")) |m| if (m == .string) {
            if (std.mem.eql(u8, m.string, "dense")) break :blk false;
        };
        break :blk true;
    };

    const store = ctx.collections.getOrOpen(collection, false) catch |e| switch (e) {
        error.FileNotFound => return writeNotFound(ctx, stream),
        else => return e,
    };

    try embedQueryWithScheduler(ctx, query, null);
    const hits = if (want_hybrid)
        try store.queryHybrid(ctx.emb_scratch, query, k, ctx.request_alloc)
    else
        try store.query(ctx.emb_scratch, k, null, ctx.request_alloc);
    defer ctx.request_alloc.free(hits);

    const out = ctx.response_scratch.reset();
    var w = out.writer(ctx.alloc);
    try w.print("{{\"mode\":\"{s}\",\"hits\":[", .{if (want_hybrid) "hybrid" else "dense"});
    for (hits, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"id\":\"");
        try writeJsonEscaped(w, h.id);
        try w.writeAll("\",\"doc_id\":\"");
        try writeJsonEscaped(w, h.doc_id);
        try w.print("\",\"chunk_idx\":{d},\"score\":{d:.6},\"text\":\"", .{ h.chunk_idx, h.score });
        try writeJsonEscaped(w, h.text);
        try w.writeAll("\"}");
    }
    try w.writeAll("]}");
    try writeOk(ctx, stream, "application/json", out.items);
}

/// Explain body:
///   { "collection":"X", "query":"...", "k": 5 }
/// Returns per-ranker breakdown (dense rank/score + bm25 rank/score + fused).
fn handleRagExplain(ctx: RequestContext, stream: std.net.Stream, body: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, ctx.request_alloc, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    const collection = (obj.get("collection") orelse return writeBadRequest(ctx, stream, "missing collection")).string;
    const query = (obj.get("query") orelse return writeBadRequest(ctx, stream, "missing query")).string;
    const k: u32 = if (obj.get("k")) |v| switch (v) {
        .integer => @intCast(v.integer),
        else => 5,
    } else 5;

    const store = ctx.collections.getOrOpen(collection, false) catch |e| switch (e) {
        error.FileNotFound => return writeNotFound(ctx, stream),
        else => return e,
    };

    try embedQueryWithScheduler(ctx, query, null);
    const hits = try store.queryExplain(ctx.emb_scratch, query, k, ctx.request_alloc);
    defer ctx.request_alloc.free(hits);

    const out = ctx.response_scratch.reset();
    var w = out.writer(ctx.alloc);
    try w.writeAll("{\"hits\":[");
    for (hits, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"id\":\"");
        try writeJsonEscaped(w, h.id);
        try w.writeAll("\",\"doc_id\":\"");
        try writeJsonEscaped(w, h.doc_id);
        try w.print("\",\"chunk_idx\":{d},\"fused_score\":{d:.6}", .{ h.chunk_idx, h.fused_score });
        if (h.dense_rank) |r| try w.print(",\"dense_rank\":{d},\"dense_score\":{d:.6}", .{ r, h.dense_score.? }) else try w.writeAll(",\"dense_rank\":null,\"dense_score\":null");
        if (h.sparse_rank) |r| try w.print(",\"sparse_rank\":{d},\"sparse_score\":{d:.6}", .{ r, h.sparse_score.? }) else try w.writeAll(",\"sparse_rank\":null,\"sparse_score\":null");
        try w.writeAll(",\"text\":\"");
        try writeJsonEscaped(w, h.text);
        try w.writeAll("\"}");
    }
    try w.writeAll("]}");
    try writeOk(ctx, stream, "application/json", out.items);
}

/// Delete body (either shape accepted):
///   { "collection":"X", "ids":["id1","id2"] }
///   { "collection":"X", "doc_id":"d1" }
fn handleRagDelete(ctx: RequestContext, stream: std.net.Stream, body: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, ctx.request_alloc, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    const collection = (obj.get("collection") orelse return writeBadRequest(ctx, stream, "missing collection")).string;

    const store = ctx.collections.getOrOpen(collection, false) catch |e| switch (e) {
        error.FileNotFound => return writeNotFound(ctx, stream),
        else => return e,
    };

    var del_ids = std.ArrayList([]const u8){};
    defer del_ids.deinit(ctx.request_alloc);

    if (obj.get("ids")) |ids_v| if (ids_v == .array) {
        for (ids_v.array.items) |v| {
            if (v == .string) try del_ids.append(ctx.request_alloc, v.string);
        }
    };

    if (obj.get("doc_id")) |did_v| if (did_v == .string) {
        for (store.records.items) |*r| {
            if (r.deleted) continue;
            if (std.mem.eql(u8, r.doc_id, did_v.string)) {
                try del_ids.append(ctx.request_alloc, r.id);
            }
        }
    };

    const n = try store.deleteIds(del_ids.items);
    var out_buf: [128]u8 = undefined;
    const s = try std.fmt.bufPrint(&out_buf, "{{\"deleted\":{d}}}", .{n});
    try writeOk(ctx, stream, "application/json", s);
}

fn handleRagStats(ctx: RequestContext, stream: std.net.Stream, path: []const u8) !void {
    // Path format: /v1/rag/stats?collection=NAME
    const q_start = std.mem.indexOfScalar(u8, path, '?') orelse return writeBadRequest(ctx, stream, "missing ?collection=");
    const qs = path[q_start + 1 ..];
    const collection = findParam(qs, "collection") orelse return writeBadRequest(ctx, stream, "missing collection param");

    const store = ctx.collections.getOrOpen(collection, false) catch |e| switch (e) {
        error.FileNotFound => return writeNotFound(ctx, stream),
        else => return e,
    };

    const out = ctx.response_scratch.reset();
    var w = out.writer(ctx.alloc);
    try w.print(
        "{{\"n_dim\":{d},\"model_id\":\"",
        .{store.cfg.n_dim},
    );
    try writeJsonEscaped(w, store.cfg.model_id);
    try w.print("\",\"n_total\":{d},\"n_active\":{d}}}", .{ store.countTotal(), store.countActive() });
    try writeOk(ctx, stream, "application/json", out.items);
}

// ============================================================================
// Helpers: minimal HTTP writes, JSON escape, body parse
// ============================================================================

fn writeResponse(
    ctx: RequestContext,
    stream: std.net.Stream,
    status_line: []const u8,
    content_type: []const u8,
    body: []const u8,
) !void {
    const stats = ctx.request_alloc_guard.stats();
    var head_buf: [512]u8 = undefined;
    const head = try std.fmt.bufPrint(
        &head_buf,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nX-ZigLLM-Alloc-Bytes: {d}\r\nX-ZigLLM-Alloc-Count: {d}\r\nX-ZigLLM-Resize-Count: {d}\r\nX-ZigLLM-Free-Count: {d}\r\nConnection: close\r\n\r\n",
        .{
            status_line,
            content_type,
            body.len,
            stats.total_bytes_alloc,
            stats.alloc_count,
            stats.resize_count,
            stats.free_count,
        },
    );
    _ = try stream.write(head);
    _ = try stream.write(body);
}

fn writeOk(ctx: RequestContext, stream: std.net.Stream, content_type: []const u8, body: []const u8) !void {
    try writeResponse(ctx, stream, "200 OK", content_type, body);
}

fn writeBadRequest(ctx: RequestContext, stream: std.net.Stream, reason: []const u8) !void {
    var body_buf: [512]u8 = undefined;
    const body = try std.fmt.bufPrint(&body_buf, "{{\"error\":\"{s}\"}}", .{reason});
    try writeResponse(ctx, stream, "400 Bad Request", "application/json", body);
}

fn writeRequestTooLarge(ctx: RequestContext, stream: std.net.Stream) !void {
    const body = "{\"error\":\"request too large\"}";
    try writeResponse(ctx, stream, "413 Payload Too Large", "application/json", body);
}

fn writeNotFound(ctx: RequestContext, stream: std.net.Stream) !void {
    const body = "{\"error\":\"not found\"}";
    try writeResponse(ctx, stream, "404 Not Found", "application/json", body);
}

fn writeJsonEscaped(w: anytype, s: []const u8) !void {
    for (s) |c_byte| {
        switch (c_byte) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var tmp: [8]u8 = undefined;
                const ed = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c_byte}) catch unreachable;
                try w.writeAll(ed);
            },
            else => try w.writeByte(c_byte),
        }
    }
}

fn countInputStrings(input_v: std.json.Value) usize {
    return switch (input_v) {
        .string => 1,
        .array => |arr| blk: {
            var count: usize = 0;
            for (arr.items) |el| {
                if (el == .string) count += 1;
            }
            break :blk count;
        },
        else => 0,
    };
}

fn fillInputSlices(input_v: std.json.Value, out: [][]const u8) void {
    switch (input_v) {
        .string => |s| {
            std.debug.assert(out.len == 1);
            out[0] = s;
        },
        .array => |arr| {
            var out_i: usize = 0;
            for (arr.items) |el| {
                if (el != .string) continue;
                out[out_i] = el.string;
                out_i += 1;
            }
            std.debug.assert(out_i == out.len);
        },
        else => unreachable,
    }
}

/// Write an fp32 vector as base64(little-endian fp32 bytes). Emits
/// directly into the response writer — no intermediate heap buffer.
fn writeVecAsBase64(w: anytype, vec: []const f32) !void {
    // fp32 as raw bytes; little-endian matches host on Apple Silicon.
    const bytes_ptr: [*]const u8 = @ptrCast(vec.ptr);
    const bytes = bytes_ptr[0 .. vec.len * 4];
    const Base64 = std.base64.standard.Encoder;
    var tmp_buf: [12 * 1024]u8 = undefined; // up to 9 KB bytes → ~12 KB base64
    if (Base64.calcSize(bytes.len) > tmp_buf.len) {
        // Chunk: encode 6 KB at a time.
        var off: usize = 0;
        while (off < bytes.len) {
            const take = @min(bytes.len - off, 6 * 1024);
            const encoded = Base64.encode(tmp_buf[0..Base64.calcSize(take)], bytes[off .. off + take]);
            try w.writeAll(encoded);
            off += take;
        }
    } else {
        const encoded = Base64.encode(tmp_buf[0..Base64.calcSize(bytes.len)], bytes);
        try w.writeAll(encoded);
    }
}

fn findParam(query: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (std.mem.eql(u8, pair[0..eq], key)) return pair[eq + 1 ..];
    }
    return null;
}

const SmallCfg = struct { n_dim: u32, model_id: []const u8 };

fn readCfgNDim(alloc: std.mem.Allocator, dir_path: []const u8) !SmallCfg {
    var dir = try std.fs.cwd().openDir(dir_path, .{});
    defer dir.close();
    var f = try dir.openFile("config.json", .{});
    defer f.close();
    const data = try f.readToEndAlloc(alloc, 4096);
    defer alloc.free(data);

    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, data, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const n_dim_v = obj.get("n_dim") orelse return error.CorruptConfig;
    const model_id_v = obj.get("model_id") orelse return error.CorruptConfig;
    return .{
        .n_dim = @intCast(n_dim_v.integer),
        .model_id = try alloc.dupe(u8, model_id_v.string),
    };
}

fn silentLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}

// ============================================================================
// Pure tests (no network, no model)
// ============================================================================

const testing = std.testing;

test "embedQueryWithScheduler routes through scheduler and preserves dispatch truth" {
    const a = testing.allocator;
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = 8 };
    var scheduler = retrieval.Scheduler.init(.{
        .provider = fake.provider(),
        .provider_execution_truth = .borrowed_engine,
    });
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(a);
    defer scheduler_scratch.deinit();

    var request_buf: [512]u8 = undefined;
    var emb_scratch: [8]f32 = undefined;
    var request_scratch = RetainedRequestScratch.init(a);
    defer request_scratch.deinit();
    var response_scratch = RetainedResponseBuffer.init(a);
    defer response_scratch.deinit();
    var request_alloc_guard = AllocGuard.init(a);
    var request_arena = RetainedRequestArena.init(request_alloc_guard.allocator());
    defer request_arena.deinit();
    var collections = ResidentCollectionRegistry.init(a, ".", 8, "fake-model");
    defer collections.deinit();
    const ctx: RequestContext = .{
        .alloc = a,
        .request_alloc = a,
        .request_alloc_guard = &request_alloc_guard,
        .request_arena = &request_arena,
        .request_token_budget_witness = .none,
        .scheduler = &scheduler,
        .scheduler_scratch = &scheduler_scratch,
        .request_scratch = &request_scratch,
        .response_scratch = &response_scratch,
        .collections = &collections,
        .request_buf = &request_buf,
        .n_embd = 8,
        .model_id = "fake-model",
        .rag_root = ".",
        .emb_scratch = &emb_scratch,
        .ingest_batch = 16,
        .ingress_capacity = .{ .max_http_body_bytes = request_buf.len },
    };

    var report: retrieval.embed_scheduler.DispatchReport = undefined;
    try embedQueryWithScheduler(ctx, "hello", &report);

    try testing.expectEqual(@as(usize, 1), fake.call_count);
    try testing.expectEqualStrings("fake", report.truth.provider_name);
    try testing.expectEqual(retrieval.embed_scheduler.DispatchPath.sync_scheduler, report.truth.path);
    try testing.expectEqual(retrieval.embed_scheduler.ProviderExecutionTruth.borrowed_engine, report.truth.provider_execution);
    try testing.expectEqual(@as(usize, 1), report.total_requests);
    try testing.expectEqual(@as(usize, 1), report.cache_misses);
    try testing.expectEqual(@as(usize, 1), report.provider_calls);
}

test "embedBatchWithScheduler reports dedup without bypassing scheduler" {
    const a = testing.allocator;
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = 4 };
    var scheduler = retrieval.Scheduler.init(.{
        .provider = fake.provider(),
        .provider_execution_truth = .borrowed_engine,
    });
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(a);
    defer scheduler_scratch.deinit();

    var request_buf: [512]u8 = undefined;
    var emb_scratch: [4]f32 = undefined;
    var request_scratch = RetainedRequestScratch.init(a);
    defer request_scratch.deinit();
    var response_scratch = RetainedResponseBuffer.init(a);
    defer response_scratch.deinit();
    var request_alloc_guard = AllocGuard.init(a);
    var request_arena = RetainedRequestArena.init(request_alloc_guard.allocator());
    defer request_arena.deinit();
    var collections = ResidentCollectionRegistry.init(a, ".", 4, "fake-model");
    defer collections.deinit();
    const ctx: RequestContext = .{
        .alloc = a,
        .request_alloc = a,
        .request_alloc_guard = &request_alloc_guard,
        .request_arena = &request_arena,
        .request_token_budget_witness = .none,
        .scheduler = &scheduler,
        .scheduler_scratch = &scheduler_scratch,
        .request_scratch = &request_scratch,
        .response_scratch = &response_scratch,
        .collections = &collections,
        .request_buf = &request_buf,
        .n_embd = 4,
        .model_id = "fake-model",
        .rag_root = ".",
        .emb_scratch = &emb_scratch,
        .ingest_batch = 16,
        .ingress_capacity = .{ .max_http_body_bytes = request_buf.len },
    };

    const texts = [_][]const u8{ "same", "same", "other" };
    var vec_storage: [3][4]f32 = undefined;
    const out_vecs = [_][]f32{
        &vec_storage[0],
        &vec_storage[1],
        &vec_storage[2],
    };
    var tokens: [3]u32 = undefined;
    var report: retrieval.embed_scheduler.DispatchReport = undefined;
    try embedBatchWithScheduler(ctx, texts[0..], out_vecs[0..], &tokens, &report);

    try testing.expectEqual(@as(usize, 1), fake.call_count);
    try testing.expectEqual(@as(usize, 3), report.total_requests);
    try testing.expectEqual(@as(usize, 2), report.cache_misses);
    try testing.expectEqual(@as(usize, 1), report.dedup_collapses);
    try testing.expectEqual(@as(usize, 1), report.provider_calls);
    try testing.expectEqual(tokens[0], tokens[1]);
    for (out_vecs[0], out_vecs[1]) |x, y| try testing.expectEqual(x, y);
}

test "embedBatchWithScheduler dedups dense-hygiene-equivalent text surfaces" {
    const a = testing.allocator;
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = 4 };
    var scheduler = retrieval.Scheduler.init(.{
        .provider = fake.provider(),
        .token_budget_witness = .upper_bound,
    });
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(a);
    defer scheduler_scratch.deinit();

    var request_buf: [512]u8 = undefined;
    var emb_scratch: [4]f32 = undefined;
    var request_scratch = RetainedRequestScratch.init(a);
    defer request_scratch.deinit();
    var response_scratch = RetainedResponseBuffer.init(a);
    defer response_scratch.deinit();
    var request_alloc_guard = AllocGuard.init(a);
    var request_arena = RetainedRequestArena.init(request_alloc_guard.allocator());
    defer request_arena.deinit();
    var collections = ResidentCollectionRegistry.init(a, ".", 4, "fake-model");
    defer collections.deinit();
    const ctx: RequestContext = .{
        .alloc = a,
        .request_alloc = request_arena.allocator(),
        .request_alloc_guard = &request_alloc_guard,
        .request_arena = &request_arena,
        .request_token_budget_witness = .upper_bound,
        .scheduler = &scheduler,
        .scheduler_scratch = &scheduler_scratch,
        .request_scratch = &request_scratch,
        .response_scratch = &response_scratch,
        .collections = &collections,
        .request_buf = &request_buf,
        .n_embd = 4,
        .model_id = "fake-model",
        .rag_root = ".",
        .emb_scratch = &emb_scratch,
        .ingest_batch = 16,
        .ingress_capacity = .{ .max_http_body_bytes = request_buf.len },
    };

    const texts = [_][]const u8{ "Ｈｅｌｌｏ，\u{3000}世界！", "Hello, 世界!" };
    var vec_storage: [2][4]f32 = undefined;
    const out_vecs = [_][]f32{
        &vec_storage[0],
        &vec_storage[1],
    };
    var tokens: [2]u32 = undefined;
    var report: retrieval.embed_scheduler.DispatchReport = undefined;
    try embedBatchWithScheduler(ctx, texts[0..], out_vecs[0..], &tokens, &report);

    try testing.expectEqual(@as(usize, 1), fake.call_count);
    try testing.expectEqual(@as(usize, 2), report.total_requests);
    try testing.expectEqual(@as(usize, 1), report.cache_misses);
    try testing.expectEqual(@as(usize, 1), report.dedup_collapses);
    try testing.expectEqual(tokens[0], tokens[1]);
    for (out_vecs[0], out_vecs[1]) |x, y| try testing.expectEqual(x, y);
}

test "embeddings stage scratch reuses retained backing when later request fits" {
    const a = testing.allocator;
    var scratch = RetainedRequestScratch.init(a);
    defer scratch.deinit();

    var first_lease = try scratch.acquire(try EmbeddingsStage.witness(3, 8));
    const first_stage = try EmbeddingsStage.claim(&first_lease, 3, 8);
    try testing.expectEqual(@as(usize, 3), first_stage.inputs.len);
    try testing.expectEqual(@as(usize, 3), first_stage.requests.len);
    const first_ptr = scratch.backing.?.ptr;

    var second_lease = try scratch.acquire(try EmbeddingsStage.witness(2, 8));
    const second_stage = try EmbeddingsStage.claim(&second_lease, 2, 8);
    try testing.expectEqual(@as(usize, 2), second_stage.results.len);
    try testing.expectEqual(first_ptr, scratch.backing.?.ptr);
}

test "makeEmbedRequest stages one cheap token-budget hint for live upper-bound witnesses" {
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = 4 };
    var scheduler = retrieval.Scheduler.init(.{
        .provider = fake.provider(),
        .token_budget_witness = .upper_bound,
    });

    var request_buf: [128]u8 = undefined;
    var emb_scratch: [4]f32 = undefined;
    var request_scratch = RetainedRequestScratch.init(testing.allocator);
    defer request_scratch.deinit();
    var response_scratch = RetainedResponseBuffer.init(testing.allocator);
    defer response_scratch.deinit();
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(testing.allocator);
    defer scheduler_scratch.deinit();
    var request_alloc_guard = AllocGuard.init(testing.allocator);
    var request_arena = RetainedRequestArena.init(request_alloc_guard.allocator());
    defer request_arena.deinit();
    var collections = ResidentCollectionRegistry.init(testing.allocator, ".", 4, "fake-model");
    defer collections.deinit();

    const ctx: RequestContext = .{
        .alloc = testing.allocator,
        .request_alloc = testing.allocator,
        .request_alloc_guard = &request_alloc_guard,
        .request_arena = &request_arena,
        .request_token_budget_witness = .upper_bound,
        .scheduler = &scheduler,
        .scheduler_scratch = &scheduler_scratch,
        .request_scratch = &request_scratch,
        .response_scratch = &response_scratch,
        .collections = &collections,
        .request_buf = &request_buf,
        .n_embd = 4,
        .model_id = "fake-model",
        .rag_root = ".",
        .emb_scratch = &emb_scratch,
        .ingest_batch = 16,
        .ingress_capacity = .{ .max_http_body_bytes = request_buf.len },
    };

    const req = try makeEmbedRequest(ctx, "hello");
    try testing.expectEqual(retrieval.embed_provider.TokenBudgetWitness.upper_bound, ctx.request_token_budget_witness);
    try testing.expectEqual(@as(u32, 6), req.token_budget_tokens);
}

test "makeEmbedRequest routes dense hygiene into live embed surface" {
    const a = testing.allocator;
    var fake = retrieval.embed_provider.FakeProvider{ .n_dim = 8 };
    var scheduler = retrieval.Scheduler.init(.{
        .provider = fake.provider(),
        .token_budget_witness = .upper_bound,
    });
    var scheduler_scratch = retrieval.embed_scheduler.Scratch.init(a);
    defer scheduler_scratch.deinit();
    var request_scratch = RetainedRequestScratch.init(a);
    defer request_scratch.deinit();
    var response_scratch = RetainedResponseBuffer.init(a);
    defer response_scratch.deinit();
    var collections = ResidentCollectionRegistry.init(a, ".", 8, "fake-model");
    defer collections.deinit();
    var request_buf: [4096]u8 = undefined;
    var emb_scratch: [8]f32 = undefined;
    var request_alloc_guard = AllocGuard.init(a);
    var request_arena = RetainedRequestArena.init(request_alloc_guard.allocator());
    defer request_arena.deinit();

    const ctx = RequestContext{
        .alloc = a,
        .request_alloc = request_arena.allocator(),
        .request_alloc_guard = &request_alloc_guard,
        .request_arena = &request_arena,
        .request_token_budget_witness = .upper_bound,
        .scheduler = &scheduler,
        .scheduler_scratch = &scheduler_scratch,
        .request_scratch = &request_scratch,
        .response_scratch = &response_scratch,
        .collections = &collections,
        .request_buf = &request_buf,
        .n_embd = emb_scratch.len,
        .model_id = "fake-model",
        .rag_root = ".",
        .emb_scratch = &emb_scratch,
        .ingest_batch = 16,
        .ingress_capacity = .{ .max_http_body_bytes = request_buf.len },
    };

    const req = try makeEmbedRequest(ctx, "Ｈｅｌｌｏ，\u{3000}世界！");
    try testing.expectEqualStrings("Hello, 世界!", req.text);
    try testing.expectEqual(@as(u32, 15), req.token_budget_tokens);
}

test "findParam extracts query value" {
    try testing.expectEqualStrings("x", findParam("collection=x", "collection").?);
    try testing.expectEqualStrings("demo", findParam("k=5&collection=demo&x=1", "collection").?);
    try testing.expectEqual(@as(?[]const u8, null), findParam("k=5", "collection"));
}

test "fillInputSlices stages parsed inputs without per-string dupes" {
    const a = testing.allocator;
    const body = "{\"input\":[\"hello\",\"world\"]}";
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const input_v = parsed.value.object.get("input").?;
    const arr = input_v.array;

    var scratch = RetainedRequestScratch.init(a);
    defer scratch.deinit();
    var lease = try scratch.acquire(try EmbeddingsStage.witness(2, 8));
    const stage = try EmbeddingsStage.claim(&lease, 2, 8);
    fillInputSlices(input_v, stage.inputs);

    try testing.expectEqual(@as(usize, 2), countInputStrings(input_v));
    try testing.expectEqualStrings("hello", stage.inputs[0]);
    try testing.expectEqualStrings("world", stage.inputs[1]);
    try testing.expectEqual(arr.items[0].string.ptr, stage.inputs[0].ptr);
    try testing.expectEqual(arr.items[1].string.ptr, stage.inputs[1].ptr);
}

test "retained response buffer reuses capacity across requests" {
    const a = testing.allocator;
    var buffer = RetainedResponseBuffer.init(a);
    defer buffer.deinit();

    const first = buffer.reset();
    try first.appendSlice(a, "first payload");
    const first_ptr = first.items.ptr;

    const second = buffer.reset();
    try second.appendSlice(a, "tiny");
    try testing.expectEqual(first_ptr, second.items.ptr);
}
