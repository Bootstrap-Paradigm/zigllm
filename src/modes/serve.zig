// serve.zig — HTTP server mode implementing /v1/chat/completions + MCP + context caching.
//
// Architecture:
//   - Single-threaded event loop with non-blocking accept
//   - Supports up to MAX_CONCURRENT simultaneous SSE streams
//   - Per-request grammar + sampling params + max_tokens via JSON body
//   - Batched decode: all active sessions decoded in one llama_decode call
//   - Uses engine.decodeBatchStep() for concurrent token generation
//
// Endpoints:
//   POST /v1/chat/completions — OpenAI-compatible streaming chat (SSE)
//   POST /mcp                 — MCP (Model Context Protocol) JSON-RPC
//   GET  /v1/models           — Model list
//
// MCP methods: initialize, tools/list, tools/call
// Context caching: cache_control in chat/completions body, reports cached_tokens in usage
//
// Based on exp 31's main_serve.zig, adapted for zigllm CLI dispatch.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const scheduler_mod = @import("scheduler");
const http_request_reader = @import("../http_request_reader.zig");
const tool_detect = scheduler_mod.tool_detect;
const template_cache_mod = scheduler_mod.template_cache;
const listener_bootstrap = @import("../runtime/http_listener_bootstrap.zig");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const request_ingress_budget = @import("../runtime/request_ingress_budget.zig");
const request_lifecycle = @import("../runtime/request_lifecycle.zig");
const page_budget_contract = @import("../runtime/page_budget_contract.zig");
const request_token_budget = @import("../runtime/request_token_budget.zig");
const template_budget = @import("../runtime/template_budget.zig");
// Shared wire schema for the /metrics/paged_kv_state endpoint. This is the
// same encoder the standalone `paged-kv-invariant-diagnostic` binary consumes,
// so dumping from live serve and re-checking via the diagnostic uses one
// source of truth.
const paged_kv_snapshot = @import("../tools/paged_kv_snapshot.zig");
const decision_mod = @import("../kernel_decision_plan.zig");
const dispatch_consumer = @import("../runtime/dispatch_consumer.zig");
// Wave mfa-rmsnorm-wiring — envelope-gated MFA RMSNorm substitute wrapper.
// When `ServeConfig.use_mfa_rmsnorm` is true, serve installs
// `validator_zc_gated.cbEvalGated` on the engine's `cb_eval` so every
// RMSNorm tensor fires the zero-copy substitute when the envelope admits.
// Flag default false; flip ON only after per-op perf follow-up amortizes
// the MFA cross-queue barrier (see capability_gaps #crossqueue).
//
// Design doc: docs/mfa_rmsnorm_wiring_research_2026_04_19.md (Candidate C).
// `-Dmfa=false` swap rationale: docs/u3_mfa_false_regression_research_2026_04_19.md.
const build_config = @import("config");
const validator_zc_gated_mod = if (build_config.use_mfa)
    @import("../engine/validator_zc_gated.zig")
else
    @import("../engine/validator_zc_gated_stub.zig");
const runtime_consumers = @import("../runtime/consumers.zig");
const exec_bridge = @import("../runtime/execution_binding_bridge.zig");
const scheduler_budget = @import("../runtime/scheduler_budget.zig");
// Tagged data origin — see docs/ARCHITECTURAL_MANIFESTO.md axis A.
// Migration path: grammar compile replaces its `from_wire: bool` flag
// with Tagged(.zig_literal | .wire_json) so the bool-trap can never be
// mis-set at a call site.
// Named import routed via main_mod (see build.zig) — matches the
// import shape used by src/http/arrows/*.zig so `origin` is a single
// module instance across the exe. Relative-path alias would trip
// Zig's "file in two modules" rule once pipeline.zig's arrow-file
// transitive imports are pulled into main_mod.
const origin_mod = @import("origin");
const serve_request_spine = @import("../serve_request_spine.zig");

// Wave 6.C5 — Arrow-pipeline bootstrap (additive, feature-flagged).
// The bootstrap module wraps the existing imperative `setupConnection`
// in a `LeaseWrap` jacket with an NDJSON `EvidenceSink` attached, so
// Wave 6.C1 (LeaseWrap) + Wave 6.C4 (evidence sink) activate together
// behind ONE flag: `ServeConfig.use_arrow_pipeline`.
//
// Default is `false` — the live path stays byte-for-byte on the old
// imperative function. Flip to `true` only after the
// `test-serve-parity` gate (100 golden requests) passes for 30 days.
// Wave 8 migration target replaces the runtime bool with
// `@import("build_options").use_arrow_pipeline` so the disabled path
// is DCE-eliminated at compile time.
//
// Rollback is a one-line flag flip — this module never mutates the
// imperative path.
const bootstrap = @import("../serve/bootstrap.zig");
// Per-stage ns probe for the serve decode hot path. Phase 2 of
// docs/decode_probe_plan_research_2026_04_19.md. Observer-only: single
// global instance; each stage call site wraps work in `now()` deltas
// and forwards to `/metrics/decode_probe`. No allocation, no branching
// on decode logic.
const decode_probe_mod = @import("../serve/decode_probe.zig");
// Wave 6.C5 — real vtable adapters (template / tokenizer / scheduler /
// template_cache / admission / writer / decode_driver) backing the
// cross-file arrow chain in `src/http/pipeline.zig`. Kept as a
// stand-alone module (not force-referenced from serve.zig) so
// `zig build serve-test` — which exercises serve.zig's own tests —
// doesn't transitively require llama.cpp-dependent symbols from the
// real template / tokenizer / scheduler adapters. The real live
// switch-over to `arrow_driver.bindFromServe` + `runArrowPipeline`
// lands as a follow-up commit once the scheduler `singleStep()`
// extraction is available (see arrow_driver.zig header).

/// Hard upper bound on simultaneous streaming connections — sizes
/// stack arrays (conns, session_ids). Runtime effective cap is
/// ServeConfig.max_concurrent which may be lower. Bumped 4→16 as
/// part of F档 (2026-04-17); 16 slots × ~2KB each = ~32KB static.
const MAX_CONCURRENT = 16;

fn resolvedMaxConcurrent(config: *const ServeConfig) u32 {
    return @min(config.max_concurrent, MAX_CONCURRENT);
}

fn resolvePageBudgetContract(
    engine_context_tokens: u32,
    config: *const ServeConfig,
) page_budget_contract.ServePageBudgetCapacity {
    return page_budget_contract.ServePageBudgetCapacity.resolve(
        engine_context_tokens,
        resolvedMaxConcurrent(config),
        config.page_budget_headroom_requests,
    );
}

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
            "Edge boundary: public listener detected; keep TLS/auth/rate-limit/WAF at the proxy or ingress layer\n",
            .{},
        );
    } else {
        std.debug.print("Edge boundary: loopback/internal worker listener\n", .{});
    }
}

fn writeTokenBudgetError(
    stream: *const std.net.Stream,
    budget: request_token_budget.RequestTokenBudget,
) void {
    const fit = budget.fit();
    const message = switch (fit) {
        .ok => "request token budget is valid",
        .prompt_exceeds_session_capacity => "prompt token count exceeds session capacity",
        .prompt_exceeds_request_total_limit => "prompt token count exceeds request total-token policy",
        .requested_total_exceeds_session_capacity => "prompt_tokens + requested_completion_tokens exceeds session capacity",
        .requested_total_exceeds_request_total_limit => "prompt_tokens + requested_completion_tokens exceeds request total-token policy",
    };
    const code = switch (fit) {
        .ok => "ok",
        .prompt_exceeds_session_capacity,
        .requested_total_exceeds_session_capacity,
        => "context_length_exceeded",
        .prompt_exceeds_request_total_limit,
        .requested_total_exceeds_request_total_limit,
        => "request_token_limit_exceeded",
    };

    var body_buf: [1024]u8 = undefined;
    const body = std.fmt.bufPrint(
        &body_buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\",\"code\":\"{s}\",\"prompt_tokens\":{d},\"requested_completion_tokens\":{d},\"requested_total_tokens\":{d},\"engine_context_tokens\":{d},\"session_capacity_tokens\":{d},\"request_total_limit_tokens\":{d},\"effective_total_limit_tokens\":{d},\"completion_capacity_left\":{d}}}}}",
        .{
            message,
            code,
            budget.prompt_tokens,
            budget.requested_completion_tokens,
            budget.requested_total_tokens,
            budget.engine_context_tokens,
            budget.session_capacity_tokens,
            budget.request_total_limit_tokens,
            budget.effectiveTotalLimitTokens(),
            budget.completionCapacityLeft(),
        },
    ) catch "{\"error\":{\"message\":\"context length exceeded\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";

    var hdr_buf: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{body.len},
    ) catch "";
    _ = stream.write(hdr) catch {};
    _ = stream.write(body) catch {};
}

fn writeMessageCountBudgetError(stream: *const std.net.Stream, max_request_messages: usize) void {
    var body_buf: [256]u8 = undefined;
    const body = std.fmt.bufPrint(
        &body_buf,
        "{{\"error\":{{\"message\":\"message count exceeds request message budget\",\"type\":\"invalid_request_error\",\"code\":\"message_count_exceeded\",\"max_request_messages\":{d}}}}}",
        .{max_request_messages},
    ) catch "{\"error\":{\"message\":\"message count exceeds request message budget\",\"type\":\"invalid_request_error\",\"code\":\"message_count_exceeded\"}}";

    var hdr_buf: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{body.len},
    ) catch "";
    _ = stream.write(hdr) catch {};
    _ = stream.write(body) catch {};
}

/// Serve-time admission policy. `.none` preserves the legacy
/// MAX_CONCURRENT=4 behaviour. `.page_budget` consults a PagedAdmission
/// Resource Algebra gate before accepting a new request and returns HTTP 503
/// when pool capacity is exhausted.
pub const AdmissionPolicy = enum { none, page_budget };

pub const ServeConfig = struct {
    model_path: [:0]const u8,
    port: u16 = 8080,
    /// Explicit bind address/IP literal. Hostnames are not supported here.
    /// When set, overrides bind_all.
    bind_host: ?[]const u8 = null,
    /// When true, bind to 0.0.0.0 instead of 127.0.0.1. Default keeps the
    /// model process localhost-only unless the operator opts in explicitly.
    bind_all: bool = false,
    /// Kernel accept backlog for direct-bind mode.
    listen_backlog: u31 = 128,
    /// Inherited listening socket (socket activation). When present,
    /// bind_host/port/backlog become deployment metadata and the actual
    /// socket policy is owned by the supervisor.
    listen_fd: ?std.posix.fd_t = null,
    /// Explicit SO_REUSEADDR control for direct-bind mode. In inherited-fd
    /// mode the worker does not mutate socket options.
    reuse_address: bool = true,
    /// Explicit SO_REUSEPORT control for direct-bind mode. Unlike
    /// std.net.Address.listen(reuse_address=true), this does not happen
    /// implicitly.
    reuse_port: bool = false,
    /// Graceful drain window after SIGINT/SIGTERM before active streams
    /// are terminated.
    graceful_shutdown_timeout_ms: u32 = 30_000,
    n_ctx: u32 = 4096,
    /// Let llama.cpp fit n_ctx and GPU-layer placement to available memory.
    auto_fit: bool = false,
    /// Explicit GPU layer count. Null means "follow policy default"; when set
    /// it overrides auto_fit and requests this concrete placement.
    gpu_layers_override: ?i32 = null,
    /// Per-session retained history ceiling. Null means "follow n_ctx".
    session_capacity_tokens: ?u32 = null,
    /// Per-request prompt+completion ceiling. Null means "follow session
    /// capacity". This lets the worker reserve a larger physical session
    /// arena while keeping public request policy tighter.
    request_total_limit_tokens: ?u32 = null,
    /// HTTP request body ceiling for `/v1/chat/completions`. Null means
    /// "use the serve-mode default ingress contract".
    max_http_body_bytes: ?usize = null,
    /// Max number of chat messages accepted from one request body. Null means
    /// "use the serve-mode default ingress contract".
    max_request_messages: ?usize = null,
    /// Default sampling temperature for requests that omit `temperature`.
    temperature: f32 = 0,
    /// Default top-k for non-greedy requests that omit `top_k`.
    top_k: i32 = 40,
    /// Default top-p for non-greedy requests that omit `top_p`.
    top_p: f32 = 0.9,
    /// Default RNG seed for non-greedy requests that omit `seed`.
    seed: u32 = 42,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    system_prompt: ?[]const u8 = null,
    prefix_cache: bool = false,
    prefix_cache_root: []const u8 = "/tmp/zigllm_tmpl_cache",
    max_template_tokens: u32 = 2048,
    /// Chat-template render scratch for serve-mode request formatting. Null
    /// means "use the serve standard render budget".
    max_template_render_bytes: ?usize = null,
    /// Smallest prompt length worth auto-registering into the runtime prefix
    /// cache. Null means "use the serve default threshold".
    min_prefix_register_tokens: ?u32 = null,
    warmup: bool = false,
    /// LoRA adapter path (optional, supports hot-reload on mtime change)
    lora_path: ?[*:0]const u8 = null,
    lora_scale: f32 = 1.0,
    /// Response log path (JSONL). Defaults to /tmp/zigllm_responses.jsonl
    log_path: ?[]const u8 = null,
    /// Serve-time admission policy (default: none). See AdmissionPolicy.
    admission_policy: AdmissionPolicy = .none,
    /// Wave mfa-rmsnorm-wiring: install the zero-copy MFA RMSNorm
    /// substitute on `cb_eval` during Engine.init. Default **false** —
    /// the flag ships default-off per the Phase 3 bench expectation that
    /// per-RMSNorm cross-queue barrier cost (-18% per capability_gaps
    /// #crossqueue) outweighs MFA's per-kernel speedup at 49 sites/token.
    /// Flip ON after MFA accepts an external MTLCommandQueue or the
    /// batched-barrier follow-up lands. See
    /// docs/mfa_rmsnorm_wiring_research_2026_04_19.md §9.
    use_mfa_rmsnorm: bool = false,
    /// Optional override for the envelope's `max_abs_input`. Null = use
    /// the default (255, safe for unpatched MFA). Set to a higher value
    /// (e.g. 1e9) when running against a patched MFA where
    /// `cache_padding * cache_padding` is promoted to f32 in the shader.
    mfa_rmsnorm_max_abs_input: ?f32 = null,
    /// Extra admission headroom beyond max_concurrent when page-budget is
    /// active. Null means "use the serve-mode default contract".
    page_budget_headroom_requests: ?u32 = null,
    /// Trigger KV compaction when fragmentation ratio exceeds this value.
    /// Null means "use the serve-mode scheduler default".
    kv_defrag_trigger_ratio: ?f32 = null,
    /// Target number of prompt tokens one scheduler pass should advance for a
    /// processing prompt before yielding back to the main loop.
    prefill_chunk_tokens: ?u32 = null,
    /// Effective cap on simultaneous streams. Must be ≤ MAX_CONCURRENT
    /// comptime limit. Defaults to 4 (legacy behaviour). Override via
    /// --max-concurrent CLI flag. Lets deployments pick the tradeoff
    /// between throughput and per-stream latency without a rebuild.
    max_concurrent: u32 = 4,
    /// Additional model id aliases (AA档, 2026-04-17).
    /// `/v1/models` lists these in addition to the primary derived id;
    /// requests whose `"model"` field matches any alias route to the
    /// primary engine. Enables OpenAI-compat clients that hard-code
    /// model ids like "gpt-4" or "claude-3.5" to work against a local
    /// deployment without client-side changes. True multi-engine
    /// serving (separate Engine+Scheduler per model) is future work.
    model_aliases: []const []const u8 = &.{},
    /// Wave 6.C5 feature flag — route each `/v1/chat/completions`
    /// request through the Arrow-pipeline bootstrap (LeaseWrap +
    /// EvidenceSink) wrapping the same `setupConnection` body.
    ///
    /// **Default flipped `false → true` 2026-04-19** per
    /// `docs/flag_engage_research_2026_04_19.md`. With the flag on,
    /// each request engages:
    ///   - WT-C1 LeaseWrap         (acquire/discharge lease per request)
    ///   - WT-C4 EvidenceSink      (NDJSON audit trail at evidence_archive_path)
    ///   - WT-C2 ConstraintState   (already inside grammar arrow T5)
    ///   - WT-C3 DispatchResult v2 (separate feature flag for now)
    ///
    /// What this flag does NOT engage (Wave 10 owns):
    ///   - The cross-file T1>>>T2>>>...>>>T6 arrow chain via
    ///     `bootstrap.runArrowPipeline`. serve.zig today routes through
    ///     `setupConnectionArrow` → `runViaLease(setupConnection)`,
    ///     which preserves the imperative inner body byte-for-byte.
    ///     `runArrowPipeline` is exercised only by tests until the
    ///     Wave 10 commit moves it onto the production hot path.
    ///   - GrammarCache v2 in serve.zig (no `GrammarCache(ServeSpec)`
    ///     instance is constructed at boot — see Wave 7.1.B research
    ///     §7 Risk D). Engagement waits on the same Wave 10 routing.
    ///   - ChatLifecycleSpec transitions in production (only fire from
    ///     `runArrowPipeline` — same Wave 10 dependency).
    ///
    /// Parity gate: `zig build test-serve-parity` (100/100 bit-identical
    /// `inner` vs `runViaLease(inner)` over a 100-request synthetic
    /// corpus) PRECEDES the flip and is structurally preserved by it
    /// (the test's invariant does not depend on this field's value).
    ///
    /// Engaged-flag smoke: `zig build test-flags-engaged-smoke` exercises
    /// runViaLease + runArrowPipeline at the function-call boundary and
    /// asserts metrics + evidence emission align with the new defaults.
    ///
    /// Rollback: set back to `false`; the imperative `setupConnection`
    /// path is retained unchanged. The disabled-flag path is exercised
    /// by FE.E3 in test-flags-engaged-smoke.
    ///
    /// Wave 8 migration: replace this bool with
    /// `@import("build_options").use_arrow_pipeline`. The disabled
    /// code path DCEs; no runtime branch on the hot path.
    ///
    /// Documented in src/serve/bootstrap.zig header ("Feature flag").
    use_arrow_pipeline: bool = true,
    /// Wave 6.C4 NDJSON evidence archive path — only consulted when
    /// `use_arrow_pipeline == true`. `/tmp` scratch is explicitly
    /// disallowed per memory `feedback_no_tmp_for_deps`; operator must
    /// supply a concrete path (default targets `data/` under cwd).
    evidence_archive_path: []const u8 = "data/evidence_archive.ndjson",
    /// Master gate for EvidenceSink NDJSON emission on the Arrow
    /// jacket's hot path. When `false`, `runViaLease` still acquires /
    /// discharges the lease and updates atomic counters, but skips the
    /// per-request `sink.emit(...)` calls. Lets operators decouple
    /// the audit-trail I/O cost from the typestate overhead.
    ///
    /// Added 2026-04-19 for the decode-overhead physical bench. Default
    /// `true` to preserve existing observability behaviour.
    evidence_enabled: bool = true,
    /// Master gate for the ChatLifecycleSpec typestate driver. When
    /// `false`, PipelineConfig.use_chat_lifecycle is also set to false
    /// so `runArrowPipeline` skips the 5-state machine transitions.
    ///
    /// NOTE: today this has ZERO effect on the production hot path
    /// because `runArrowPipeline` is not on serve.zig's dispatch. It is
    /// wired for completeness and for bench isolation (per
    /// `docs/decode_overhead_physical_bench_2026_04_19.md`).
    use_chat_lifecycle: bool = true,
    /// Master gate for GrammarCache v2 engagement. Plumbed through
    /// `runArrowPipeline`'s T5 Arrow. Today the production serve path
    /// uses `getOrBuildGrammarSampler` (hand-rolled LRU) and never
    /// constructs a `GrammarCache(ServeSpec)`, so this flag is dormant
    /// in production. Kept for flag-symmetry across the four
    /// observability layers under test.
    use_grammar_cache: bool = true,
};

/// Per-request parameters parsed from JSON body.
const RequestParams = struct {
    /// BNF grammar string for constrained sampling (from "grammar" field).
    grammar: ?[]const u8 = null,
    /// Max completion tokens for this request. Accepts both the legacy
    /// `max_tokens` and the newer `max_completion_tokens`.
    max_tokens: u32 = 2048,
    /// Temperature override (from "temperature" field). Null means
    /// "inherit the server's default temperature".
    temperature: ?f32 = null,
    /// Top-k override. Null means "inherit the server default".
    top_k: ?i32 = null,
    /// Top-p override. Null means "inherit the server default".
    top_p: ?f32 = null,
    /// RNG seed override. Null means "inherit the server default".
    seed: ?u32 = null,
    /// Whether response_format asks for json_object.
    json_mode: bool = false,
    /// Whether the server may infer a built-in formal grammar from the
    /// prompt when neither explicit grammar nor json_mode is present.
    /// Parsed from `auto_formal_intent` or the legacy alias `auto_grammar`.
    auto_formal_intent: bool = true,
    /// Whether cache_control is requested (context caching API).
    cache_control: bool = false,
    /// TTL for cached context in seconds (default 300 = 5 min).
    cache_ttl: u32 = 300,
    /// OpenAI-compatible `stream` flag. When false, the response is a
    /// single JSON object (non-streaming); when true, SSE event-stream.
    /// OpenAI default = false; most of our existing clients use true.
    /// Treat "missing field" as true (preserves prior behaviour).
    stream: bool = true,
};

const ResolvedSamplerRecipe = struct {
    const Stochastic = struct {
        temperature: f32,
        top_k: i32,
        top_p: f32,
        seed: u32,
    };

    strategy: union(enum) {
        greedy,
        stochastic: Stochastic,
    },

    fn resolve(req_params: RequestParams, config: *const ServeConfig) ResolvedSamplerRecipe {
        const effective_temperature: f32 = if (req_params.temperature) |t|
            @max(@as(f32, 0), t)
        else
            config.temperature;
        if (effective_temperature <= 0) {
            return .{ .strategy = .greedy };
        }

        return .{
            .strategy = .{
                .stochastic = .{
                    .temperature = effective_temperature,
                    .top_k = if (req_params.top_k) |tk|
                        @max(@as(i32, 1), tk)
                    else
                        @max(@as(i32, 1), config.top_k),
                    .top_p = if (req_params.top_p) |tp|
                        std.math.clamp(tp, @as(f32, 0.0), @as(f32, 1.0))
                    else
                        std.math.clamp(config.top_p, @as(f32, 0.0), @as(f32, 1.0)),
                    .seed = req_params.seed orelse config.seed,
                },
            },
        };
    }

    fn install(self: ResolvedSamplerRecipe, request_sampler: *c.llama_sampler) void {
        switch (self.strategy) {
            .greedy => c.llama_sampler_chain_add(request_sampler, c.llama_sampler_init_greedy()),
            .stochastic => |stochastic| {
                c.llama_sampler_chain_add(request_sampler, c.llama_sampler_init_top_k(@intCast(stochastic.top_k)));
                c.llama_sampler_chain_add(request_sampler, c.llama_sampler_init_top_p(stochastic.top_p, 1));
                c.llama_sampler_chain_add(request_sampler, c.llama_sampler_init_temp(stochastic.temperature));
                c.llama_sampler_chain_add(request_sampler, c.llama_sampler_init_dist(stochastic.seed));
            },
        }
    }
};

const ParsedServeChatRequest = struct {
    params: RequestParams,
    messages: []const engine_mod.chat_template.ChatMessage,
    user_id: []const u8,

    const ParseError = error{
        NoMessages,
        MessageCountExceedsLimit,
    };

    fn parse(
        body: []const u8,
        system_prompt: ?[]const u8,
        message_storage: []engine_mod.chat_template.ChatMessage,
    ) ParseError!ParsedServeChatRequest {
        var n_messages: usize = 0;
        if (!hasSystemMessage(body)) {
            if (system_prompt) |sys| {
                if (n_messages >= message_storage.len) return error.MessageCountExceedsLimit;
                message_storage[n_messages] = .{ .role = .system, .content = sys };
                n_messages += 1;
            }
        }

        var pos: usize = 0;
        while (pos < body.len) {
            const role_key = "\"role\"";
            const role_key_opt = std.mem.indexOfPos(u8, body, pos, role_key);
            if (role_key_opt == null) break;
            if (n_messages >= message_storage.len) return error.MessageCountExceedsLimit;
            const after_role = role_key_opt.? + role_key.len;
            const role_val_start = skipJsonSeparator(body, after_role) orelse break;
            if (role_val_start >= body.len or body[role_val_start] != '"') break;
            const role_start = role_val_start + 1;
            const role_end = std.mem.indexOfPos(u8, body, role_start, "\"") orelse break;
            const role_str = body[role_start..role_end];

            const content_key = "\"content\"";
            const content_key_opt = std.mem.indexOfPos(u8, body, role_end, content_key);
            if (content_key_opt == null) break;
            const after_content = content_key_opt.? + content_key.len;
            const content_val_start = skipJsonSeparator(body, after_content) orelse break;
            if (content_val_start >= body.len or body[content_val_start] != '"') break;
            const content_start = content_val_start + 1;
            var content_end = content_start;
            while (content_end < body.len) : (content_end += 1) {
                if (body[content_end] == '"' and (content_end == 0 or body[content_end - 1] != '\\')) break;
            }

            const role: engine_mod.chat_template.ChatRole = if (std.mem.eql(u8, role_str, "system"))
                .system
            else if (std.mem.eql(u8, role_str, "assistant"))
                .assistant
            else if (std.mem.eql(u8, role_str, "tool"))
                .tool
            else
                .user;

            message_storage[n_messages] = .{ .role = role, .content = body[content_start..content_end] };
            n_messages += 1;
            pos = content_end + 1;
        }

        if (n_messages == 0) return error.NoMessages;

        return .{
            .params = parseRequestParams(body),
            .messages = message_storage[0..n_messages],
            .user_id = findJsonStringValue(body, "\"user_id\"") orelse
                findJsonTopLevelString(body, "user") orelse "",
        };
    }

    fn hasSystemMessage(body: []const u8) bool {
        var sp: usize = 0;
        while (std.mem.indexOfPos(u8, body, sp, "\"role\"")) |k| {
            const after = k + "\"role\"".len;
            var p = after;
            while (p < body.len and (body[p] == ' ' or body[p] == '\t' or body[p] == ':')) : (p += 1) {}
            if (p < body.len and body[p] == '"') {
                const vs = p + 1;
                const ve = std.mem.indexOfPos(u8, body, vs, "\"") orelse break;
                if (std.mem.eql(u8, body[vs..ve], "system")) return true;
                sp = ve;
            } else {
                sp = after;
            }
        }
        return false;
    }

    fn skipJsonSeparator(buf_in: []const u8, start: usize) ?usize {
        var p = start;
        while (p < buf_in.len and (buf_in[p] == ' ' or buf_in[p] == '\t' or buf_in[p] == '\r' or buf_in[p] == '\n')) : (p += 1) {}
        if (p >= buf_in.len or buf_in[p] != ':') return null;
        p += 1;
        while (p < buf_in.len and (buf_in[p] == ' ' or buf_in[p] == '\t' or buf_in[p] == '\r' or buf_in[p] == '\n')) : (p += 1) {}
        return p;
    }
};

// ============================================================
// Context Caching (Task 3)
// ============================================================

const MAX_CACHE_ENTRIES = 8;

const CacheEntry = struct {
    active: bool = false,
    hash: u64 = 0,
    n_tokens: u32 = 0,
    created_ns: i128 = 0,
    ttl_ns: i128 = 0,
};

/// Simple hash of system prompt content for cache key.
fn hashPrompt(text: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325; // FNV-1a
    for (text) |byte| {
        h ^= byte;
        h *%= 0x100000001b3;
    }
    return h;
}

/// Global prompt cache entries (shared across requests).
var prompt_cache: [MAX_CACHE_ENTRIES]CacheEntry = [_]CacheEntry{.{}} ** MAX_CACHE_ENTRIES;

/// Lookup cache entry by hash. Returns (index, entry) if found and not expired.
fn lookupCache(hash: u64) ?struct { idx: usize, entry: *CacheEntry } {
    const now = std.time.nanoTimestamp();
    for (&prompt_cache, 0..) |*entry, i| {
        if (entry.active and entry.hash == hash) {
            if (entry.ttl_ns > 0 and now - entry.created_ns > entry.ttl_ns) {
                // Expired
                entry.active = false;
                return null;
            }
            return .{ .idx = i, .entry = entry };
        }
    }
    return null;
}

/// Register a new cache entry.
fn registerCache(hash: u64, n_tokens: u32, ttl_seconds: u32) void {
    // Find free slot or evict oldest
    var best_idx: usize = 0;
    var oldest_ns: i128 = std.math.maxInt(i128);
    for (&prompt_cache, 0..) |*entry, i| {
        if (!entry.active) {
            best_idx = i;
            break;
        }
        if (entry.created_ns < oldest_ns) {
            oldest_ns = entry.created_ns;
            best_idx = i;
        }
    }
    prompt_cache[best_idx] = .{
        .active = true,
        .hash = hash,
        .n_tokens = n_tokens,
        .created_ns = std.time.nanoTimestamp(),
        .ttl_ns = @as(i128, ttl_seconds) * 1_000_000_000,
    };
}

// ============================================================
// Grammar compile cache (A2, 2026-04-17)
// ============================================================
//
// llama_sampler_init_grammar parses + compiles the BNF from scratch each
// call. Observed ~200 ms cold on a 1.5B model (measured in the
// auto-grammar A/B bench: req A 1101 ms vs req B 230 ms; the ~870 ms gap
// is almost entirely grammar compilation amortized over a 48-token decode).
//
// Cache keeps up to MAX_GRAMMAR_CACHE "prototype" samplers, keyed by
// FNV-1a hash of the BNF string. Per-request code does
// llama_sampler_clone(prototype) to get a fresh instance that shares the
// compiled grammar state but has its own reset/apply counters.
// Eviction: LRU.

const MAX_GRAMMAR_CACHE = 8;

const GrammarCacheEntry = struct {
    active: bool = false,
    hash: u64 = 0,
    /// Prototype sampler. Never added to a chain (cloned instead).
    /// Freed at server shutdown or on eviction.
    prototype: ?*c.llama_sampler = null,
    last_used_ns: i128 = 0,
};

var grammar_cache: [MAX_GRAMMAR_CACHE]GrammarCacheEntry = .{GrammarCacheEntry{}} ** MAX_GRAMMAR_CACHE;

/// Observability counters for the grammar cache. Incremented inside
/// `getOrBuildGrammarSampler` and read by `/metrics/grammar_cache` +
/// `/metrics/serve_summary`. Single-threaded event loop so plain u64 is safe;
/// we use `@atomicRmw` with `.monotonic` so the numbers stay correct if a
/// future refactor reads from another thread.
var grammar_cache_hits: u64 = 0;
var grammar_cache_misses: u64 = 0;
var grammar_cache_evictions: u64 = 0;

/// Decode-batch formation counters. Fed from `runDecodeFrontierBatch().witness`
/// so operators can distinguish "nothing happened" from "batch stopped at a
/// physical boundary" and from "candidates were simply not decode-ready yet".
var decode_batch_steps_total: u64 = 0;
var decode_batch_truncations_total: u64 = 0;
var decode_batch_token_capacity_stops_total: u64 = 0;
var decode_batch_entry_capacity_stops_total: u64 = 0;
var decode_batch_packed_sessions_total: u64 = 0;
var decode_batch_skipped_not_ready_total: u64 = 0;
var client_disconnects_total: u64 = 0;
var post_decode_sample_calls_total: u64 = 0;
var post_decode_sample_ns_total: u64 = 0;
var post_decode_detokenize_calls_total: u64 = 0;
var post_decode_detokenize_ns_total: u64 = 0;
var prefill_chunk_steps_total: u64 = 0;
var prefill_chunk_tokens_total: u64 = 0;
var prefill_sessions_completed_total: u64 = 0;
var page_budget_slot_scan_full_total: u64 = 0;
var page_budget_reject_over_capacity_total: u64 = 0;
var page_budget_reject_slot_taken_total: u64 = 0;
var page_budget_reject_slot_out_of_range_total: u64 = 0;
var page_budget_reject_internal_error_total: u64 = 0;

/// Per-stage decode probe (phase 2 of the decode-probe plan). Single
/// global; event loop writes monotonic atomics, scrape endpoint reads
/// the snapshot. Cost per probed call site ≈ 30 ns (one nanoTimestamp
/// pair + one atomic add) — upper bound ~300 ns/token across all
/// probes, <5% of the 6.4 ms/token budget.
var decode_probe_state = decode_probe_mod.DecodeProbe.init();

fn notePageBudgetSlotScanFull() void {
    _ = @atomicRmw(u64, &page_budget_slot_scan_full_total, .Add, 1, .monotonic);
}

fn notePageBudgetReject(reason: scheduler_mod.AdmissionReason) void {
    const counter = switch (reason) {
        .over_capacity => &page_budget_reject_over_capacity_total,
        .slot_taken => &page_budget_reject_slot_taken_total,
        .slot_out_of_range => &page_budget_reject_slot_out_of_range_total,
        .internal_error => &page_budget_reject_internal_error_total,
        .none, .admitted => return,
    };
    _ = @atomicRmw(u64, counter, .Add, 1, .monotonic);
}

fn liveRequestFailureForAdmissionReason(reason: scheduler_mod.AdmissionReason) exec_bridge.LiveRequestFailure {
    return switch (reason) {
        .over_capacity => .admission_page_budget_over_capacity,
        .slot_taken => .admission_page_budget_slot_taken,
        .slot_out_of_range => .admission_page_budget_slot_out_of_range,
        .internal_error => .admission_page_budget_internal_error,
        .none, .admitted => .admission_page_budget_internal_error,
    };
}

/// Return a cloned sampler that enforces `grammar_text`, compiling and
/// caching the prototype on first use. Returns null on compile failure or
/// OOM. Caller owns the returned sampler; chain_add takes ownership too.
///
/// `grammar_text.origin` determines normalization:
///   .zig_literal / .gguf_meta — bytes are already in native GBNF;
///                                pass through unchanged.
///   .wire_json / .user_opaque — bytes are JSON-escaped; decode via
///                                jsonUnescape before compile.
///
/// The previous `from_wire: bool` signature was a bool-trap: the
/// caller had to remember which direction was which. The Tagged
/// wrapper forces the caller to DECLARE the origin at the boundary,
/// and the function can no longer be called with a mis-typed slice.
/// Caught 2026-04-17 self-audit: the JSON grammar's `string ::= "\""`
/// rule contains LITERAL backslashes; unescaping it stripped them and
/// produced `string ::= """`, which failed GBNF parse with
/// `expecting newline or end at ]* """`. Tagged-origin migration
/// documented in docs/ARCHITECTURAL_MANIFESTO.md axis A.
fn getOrBuildGrammarSampler(
    vocab: *const c.llama_vocab,
    grammar_text: origin_mod.TaggedBytes,
) ?*c.llama_sampler {
    var decoded_buf: [4096]u8 = undefined;
    if (grammar_text.bytes.len >= decoded_buf.len) return null;
    const decoded = origin_mod.normalise(grammar_text, &decoded_buf);
    const h = hashPrompt(decoded);

    // Fast path: cache hit.
    for (&grammar_cache) |*entry| {
        if (entry.active and entry.hash == h) {
            entry.last_used_ns = std.time.nanoTimestamp();
            _ = @atomicRmw(u64, &grammar_cache_hits, .Add, 1, .monotonic);
            return c.llama_sampler_clone(entry.prototype.?);
        }
    }

    // Cold path: null-terminate the decoded grammar for the C API.
    var gz: [4096]u8 = undefined;
    if (decoded.len >= gz.len) return null;
    @memcpy(gz[0..decoded.len], decoded);
    gz[decoded.len] = 0;

    const proto = c.llama_sampler_init_grammar(vocab, @ptrCast(&gz), "root") orelse return null;
    _ = @atomicRmw(u64, &grammar_cache_misses, .Add, 1, .monotonic);

    // Insert into the cache. LRU eviction across MAX_GRAMMAR_CACHE slots.
    var victim_idx: usize = 0;
    var oldest_ns: i128 = std.math.maxInt(i128);
    for (&grammar_cache, 0..) |*entry, i| {
        if (!entry.active) {
            victim_idx = i;
            oldest_ns = -1;
            break;
        }
        if (entry.last_used_ns < oldest_ns) {
            oldest_ns = entry.last_used_ns;
            victim_idx = i;
        }
    }
    if (grammar_cache[victim_idx].active) {
        if (grammar_cache[victim_idx].prototype) |p| c.llama_sampler_free(p);
        _ = @atomicRmw(u64, &grammar_cache_evictions, .Add, 1, .monotonic);
    }
    grammar_cache[victim_idx] = .{
        .active = true,
        .hash = h,
        .prototype = proto,
        .last_used_ns = std.time.nanoTimestamp(),
    };
    // Return a clone so the caller's chain_add can own an independent
    // instance. The prototype stays in the cache for future requests.
    return c.llama_sampler_clone(proto);
}

// ============================================================
// Response Logging (Task 1a: Personalization pipeline)
// ============================================================

const DEFAULT_LOG_PATH = "/tmp/zigllm_responses.jsonl";

/// Append one JSON line to the response log file.
/// Format: {"prompt":"...","response":"...","timestamp":N,"model":"...","user_id":"..."}
fn logResponse(
    log_path: []const u8,
    prompt_text: []const u8,
    response_text: []const u8,
    model_path: []const u8,
    user_id: []const u8,
) void {
    const file = std.fs.cwd().openFile(log_path, .{ .mode = .write_only }) catch |err| blk: {
        if (err == error.FileNotFound) {
            break :blk std.fs.cwd().createFile(log_path, .{}) catch {
                std.debug.print("[log] Failed to create log file: {s}\n", .{log_path});
                return;
            };
        }
        std.debug.print("[log] Failed to open log file: {s}\n", .{log_path});
        return;
    };
    defer file.close();

    // Seek to end for append
    file.seekFromEnd(0) catch {};

    const ts = std.time.timestamp();

    // Write JSONL that remains parseable even when the response contains
    // newlines, quotes, or control characters. Old logs were broken because
    // `escapeJsonSimple` only truncated; it never emitted valid JSON escapes.
    const prompt_slice = prompt_text[0..@min(prompt_text.len, 2048)];
    const response_slice = response_text[0..@min(response_text.len, 2048)];
    const model_slice = model_path[0..@min(model_path.len, 512)];
    const user_slice = user_id[0..@min(user_id.len, 128)];

    var prompt_json_buf: [12 * 1024]u8 = undefined;
    var response_json_buf: [12 * 1024]u8 = undefined;
    var model_json_buf: [3 * 1024]u8 = undefined;
    var user_json_buf: [1024]u8 = undefined;
    const prompt_json = jsonEscape(prompt_slice, &prompt_json_buf);
    const response_json = jsonEscape(response_slice, &response_json_buf);
    const model_json = jsonEscape(model_slice, &model_json_buf);
    const user_json = jsonEscape(user_slice, &user_json_buf);

    var buf: [32 * 1024]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, "{{\"prompt\":\"{s}\",\"response\":\"{s}\",\"timestamp\":{d},\"model\":\"{s}\",\"user_id\":\"{s}\"}}\n", .{
        prompt_json,
        response_json,
        ts,
        model_json,
        user_json,
    }) catch return;
    _ = file.write(line) catch {};
}

/// Simple JSON string escaping for logging (replaces " with \", \ with \\, newlines with \n).
/// Returns a bounded slice. Caller must use the result before it goes out of scope.
fn escapeJsonSimple(input: []const u8) []const u8 {
    // For simplicity, we truncate to avoid buffer overflows in the caller's bufPrint.
    // The log is best-effort; we don't need perfect fidelity.
    const max = @min(input.len, 2048);
    return input[0..max];
}

/// JSON-escape `input` into `out_buf`. Returns the populated slice.
/// Handles the six mandatory escapes (" \ / \n \r \t \b \f) and
/// encodes other control chars as \u00XX. Non-control UTF-8 passes
/// through unchanged. Caller's buffer must be ≥ 6× input size worst
/// case; if it overflows, the output is truncated at the last safe
/// boundary (so the consumer still sees valid JSON).
fn jsonEscape(input: []const u8, out_buf: []u8) []const u8 {
    var w: usize = 0;
    for (input) |ch| {
        // Reserve 6 bytes for a potential \u00XX expansion.
        if (w + 6 > out_buf.len) break;
        switch (ch) {
            '"' => {
                out_buf[w] = '\\';
                out_buf[w + 1] = '"';
                w += 2;
            },
            '\\' => {
                out_buf[w] = '\\';
                out_buf[w + 1] = '\\';
                w += 2;
            },
            '\n' => {
                out_buf[w] = '\\';
                out_buf[w + 1] = 'n';
                w += 2;
            },
            '\r' => {
                out_buf[w] = '\\';
                out_buf[w + 1] = 'r';
                w += 2;
            },
            '\t' => {
                out_buf[w] = '\\';
                out_buf[w + 1] = 't';
                w += 2;
            },
            0x08 => {
                out_buf[w] = '\\';
                out_buf[w + 1] = 'b';
                w += 2;
            },
            0x0c => {
                out_buf[w] = '\\';
                out_buf[w + 1] = 'f';
                w += 2;
            },
            0...0x07, 0x0b, 0x0e...0x1f => {
                const hex = "0123456789abcdef";
                out_buf[w] = '\\';
                out_buf[w + 1] = 'u';
                out_buf[w + 2] = '0';
                out_buf[w + 3] = '0';
                out_buf[w + 4] = hex[(ch >> 4) & 0xf];
                out_buf[w + 5] = hex[ch & 0xf];
                w += 6;
            },
            else => {
                out_buf[w] = ch;
                w += 1;
            },
        }
    }
    return out_buf[0..w];
}

// ============================================================
// LoRA Hot-Reload (Task 1b)
// ============================================================

/// Check if a LoRA file has been updated (by comparing mtime).
/// If updated, reload it on the engine's model.
fn checkLoraReload(
    eng: *engine_mod.Engine,
    lora_path: [*:0]const u8,
    lora_scale: f32,
    last_mtime: *i128,
    current_adapter: *?*c.llama_adapter_lora,
) void {
    const path_slice = std.mem.sliceTo(lora_path, 0);
    const stat = std.fs.cwd().statFile(path_slice) catch return;
    const mtime = stat.mtime;
    if (mtime != last_mtime.*) {
        std.debug.print("[lora-reload] Detected mtime change on {s}, reloading...\n", .{path_slice});
        // Free old adapter if present
        if (current_adapter.*) |old| {
            c.llama_adapter_lora_free(old);
            current_adapter.* = null;
        }
        // Load new adapter
        const new_adapter = c.llama_adapter_lora_init(eng.model, lora_path);
        if (new_adapter) |adapter| {
            var adapters_arr = [_]*c.llama_adapter_lora{adapter};
            var scales = [_]f32{lora_scale};
            _ = c.llama_set_adapters_lora(eng.ctx, @ptrCast(&adapters_arr), 1, &scales);
            current_adapter.* = adapter;
            std.debug.print("[lora-reload] LoRA reloaded successfully\n", .{});
        } else {
            std.debug.print("[lora-reload] WARNING: failed to reload LoRA\n", .{});
        }
        last_mtime.* = mtime;
    }
}

// ============================================================
// Per-user LoRA (Task 1d)
// ============================================================

const MAX_USER_LORAS = 16;

const UserLoraEntry = struct {
    active: bool = false,
    user_id_buf: [64]u8 = undefined,
    user_id_len: usize = 0,
    lora_path_buf: [256]u8 = undefined,
    lora_path_len: usize = 0,
    adapter: ?*c.llama_adapter_lora = null,

    fn userId(self: *const UserLoraEntry) []const u8 {
        return self.user_id_buf[0..self.user_id_len];
    }
};

/// Global per-user LoRA table.
var user_loras: [MAX_USER_LORAS]UserLoraEntry = [_]UserLoraEntry{.{}} ** MAX_USER_LORAS;

/// Find or create a LoRA entry for a user. Returns the adapter (or null).
fn getUserLoraAdapter(
    eng: *engine_mod.Engine,
    user_id: []const u8,
) ?*c.llama_adapter_lora {
    if (user_id.len == 0 or user_id.len > 64) return null;

    // Lookup existing
    for (&user_loras) |*entry| {
        if (entry.active and entry.user_id_len == user_id.len and
            std.mem.eql(u8, entry.userId(), user_id))
        {
            return entry.adapter;
        }
    }

    // Try to load from /tmp/zigllm_lora/<user_id>/adapter.gguf
    var path_buf: [256]u8 = undefined;
    const lora_path = std.fmt.bufPrint(&path_buf, "/tmp/zigllm_lora/{s}/adapter.gguf", .{user_id}) catch return null;

    // Check if file exists
    std.fs.cwd().access(lora_path, .{}) catch return null;

    // Find free slot
    for (&user_loras) |*entry| {
        if (!entry.active) {
            @memcpy(entry.user_id_buf[0..user_id.len], user_id);
            entry.user_id_len = user_id.len;
            @memcpy(entry.lora_path_buf[0..lora_path.len], lora_path);
            entry.lora_path_len = lora_path.len;

            // Null-terminate for C API
            entry.lora_path_buf[lora_path.len] = 0;
            const adapter = c.llama_adapter_lora_init(eng.model, @ptrCast(&entry.lora_path_buf));
            entry.adapter = adapter;
            entry.active = true;

            if (adapter != null) {
                std.debug.print("[user-lora] Loaded LoRA for user '{s}'\n", .{user_id});
            } else {
                std.debug.print("[user-lora] WARNING: failed to load LoRA for user '{s}'\n", .{user_id});
            }
            return adapter;
        }
    }

    std.debug.print("[user-lora] WARNING: no free slot for user '{s}'\n", .{user_id});
    return null;
}

/// State for one active streaming connection.
const ActiveConn = struct {
    active: bool = false,
    stream: std.net.Stream,
    /// Stable scheduler-owned id for this live request. `cleanup()` uses this
    /// to destroy the logical session and release its backend residency.
    session_id: scheduler_mod.SessionId = 0,
    /// Snapshot of the current backend-resident handle inside the connection
    /// shell, not the session's source-of-truth identity.
    backend_residency_id: c.llama_seq_id = -1,
    /// Request-local sampler chain. Created in `setupConnection()`, then owned
    /// by the ActiveConn until `cleanup()` frees it.
    sampler: ?*c.llama_sampler = null,
    gen_count: u32 = 0,
    max_tokens: u32 = 2048,
    /// Page-budget table slot. -1 when admission policy is `.none`.
    /// Owned by the connection after setupConnection transfers it from the
    /// handler-local reserve. Released in `cleanup()` after noting decoded
    /// tokens — this is where `onTokensWritten` goes live.
    page_budget_slot: i32 = -1,
    /// Retention guard for the matched prefix's template_seq. Non-null
    /// whenever the request rode a TemplateCache hit; released in
    /// cleanup() so TemplateCache LRU eviction can reclaim the slot.
    /// Discharges prefix_refcount_phantom.
    prefix_retention_guard: ?scheduler_mod.prefix_retention.RetainGuard = null,
    tool_buf: tool_detect.ToolCallBuffer = tool_detect.ToolCallBuffer.init(),
    // Response logging: accumulate response text
    response_buf: [4096]u8 = undefined,
    response_len: usize = 0,
    // Prompt text (truncated copy for logging)
    prompt_buf: [1024]u8 = undefined,
    prompt_len: usize = 0,
    // User ID for per-user LoRA and logging
    user_id_buf: [64]u8 = undefined,
    user_id_len: usize = 0,
    /// OpenAI-compatible `stream` flag. When true (default, legacy), we
    /// write SSE events per token and `data: [DONE]` at end. When false,
    /// we skip all per-token writes and emit one JSON response object at
    /// cleanup time.
    stream_mode: bool = true,
    /// Distinguishes normal completion from client-aborted cleanup so the
    /// worker does not emit a fake successful terminator after the peer is gone.
    completion_status: request_lifecycle.CompletionStatus = .success,
    /// Prompt token count (for usage.prompt_tokens in the response).
    prompt_tokens: u32 = 0,
    /// Cached-prefix token count (for usage.cached_tokens). Set by
    /// setupConnection from scheduler's matched_prefix.
    cached_tokens: u32 = 0,
    /// OpenAI `tool_calls[]` emission state (N档, 2026-04-17). When
    /// `tool_detect` finds a `<tool_call>{...}</tool_call>` marker,
    /// cleanup() emits an OpenAI-compliant response with
    /// finish_reason="tool_calls" instead of normal content. Buffers
    /// the name + arguments JSON for embedding into the final body.
    has_tool_call: bool = false,
    tool_name_buf: [256]u8 = undefined,
    tool_name_len: usize = 0,
    tool_args_buf: [2048]u8 = undefined,
    tool_args_len: usize = 0,
    logical_program_id: []const u8 = "",
    selected_kernel_name: []const u8 = "",
    admission_lane: []const u8 = "",
    fingerprint_hash: u64 = 0,
    decision_state: decision_mod.DecisionState = .unresolved,
    consumer_truth_class: dispatch_consumer.TruthClass = .metadata_only,
    exact_mode: bool = false,
    prefix_resident: bool = false,
    identity_truth: serve_request_spine.IdentityTruth = .serve_fallback,
    prefix_register_pending: bool = false,
    matched_prefix_tokens: u32 = 0,

    fn appendResponse(self: *ActiveConn, text: []const u8) void {
        const space = self.response_buf.len - self.response_len;
        const to_copy = @min(text.len, space);
        if (to_copy > 0) {
            @memcpy(self.response_buf[self.response_len .. self.response_len + to_copy], text[0..to_copy]);
            self.response_len += to_copy;
        }
    }

    fn captureToolCall(self: *ActiveConn, tc: tool_detect.ToolCall) void {
        self.has_tool_call = true;
        const nm = @min(tc.name.len, self.tool_name_buf.len);
        @memcpy(self.tool_name_buf[0..nm], tc.name[0..nm]);
        self.tool_name_len = nm;
        const ag = @min(tc.arguments.len, self.tool_args_buf.len);
        @memcpy(self.tool_args_buf[0..ag], tc.arguments[0..ag]);
        self.tool_args_len = ag;
    }

    fn finalizeToolCallIfNeeded(self: *ActiveConn) void {
        if (!self.has_tool_call) {
            if (self.tool_buf.finalizePartialCall()) |tc| {
                self.captureToolCall(tc);
            }
        }
    }

    fn chatCompletionResponse(self: *ActiveConn) ChatCompletionResponse {
        self.finalizeToolCallIfNeeded();
        return if (self.has_tool_call)
            .{
                .choice = .{ .tool_call = .{
                    .name = self.tool_name_buf[0..self.tool_name_len],
                    .arguments = self.tool_args_buf[0..self.tool_args_len],
                } },
                .prompt_tokens = self.prompt_tokens,
                .completion_tokens = self.gen_count,
                .cached_tokens = self.cached_tokens,
            }
        else
            .{
                .choice = .{ .stop = self.response_buf[0..self.response_len] },
                .prompt_tokens = self.prompt_tokens,
                .completion_tokens = self.gen_count,
                .cached_tokens = self.cached_tokens,
            };
    }

    fn cleanup(
        self: *ActiveConn,
        scheduler: *scheduler_mod.Scheduler,
        eng: *engine_mod.Engine,
        model_path: []const u8,
        log_path_opt: ?[]const u8,
    ) void {
        // Log the completed response
        if (self.response_len > 0 or self.prompt_len > 0) {
            const lp = log_path_opt orelse DEFAULT_LOG_PATH;
            logResponse(
                lp,
                self.prompt_buf[0..self.prompt_len],
                self.response_buf[0..self.response_len],
                model_path,
                self.user_id_buf[0..self.user_id_len],
            );
        }
        if (self.session_id != 0) {
            scheduler.destroySession(self.session_id);
            self.session_id = 0;
        } else if (self.backend_residency_id >= 0) {
            _ = c.llama_memory_seq_rm(c.llama_get_memory(eng.ctx), self.backend_residency_id, -1, -1);
        }
        // Page-budget admission: note tokens actually decoded, then release
        // the admission slot. This is where `onTokensWritten` activates the
        // PageTable's `last_page_len` accounting — without this call the page
        // table stays at zero tokens per request, and metrics are meaningless.
        if (self.page_budget_slot >= 0) {
            if (scheduler.admission) |adm| {
                const slot_u: u32 = @intCast(self.page_budget_slot);
                const tokens_u16: u16 = if (self.gen_count > std.math.maxInt(u16)) std.math.maxInt(u16) else @intCast(self.gen_count);
                adm.onTokensWritten(slot_u, tokens_u16) catch {};
                adm.release(slot_u);
            }
            self.page_budget_slot = -1;
        }
        // Release the prefix retention guard: TemplateCache can now
        // evict this backend residency snapshot if it is the LRU. Safe to call even when
        // no guard was taken (released defaults to true).
        if (self.prefix_retention_guard) |*g| g.release();
        if (self.sampler) |s| c.llama_sampler_free(s);
        // Emit response terminator:
        //   stream=true  → SSE usage event + [DONE] marker
        //   stream=false → a single JSON chat-completion object with full
        //                  content + usage block. Only path OpenAI-compat
        //                  blocking clients (openai-python without
        //                  stream=True) can parse correctly.
        // Final chance to pick up a partial tool_call (Qwen 2.5 often
        // emits `<tool_call>{...}` then EOS without the closing tag).
        // N档 2026-04-17.
        if (self.completion_status == .aborted_client) {
            _ = @atomicRmw(u64, &client_disconnects_total, .Add, 1, .monotonic);
        } else {
            if (self.stream_mode) {
                writeSseUsageEvent(&self.stream, .{
                    .prompt_tokens = self.prompt_tokens,
                    .completion_tokens = self.gen_count,
                    .cached_tokens = self.cached_tokens,
                }) catch {};
                writeSseDone(&self.stream) catch {};
            } else {
                writeChatCompletionResponse(&self.stream, self.chatCompletionResponse()) catch {};
            }
        }
        self.stream.close();
        self.active = false;
        self.sampler = null;
        self.backend_residency_id = -1;
        self.session_id = 0;
        self.response_len = 0;
        self.prompt_len = 0;
        self.user_id_len = 0;
        self.completion_status = .success;
    }
};

/// Serve-side request policy. The scheduler already knows how to pack decode
/// work; this object makes the host-side service rules explicit so operators
/// and readers can see which requests are admitted first, where prompt
/// residency happens, and how active continuations are ordered.
const RequestServicePolicy = struct {
    accept_slot_scan: SlotScan = .first_free,
    admission_slot_scan: SlotScan = .first_free,
    prefill_placement: PrefillPlacement = .scheduler_loop_chunked,
    decode_order: DecodeOrder = .active_connection_slot_order,
    prefer_incumbent_continuation: bool = true,

    const SlotScan = enum {
        first_free,

        fn asString(self: SlotScan) []const u8 {
            return switch (self) {
                .first_free => "first_free",
            };
        }
    };

    const PrefillPlacement = enum {
        scheduler_loop_chunked,

        fn asString(self: PrefillPlacement) []const u8 {
            return switch (self) {
                .scheduler_loop_chunked => "scheduler_loop_chunked",
            };
        }
    };

    const DecodeOrder = enum {
        active_connection_slot_order,

        fn asString(self: DecodeOrder) []const u8 {
            return switch (self) {
                .active_connection_slot_order => "active_connection_slot_order",
            };
        }
    };

    const ActiveConnSlotSelection = struct {
        conn: *ActiveConn,
        slot_idx: usize,
    };

    const DecodeFrontierWitness = struct {
        active_connections: u32,
        selected_sessions: u32,
        decode_order: DecodeOrder,
        prefer_incumbent_continuation: bool,
    };

    const DecodeFrontierSelection = struct {
        count: usize,
        witness: DecodeFrontierWitness,
    };

    fn defaults() RequestServicePolicy {
        return .{};
    }

    fn selectActiveConnSlot(
        self: RequestServicePolicy,
        conns: []ActiveConn,
        effective_concurrent: u32,
    ) ?ActiveConnSlotSelection {
        const search_end: usize = @min(@as(usize, effective_concurrent), conns.len);
        return switch (self.accept_slot_scan) {
            .first_free => blk: {
                for (conns[0..search_end], 0..) |*conn, i| {
                    if (!conn.active) break :blk .{ .conn = conn, .slot_idx = i };
                }
                break :blk null;
            },
        };
    }

    fn selectAdmissionSlot(
        self: RequestServicePolicy,
        admission: *scheduler_mod.PagedAdmission,
    ) ?u32 {
        return switch (self.admission_slot_scan) {
            .first_free => blk: {
                var scan_slot: u32 = 0;
                while (scan_slot < admission.cfg.max_requests) : (scan_slot += 1) {
                    if (admission.adapter.slot_to_seq[scan_slot] == -1) break :blk scan_slot;
                }
                break :blk null;
            },
        };
    }

    fn collectDecodeFrontier(
        self: RequestServicePolicy,
        conns: []ActiveConn,
        out_session_ids: []scheduler_mod.SessionId,
    ) DecodeFrontierSelection {
        var selected: usize = 0;
        var active_connections: u32 = 0;

        switch (self.decode_order) {
            .active_connection_slot_order => {
                for (conns) |*conn| {
                    if (!conn.active) continue;
                    active_connections += 1;
                    if (selected >= out_session_ids.len) continue;
                    out_session_ids[selected] = conn.session_id;
                    selected += 1;
                }
            },
        }

        return .{
            .count = selected,
            .witness = .{
                .active_connections = active_connections,
                .selected_sessions = @intCast(selected),
                .decode_order = self.decode_order,
                .prefer_incumbent_continuation = self.prefer_incumbent_continuation,
            },
        };
    }

    fn acceptSlotScanLabel(self: RequestServicePolicy) []const u8 {
        return self.accept_slot_scan.asString();
    }

    fn admissionSlotScanLabel(self: RequestServicePolicy) []const u8 {
        return self.admission_slot_scan.asString();
    }

    fn prefillPlacementLabel(self: RequestServicePolicy) []const u8 {
        return self.prefill_placement.asString();
    }

    fn decodeOrderLabel(self: RequestServicePolicy) []const u8 {
        return self.decode_order.asString();
    }
};

pub fn run(alloc: std.mem.Allocator, config: ServeConfig) !void {
    // Suppress llama.cpp logging
    const silent_log: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent_log, null);
    c.ggml_backend_load_all();

    const gpu_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.model_path,
        config.n_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("serve", config.flash_attn.label(), gpu_layers);

    // Clamp runtime cap to the comptime hard limit (F档, 2026-04-17).
    // effective_concurrent is the real session budget; MAX_CONCURRENT
    // still sizes stack arrays as the comptime ceiling.
    const effective_concurrent = resolvedMaxConcurrent(&config);
    const token_capacity = request_token_budget.ServeTokenCapacity.resolve(
        gpu_layers.n_ctx,
        config.session_capacity_tokens,
        config.request_total_limit_tokens,
    ) catch |err| {
        switch (err) {
            error.SessionCapacityExceedsEngineContext => {
                std.debug.print(
                    "[serve] invalid token contract: session_capacity_tokens ({?d}) must be <= n_ctx ({d})\n",
                    .{ config.session_capacity_tokens, gpu_layers.n_ctx },
                );
            },
            error.RequestTotalLimitExceedsSessionCapacity => {
                std.debug.print(
                    "[serve] invalid token contract: request_total_limit_tokens ({?d}) must be <= resolved session_capacity_tokens ({d})\n",
                    .{ config.request_total_limit_tokens, config.session_capacity_tokens orelse gpu_layers.n_ctx },
                );
            },
        }
        return err;
    };
    const ingress_capacity = request_ingress_budget.ChatIngressCapacity.resolve(
        config.max_http_body_bytes,
        config.max_request_messages,
    ) catch |err| {
        switch (err) {
            error.ChatHttpBodyLimitMustBePositive => {
                std.debug.print("[serve] invalid ingress contract: max_http_body_bytes must be > 0\n", .{});
            },
            error.ChatHttpBodyLimitExceedsHardCap => {
                std.debug.print(
                    "[serve] invalid ingress contract: max_http_body_bytes ({?d}) must be <= chat_http_body_hard_cap_bytes ({d})\n",
                    .{ config.max_http_body_bytes, request_ingress_budget.chat_http_body_hard_cap_bytes },
                );
            },
            error.ChatMessageLimitMustBePositive => {
                std.debug.print("[serve] invalid ingress contract: max_request_messages must be > 0\n", .{});
            },
            error.ChatMessageLimitExceedsHardCap => {
                std.debug.print(
                    "[serve] invalid ingress contract: max_request_messages ({?d}) must be <= chat_request_message_hard_cap ({d})\n",
                    .{ config.max_request_messages, request_ingress_budget.chat_request_message_hard_cap },
                );
            },
        }
        return err;
    };
    const page_budget_capacity = resolvePageBudgetContract(
        token_capacity.engine_context_tokens,
        &config,
    );
    const template_capacity = template_budget.ServeTemplateCapacity.resolve(
        config.max_template_render_bytes,
        config.max_template_tokens,
        config.min_prefix_register_tokens,
    ) catch |err| {
        switch (err) {
            error.TemplateScratchBytesMustBePositive => {
                std.debug.print("[serve] invalid template contract: max_template_render_bytes must be > 0\n", .{});
            },
            error.PrefixCacheTokensPerTemplateMustBePositive => {
                std.debug.print("[serve] invalid template contract: max_template_tokens must be > 0\n", .{});
            },
            error.PrefixRegisterThresholdMustBePositive => {
                std.debug.print("[serve] invalid template contract: min_prefix_register_tokens must be > 0\n", .{});
            },
        }
        return err;
    };
    const scheduler_capacity = scheduler_budget.ServeSchedulerBudget.resolve(
        token_capacity.session_capacity_tokens,
        config.prefill_chunk_tokens,
        config.kv_defrag_trigger_ratio,
    ) catch |err| {
        switch (err) {
            error.PrefillChunkTokensMustBePositive => {
                std.debug.print("[serve] invalid scheduler budget: prefill_chunk_tokens must be > 0\n", .{});
            },
            error.PrefillChunkTokensExceedsSessionCapacity => {
                std.debug.print(
                    "[serve] invalid scheduler budget: prefill_chunk_tokens ({?d}) must be <= resolved session_capacity_tokens ({d})\n",
                    .{ config.prefill_chunk_tokens, token_capacity.session_capacity_tokens },
                );
            },
            error.KvDefragTriggerRatioMustBeFinite => {
                std.debug.print("[serve] invalid scheduler budget: kv_defrag_trigger_ratio must be finite\n", .{});
            },
            error.KvDefragTriggerRatioMustBePositive => {
                std.debug.print("[serve] invalid scheduler budget: kv_defrag_trigger_ratio must be > 0\n", .{});
            },
            error.KvDefragTriggerRatioExceedsOne => {
                std.debug.print("[serve] invalid scheduler budget: kv_defrag_trigger_ratio must be <= 1\n", .{});
            },
        }
        return err;
    };
    const service_policy = RequestServicePolicy.defaults();

    // Reserve extra seq slots for template cache if prefix caching is enabled
    const extra_seq: u32 = if (config.prefix_cache) template_cache_mod.MAX_TEMPLATES else 0;

    // Wave mfa-rmsnorm-wiring: if enabled, install the envelope-gated MFA
    // RMSNorm substitute. On init failure we print a diagnostic and
    // continue with ggml's native RMSNorm — service must not abort just
    // because the MFA lane is unavailable (e.g. Metal unsupported in a
    // sandbox). Default config.use_mfa_rmsnorm=false means the cb_eval
    // pointer stays null and llama.cpp never invokes our callback; zero
    // per-token cost.
    var gated_zc: ?*validator_zc_gated_mod.ValidatorZCGated = null;
    var rmsnorm_cb_eval: c.ggml_backend_sched_eval_callback = null;
    var rmsnorm_cb_user_data: ?*anyopaque = null;
    if (config.use_mfa_rmsnorm) {
        var cfg = validator_zc_gated_mod.default_unpatched_envelope;
        if (config.mfa_rmsnorm_max_abs_input) |m| {
            cfg.max_abs_input = m;
        }
        if (validator_zc_gated_mod.ValidatorZCGated.init(alloc, cfg, 128 * 1024)) |g_inst| {
            if (alloc.create(validator_zc_gated_mod.ValidatorZCGated)) |hp| {
                hp.* = g_inst;
                gated_zc = hp;
                rmsnorm_cb_eval = validator_zc_gated_mod.cbEvalGated;
                rmsnorm_cb_user_data = @ptrCast(hp);
                std.debug.print(
                    "[serve] use_mfa_rmsnorm=on → envelope-gated MFA RMSNorm substitute active (envelope.max_abs={d}, stride_samples={d})\n",
                    .{ cfg.max_abs_input, cfg.stride_samples },
                );
            } else |alloc_err| {
                std.debug.print(
                    "[serve] use_mfa_rmsnorm=on but heap alloc failed ({s}); falling back to ggml\n",
                    .{@errorName(alloc_err)},
                );
                var drop = g_inst;
                drop.deinit();
            }
        } else |err| {
            std.debug.print(
                "[serve] use_mfa_rmsnorm=on requested but ValidatorZCGated.init failed ({s}); falling back to ggml\n",
                .{@errorName(err)},
            );
        }
    }
    defer if (gated_zc) |g| {
        const FLW = struct {
            handle: std.fs.File,
            pub fn print(w: @This(), comptime fmt: []const u8, args: anytype) !void {
                var buf: [512]u8 = undefined;
                const s = try std.fmt.bufPrint(&buf, fmt, args);
                _ = try w.handle.write(s);
            }
        };
        const stdout_handle = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
        validator_zc_gated_mod.printReport(g, FLW{ .handle = stdout_handle }) catch {};
        g.deinit();
        alloc.destroy(g);
    };

    var eng = try engine_mod.Engine.init(alloc, .{
        .model_path = config.model_path,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = effective_concurrent + 1 + extra_seq,
        .flash_attn = config.flash_attn,
        .defrag_thold = scheduler_capacity.kv_defrag_trigger_ratio,
        .cb_eval = rmsnorm_cb_eval,
        .cb_eval_user_data = rmsnorm_cb_user_data,
    });
    defer eng.deinit();

    // Shared-batch capacity must hold all decode frontier tokens plus at
    // least one full prefill chunk, else mixed packing degenerates to the
    // pure-decode case at high c (u1_mixed_batch_research_2026_04_19.md §5).
    // Upper clamp matches llama.cpp's n_batch = n_ctx ceiling.
    const mixed_batch_tokens: u32 = @min(
        effective_concurrent + scheduler_capacity.prefill_chunk_tokens,
        gpu_layers.n_ctx,
    );
    var scheduler = try scheduler_mod.Scheduler.init(alloc, &eng, .{
        .max_sessions = effective_concurrent,
        // Bump resident to include template cache reservation so sessions
        // still have room beyond the pinned template slots.
        .max_resident = effective_concurrent + extra_seq,
        .max_tokens_per_session = token_capacity.session_capacity_tokens,
        .max_batch_tokens = mixed_batch_tokens,
        .prefill_chunk_size = scheduler_capacity.prefill_chunk_tokens,
        // Reserve seq_ids 0..MAX_TEMPLATES-1 for template cache slots so
        // session allocation skips them. Fixes the collision that caused
        // "Prefill failed" on the second request when auto-register is on.
        .reserved_seqs = extra_seq,
    });
    defer scheduler.deinit();

    // Opt-in page-budget admission gate. The policy is enforced in the HTTP
    // request handler; this block just installs the PagedAdmission struct on
    // the scheduler and prints a one-line startup banner. Default
    // ServeConfig.admission_policy = .none leaves the legacy behaviour.
    if (config.admission_policy == .page_budget) {
        try scheduler.setAdmissionPolicy(.{
            .num_pages = page_budget_capacity.pool_pages,
            .page_size = page_budget_capacity.page_size_tokens,
            .max_requests = page_budget_capacity.max_requests,
            .max_pages_per_request = page_budget_capacity.max_pages_per_request,
        });
        std.debug.print(
            "[serve] page-budget contract: headroom_requests={d}, page_size_tokens={d}, max_inflight_requests={d}, max_requests={d}, max_pages_per_request={d}, pool_pages={d}, pool_tokens={d}\n",
            .{
                page_budget_capacity.headroom_requests,
                page_budget_capacity.page_size_tokens,
                page_budget_capacity.max_inflight_requests,
                page_budget_capacity.max_requests,
                page_budget_capacity.max_pages_per_request,
                page_budget_capacity.pool_pages,
                page_budget_capacity.poolTokens(),
            },
        );
    }

    // Warmup: pre-load all weights to GPU
    if (config.warmup) {
        std.debug.print("[warmup] Pre-loading weights to GPU...\n", .{});
        c.llama_set_warmup(eng.ctx, true);
        var warmup_batch = c.llama_batch_init(1, 0, 1);
        defer c.llama_batch_free(warmup_batch);
        warmup_batch.n_tokens = 1;
        warmup_batch.token[0] = 0;
        warmup_batch.pos[0] = 0;
        warmup_batch.n_seq_id[0] = 1;
        warmup_batch.seq_id[0][0] = 0;
        warmup_batch.logits[0] = 0;
        _ = c.llama_decode(eng.ctx, warmup_batch);
        c.llama_set_warmup(eng.ctx, false);
        _ = c.llama_memory_seq_rm(c.llama_get_memory(eng.ctx), 0, -1, -1);
        std.debug.print("[warmup] Done\n", .{});
    }

    // LoRA adapter (optional, supports hot-reload)
    var lora_adapter: ?*c.llama_adapter_lora = null;
    var lora_mtime: i128 = 0;
    if (config.lora_path) |lp| {
        lora_adapter = c.llama_adapter_lora_init(eng.model, lp);
        if (lora_adapter) |adapter| {
            var adapters_arr = [_]*c.llama_adapter_lora{adapter};
            var scales = [_]f32{config.lora_scale};
            _ = c.llama_set_adapters_lora(eng.ctx, @ptrCast(&adapters_arr), 1, &scales);
            std.debug.print("[serve] LoRA adapter loaded: scale={d:.2}\n", .{config.lora_scale});
            // Record initial mtime
            const path_slice = std.mem.sliceTo(lp, 0);
            if (std.fs.cwd().statFile(path_slice)) |stat| {
                lora_mtime = stat.mtime;
            } else |_| {}
        } else {
            std.debug.print("[serve] WARNING: failed to load LoRA adapter\n", .{});
        }
    }
    defer if (lora_adapter) |adapter| c.llama_adapter_lora_free(adapter);

    // Response log path
    const log_path: ?[]const u8 = config.log_path;
    const model_path_slice = std.mem.sliceTo(config.model_path, 0);

    var chat_tmpl = try engine_mod.ChatTemplate.init(alloc, eng.model, template_capacity.chat_template_scratch_bytes);
    defer chat_tmpl.deinit(alloc);

    var request_spine_runtime = try serve_request_spine.Runtime.init(alloc, .{
        .model_path = model_path_slice,
        .n_ctx = config.n_ctx,
    });
    defer request_spine_runtime.deinit();

    var live_consumer = runtime_consumers.LlamaCppConsumer.initWithTruth(
        serveConsumerLaunchExec,
        .ordinary_live,
        "Serve prefill launch via scheduler + llama.cpp consumer handoff",
    );
    var consumer_registry = dispatch_consumer.ConsumerRegistry.init(alloc);
    defer consumer_registry.deinit();
    try consumer_registry.register(live_consumer.consumer());

    // Template cache for prefix sharing (optional). Init whenever
    // prefix_cache is on — even without a --system prompt, we still
    // want runtime auto-register of request prefixes (the Phase 5
    // RAG cache pattern). Previously this block was gated on
    // system_prompt != null which blocked dynamic registration.
    // Prefix retention ledger — real refcount backing for the
    // `effective_prompt = prompt_tokens - matched_prefix` discount.
    // Lives for the duration of the server; TemplateCache consults it
    // before evicting an LRU template_seq. Discharges
    // prefix_refcount_phantom (M2, 2026-04-18).
    var retention_ledger = scheduler_mod.prefix_retention.RetainLedger.init(alloc);
    defer retention_ledger.deinit();

    var tmpl_cache: ?template_cache_mod.TemplateCache = null;
    if (config.prefix_cache) {
        tmpl_cache = template_cache_mod.TemplateCache.init(
            alloc,
            &eng,
            config.prefix_cache_root,
            template_capacity.prefix_cache_tokens_per_template,
        ) catch |err| {
            std.debug.print(
                "[prefix-cache] init failed root={s} max_template_tokens={d}: {}\n",
                .{ config.prefix_cache_root, template_capacity.prefix_cache_tokens_per_template, err },
            );
            return err;
        };
        tmpl_cache.?.retention = &retention_ledger;
        if (config.system_prompt != null) {
            // Register the system prompt template
            const sys_msg = [_]engine_mod.chat_template.ChatMessage{
                .{ .role = .system, .content = config.system_prompt.? },
            };
            const sys_formatted = chat_tmpl.apply(&sys_msg, false) catch |err| blk: {
                switch (err) {
                    error.ScratchTooSmall => {
                        const required = chat_tmpl.probeRequiredScratchBytes(alloc, &sys_msg, false) catch 0;
                        if (required > 0) {
                            std.debug.print(
                                "[prefix-cache] Failed to format system prompt: scratch too small (available {d} bytes, required {d} bytes)\n",
                                .{ chat_tmpl.scratch.len, required },
                            );
                        } else {
                            std.debug.print(
                                "[prefix-cache] Failed to format system prompt: scratch too small (available {d} bytes)\n",
                                .{chat_tmpl.scratch.len},
                            );
                        }
                    },
                    else => std.debug.print("[prefix-cache] Failed to format system prompt: {}\n", .{err}),
                }
                break :blk null;
            };
            if (sys_formatted) |formatted| {
                const sys_tok_buf = alloc.alloc(c.llama_token, template_capacity.prefix_cache_tokens_per_template) catch |err| {
                    std.debug.print(
                        "[prefix-cache] Failed to allocate system prompt token buffer ({d} tokens): {}\n",
                        .{ template_capacity.prefix_cache_tokens_per_template, err },
                    );
                    return err;
                };
                defer alloc.free(sys_tok_buf);
                const sys_tokens = eng.tokenizeInto(formatted, sys_tok_buf, false) catch |err| blk: {
                    std.debug.print("[prefix-cache] Failed to tokenize system prompt: {}\n", .{err});
                    break :blk null;
                };
                if (sys_tokens) |toks| {
                    _ = tmpl_cache.?.register(toks) catch |err| blk: {
                        std.debug.print("[prefix-cache] Failed to register template: {}\n", .{err});
                        break :blk {};
                    };
                    std.debug.print("[prefix-cache] Registered system prompt ({d} tokens)\n", .{toks.len});
                }
            }
        }
    }
    defer if (tmpl_cache) |*tc| tc.deinit(alloc);

    listener_bootstrap.prepareForServe();
    const bind = listener_bootstrap.defaultBindHost(config.bind_host, config.bind_all);
    var listener = try listener_bootstrap.bootstrap(.{
        .label = "serve",
        .bind_host = bind,
        .port = config.port,
        .kernel_backlog = config.listen_backlog,
        .listen_fd = config.listen_fd,
        .reuse_address = config.reuse_address,
        .reuse_port = config.reuse_port,
    });
    defer listener.deinit();

    std.debug.print("\n=== zigllm serve on http://{s} ===\n", .{listener.displayAddress()});
    std.debug.print("Model: {s}\n", .{config.model_path});
    std.debug.print(
        "[serve-spine] logical_program_id={s} identity={s}\n",
        .{
            request_spine_runtime.logical_program_id,
            request_spine_runtime.identity_truth.asString(),
        },
    );
    std.debug.print("Max concurrent: {d} (comptime ceiling {d})\n", .{ effective_concurrent, MAX_CONCURRENT });
    std.debug.print(
        "Token contract: engine_ctx={d}, session_capacity={d}, request_total_limit={d}\n",
        .{
            token_capacity.engine_context_tokens,
            token_capacity.session_capacity_tokens,
            token_capacity.request_total_limit_tokens,
        },
    );
    std.debug.print(
        "Ingress contract: max_http_body_bytes={d}, max_request_messages={d}\n",
        .{
            ingress_capacity.max_http_body_bytes,
            ingress_capacity.max_request_messages,
        },
    );
    std.debug.print(
        "Template contract: render_scratch_bytes={d}, prefix_cache_tokens_per_template={d}, min_prefix_register_tokens={d}\n",
        .{
            template_capacity.chat_template_scratch_bytes,
            template_capacity.prefix_cache_tokens_per_template,
            template_capacity.min_prefix_register_tokens,
        },
    );
    std.debug.print(
        "Scheduler budget: prefill_chunk_tokens={d}, kv_defrag_trigger_ratio={d:.3}\n",
        .{ scheduler_capacity.prefill_chunk_tokens, scheduler_capacity.kv_defrag_trigger_ratio },
    );
    std.debug.print(
        "Service policy: accept_slot_scan={s}, admission_slot_scan={s}, prefill_placement={s}, decode_order={s}, incumbent_continuation_bias={}\n",
        .{
            service_policy.acceptSlotScanLabel(),
            service_policy.admissionSlotScanLabel(),
            service_policy.prefillPlacementLabel(),
            service_policy.decodeOrderLabel(),
            service_policy.prefer_incumbent_continuation,
        },
    );
    printListenerBanner(&listener);
    if (config.prefix_cache) {
        if (tmpl_cache != null) {
            std.debug.print("Prefix cache: enabled\n", .{});
            std.debug.print(
                "Prefix cache root: {s}, max template tokens: {d}, min register tokens: {d}\n",
                .{ config.prefix_cache_root, template_capacity.prefix_cache_tokens_per_template, template_capacity.min_prefix_register_tokens },
            );
        } else {
            std.debug.print("Prefix cache: requested but inactive (failed to initialize)\n", .{});
            std.debug.print(
                "Prefix cache root: {s}, max template tokens: {d}, min register tokens: {d}\n",
                .{ config.prefix_cache_root, template_capacity.prefix_cache_tokens_per_template, template_capacity.min_prefix_register_tokens },
            );
        }
    }
    if (config.warmup) std.debug.print("Warmup: completed\n", .{});
    std.debug.print(
        "Try: curl -N http://{s}/v1/chat/completions -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"stream\":true}}'\n\n",
        .{listener.displayAddress()},
    );

    var conns: [MAX_CONCURRENT]ActiveConn = undefined;
    for (&conns) |*conn| conn.* = .{ .stream = undefined };
    var drain = listener_bootstrap.DrainController{ .timeout_ms = config.graceful_shutdown_timeout_ms };
    var shutdown_announced = false;
    var next_prefill_slot: usize = 0;

    // Wave 6.C5 — Arrow pipeline bootstrap state. Lives for the life
    // of this `serve` process. Always constructed (cheap — no file
    // open until first enabled request), but only active when
    // `config.use_arrow_pipeline == true`. When disabled the
    // EvidenceSink is never opened and runViaLease is a pass-through.
    var pipeline_state = bootstrap.PipelineState.init(alloc, .{
        .enabled = config.use_arrow_pipeline,
        .evidence_path = config.evidence_archive_path,
        .evidence_enabled = config.evidence_enabled,
        .use_chat_lifecycle = config.use_chat_lifecycle,
    });
    defer pipeline_state.deinit();
    std.debug.print(
        "Observability flags: use_arrow_pipeline={any} evidence_enabled={any} use_chat_lifecycle={any} use_grammar_cache={any}\n",
        .{
            config.use_arrow_pipeline,
            config.evidence_enabled,
            config.use_chat_lifecycle,
            config.use_grammar_cache,
        },
    );
    if (config.use_arrow_pipeline) {
        std.debug.print(
            "Arrow pipeline: ENABLED · evidence_archive={s}\n",
            .{config.evidence_archive_path},
        );
    } else {
        std.debug.print(
            "Arrow pipeline: disabled (flag `use_arrow_pipeline=false`; plan §6.4 default)\n",
            .{},
        );
    }

    // Main event loop
    while (true) {
        // Decode-probe P0 — loop_iter. See
        // docs/decode_probe_plan_research_2026_04_19.md §3.3.
        const t_iter_start = decode_probe_mod.now();
        var iter_did_work = false;
        if (drain.observe() and !shutdown_announced) {
            shutdown_announced = true;
            listener.close();
            std.debug.print(
                "[serve] shutdown requested; listener closed, draining active requests for up to {d} ms\n",
                .{config.graceful_shutdown_timeout_ms},
            );
        }

        // 1. Try to accept new connections (non-blocking)
        var has_conn = false;
        var accepted_stream: std.net.Stream = undefined;
        if (listener.listening_open and !drain.active()) {
            if (listener.server.accept()) |accepted| {
                has_conn = true;
                accepted_stream = accepted.stream;
            } else |err| switch (err) {
                error.WouldBlock => {},
                else => std.debug.print("[serve] accept failed: {s}\n", .{@errorName(err)}),
            }
        }

        if (has_conn) {
            const accepted = &accepted_stream;
            // Cap admission at effective_concurrent so the HTTP layer emits a
            // stable backpressure signal before the scheduler hits a deeper
            // "create session failed" path.
            if (service_policy.selectActiveConnSlot(conns[0..], effective_concurrent)) |selection| {
                // Try to set up this connection. The Wave 6.C5 flag
                // `use_arrow_pipeline` chooses between the unchanged
                // imperative path and the arrow-jacket wrapper; the
                // jacket's inner call is byte-identical to the
                // imperative one, so `SetupOutcome` semantics are
                // preserved either way (parity gate: see
                // `zig build test-serve-parity`).
                const tmpl_cache_ptr: ?*template_cache_mod.TemplateCache = if (tmpl_cache) |*tc| tc else null;
                const setup_ok = if (config.use_arrow_pipeline)
                    setupConnectionArrow(
                        &pipeline_state,
                        selection.conn,
                        accepted,
                        &eng,
                        &scheduler,
                        tmpl_cache_ptr,
                        &chat_tmpl,
                        selection.slot_idx,
                        config.system_prompt,
                        &config,
                        ingress_capacity,
                        template_capacity,
                        page_budget_capacity,
                        service_policy,
                        token_capacity,
                        alloc,
                        &consumer_registry,
                        &request_spine_runtime,
                    )
                else
                    setupConnection(
                        selection.conn,
                        accepted,
                        &eng,
                        &scheduler,
                        tmpl_cache_ptr,
                        &chat_tmpl,
                        selection.slot_idx,
                        config.system_prompt,
                        &config,
                        ingress_capacity,
                        template_capacity,
                        page_budget_capacity,
                        service_policy,
                        token_capacity,
                        alloc,
                        &consumer_registry,
                        &request_spine_runtime,
                        &pipeline_state,
                    );
                switch (setup_ok) {
                    .streaming => {}, // slot is active; main decode loop owns it
                    .handled_closed => {}, // success handler wrote + closed
                    .error_written => {}, // error handler wrote specific body + closed
                    .failure => |failure| handleServeIngressFailure(accepted, failure),
                }
            } else {
                // No free slot
                // 503 with Retry-After tells OpenAI-compatible clients to
                // back off. Self-audit #5 (2026-04-17) established that
                // racing requests during EOS cleanup are benign and
                // resolvable by a short retry — most slots free within
                // one event-loop iteration (~1ms) after prior requests
                // hit EOS. Retry-After: 1 is a conservative hint.
                handleServeIngressFailure(accepted, .no_free_slot);
            }
        }

        // 2. Count active generating connections
        var n_active: u32 = 0;
        for (&conns) |*conn| {
            if (conn.active) n_active += 1;
        }

        if (n_active == 0) {
            if (drain.active()) {
                std.debug.print("[serve] graceful drain complete\n", .{});
                break;
            }
            // No active connections — sleep briefly to avoid busy-waiting
            std.Thread.sleep(1_000_000); // 1 ms
            // LoRA hot-reload check (only when idle, ~1Hz)
            if (config.lora_path) |lp| {
                checkLoraReload(&eng, lp, config.lora_scale, &lora_mtime, &lora_adapter);
            }
            continue;
        }

        if (drain.expired()) {
            std.debug.print(
                "[serve] graceful timeout reached; closing {d} active connection(s)\n",
                .{n_active},
            );
            for (&conns) |*conn| {
                if (conn.active) conn.cleanup(&scheduler, &eng, config.model_path, log_path);
            }
            break;
        }

        // 3. Batch one generation step for all active connections
        // Decode-probe P1 — collect_frontier.
        var session_ids: [MAX_CONCURRENT]scheduler_mod.SessionId = undefined;
        const t_collect_start = decode_probe_mod.now();
        const decode_frontier = service_policy.collectDecodeFrontier(&conns, session_ids[0..]);
        decode_probe_state.collect_frontier.record(decode_probe_mod.now() - t_collect_start);
        const n_sessions = decode_frontier.count;

        // Mixed-batch prefill candidates. Gated on
        // `countState(.processing_prompt) > 0` so steady-state decode loops
        // skip the linear conn scan — same gate as the legacy
        // `advanceOneProcessingPromptChunk` fallback below.
        var prefill_ids: [MAX_CONCURRENT]scheduler_mod.SessionId = undefined;
        const n_prefill: usize = if (scheduler.pool.countState(.processing_prompt) > 0)
            collectPrefillCandidates(&conns, &next_prefill_slot, &scheduler, prefill_ids[0..])
        else
            0;

        if (n_sessions > 0 or n_prefill > 0) {
            iter_did_work = true;
            const batch = scheduler.runDecodePrefillBatch(
                session_ids[0..n_sessions],
                prefill_ids[0..n_prefill],
            ) catch {
                // Decode failed — close all active connections
                for (&conns) |*conn| {
                    if (conn.active) conn.cleanup(&scheduler, &eng, config.model_path, log_path);
                }
                continue;
            };

            _ = @atomicRmw(u64, &decode_batch_steps_total, .Add, 1, .monotonic);
            // Decode-probe P2 — llama_decode CPU wall ns (from scheduler
            // witness). On Metal this is submit+return time; the GPU
            // barrier lands in the next sampler call. §3.3 / §6 of the
            // research doc.
            if (batch.witness.llama_decode_ns > 0) {
                _ = decode_probe_state.llama_decode.ns_total
                    .fetchAdd(batch.witness.llama_decode_ns, .monotonic);
                _ = decode_probe_state.llama_decode.calls.fetchAdd(1, .monotonic);
            }
            _ = @atomicRmw(
                u64,
                &decode_batch_packed_sessions_total,
                .Add,
                batch.witness.packed_sessions,
                .monotonic,
            );
            _ = @atomicRmw(
                u64,
                &decode_batch_skipped_not_ready_total,
                .Add,
                batch.witness.skipped_not_decode_ready,
                .monotonic,
            );
            if (batch.witness.batch_truncated) {
                _ = @atomicRmw(u64, &decode_batch_truncations_total, .Add, 1, .monotonic);
                std.debug.print(
                    "[serve-policy] decode frontier truncated decode_order={s} active_connections={d} selected_sessions={d} packed_sessions={d} incumbent_continuation_bias={} stop_reason={s}\n",
                    .{
                        decode_frontier.witness.decode_order.asString(),
                        decode_frontier.witness.active_connections,
                        decode_frontier.witness.selected_sessions,
                        batch.witness.packed_sessions,
                        decode_frontier.witness.prefer_incumbent_continuation,
                        @tagName(batch.witness.stop_reason),
                    },
                );
                switch (batch.witness.stop_reason) {
                    .batch_token_capacity => {
                        _ = @atomicRmw(
                            u64,
                            &decode_batch_token_capacity_stops_total,
                            .Add,
                            1,
                            .monotonic,
                        );
                    },
                    .batch_entry_capacity => {
                        _ = @atomicRmw(
                            u64,
                            &decode_batch_entry_capacity_stops_total,
                            .Add,
                            1,
                            .monotonic,
                        );
                    },
                    .none => {},
                }
            }

            // 4. Sample next token for each connection and emit SSE
            for (batch.entries) |entry| {
                const conn_idx = findConnBySessionId(&conns, entry.session.id) orelse continue;
                const conn = &conns[conn_idx];
                // Mixed batch: prefill-chunk entries advance prompt residency
                // in-place (no further llama_decode). The solo
                // `advanceOneProcessingPromptChunk` fallback below still fires
                // when the mixed path couldn't pack the prompt into this
                // iteration's batch.
                if (entry.kind == .prefill_chunk) {
                    finalizeMixedPrefillEntry(
                        conn,
                        entry,
                        &scheduler,
                        &eng,
                        if (tmpl_cache) |*tc| tc else null,
                        config.model_path,
                        log_path,
                    );
                    continue;
                }
                conn.gen_count += 1;

                // Sample using per-connection sampler.
                // Decode-probe P3 — sample_then_read wraps the ENTIRE
                // sample+detokenize span because on Metal the first
                // logits read (sampler_sample) blocks on the GPU
                // barrier, so the sampler ns_total alone is
                // mis-attributed "GPU wait → sampler CPU". Keeping
                // sample_then_read as a separate figure makes the
                // GPU/CPU decomposition recoverable (research §6).
                const t_sample_then_read_start = decode_probe_mod.now();
                const sample_started_ns = std.time.nanoTimestamp();
                // Phase 2 (sampler_optimization_research_2026_04_19):
                // sampler_sample bracket duplicates the classic
                // post_decode_sample_ns bracket but routes through the
                // decode_probe struct, giving /metrics/decode_probe a
                // stable contract. Both brackets measure the same wall
                // span (GPU barrier + CPU sampler chain); the research
                // doc §2 notes this figure is dominated by the Metal
                // barrier on the first logits read.
                const next_tok = c.llama_sampler_sample(conn.sampler.?, eng.ctx, entry.logit_index);
                const sample_elapsed_ns: u64 = @intCast(@max(std.time.nanoTimestamp() - sample_started_ns, 0));
                _ = @atomicRmw(u64, &post_decode_sample_calls_total, .Add, 1, .monotonic);
                _ = @atomicRmw(u64, &post_decode_sample_ns_total, .Add, sample_elapsed_ns, .monotonic);
                decode_probe_state.sampler_sample.record(@intCast(sample_elapsed_ns));

                // Emit the CURRENT pending token as SSE
                var piece_buf: [256]u8 = undefined;
                const current_tok = entry.session.pending_token;
                const detok_started_ns = std.time.nanoTimestamp();
                const n = c.llama_token_to_piece(eng.vocab, current_tok, &piece_buf, @intCast(piece_buf.len), 0, true);
                const detok_elapsed_ns: u64 = @intCast(@max(std.time.nanoTimestamp() - detok_started_ns, 0));
                _ = @atomicRmw(u64, &post_decode_detokenize_calls_total, .Add, 1, .monotonic);
                _ = @atomicRmw(u64, &post_decode_detokenize_ns_total, .Add, detok_elapsed_ns, .monotonic);
                decode_probe_state.sample_then_read.record(decode_probe_mod.now() - t_sample_then_read_start);
                decode_probe_state.bumpTokensEmitted();
                if (n > 0) {
                    const text = piece_buf[0..@intCast(n)];
                    // Accumulate response text for logging.
                    // Decode-probe P5 — append_response.
                    const t_append_start = decode_probe_mod.now();
                    conn.appendResponse(text);
                    decode_probe_state.append_response.record(decode_probe_mod.now() - t_append_start);
                    // Decode-probe P6 — tool_buf.feed.
                    const t_tool_start = decode_probe_mod.now();
                    const tool_detected = conn.tool_buf.feed(text);
                    decode_probe_state.tool_buf_feed.record(decode_probe_mod.now() - t_tool_start);
                    if (tool_detected) |tc| {
                        // Capture into ActiveConn; cleanup() emits the
                        // OpenAI `tool_calls[]` shape. N档 2026-04-17.
                        conn.captureToolCall(tc);
                        // Keep legacy SSE event for backwards compat.
                        if (conn.stream_mode) {
                            writeSseToolCallEvent(&conn.stream, tc) catch {
                                conn.completion_status = .aborted_client;
                            };
                        }
                        conn.cleanup(&scheduler, &eng, config.model_path, log_path);
                        continue;
                    }
                    if (!conn.tool_buf.isInToolCall() and !conn.tool_buf.isPartialMarker()) {
                        if (conn.stream_mode) {
                            // Decode-probe P7 — sse_write.
                            const t_sse_start = decode_probe_mod.now();
                            const sse_result = writeSseToken(&conn.stream, eng.vocab, current_tok, &piece_buf);
                            decode_probe_state.sse_write.record(decode_probe_mod.now() - t_sse_start);
                            sse_result catch {
                                // Client disconnected
                                conn.completion_status = .aborted_client;
                                conn.cleanup(&scheduler, &eng, config.model_path, log_path);
                                continue;
                            };
                        }
                        // Non-streaming: text was already appended to
                        // response_buf above. cleanup() emits one JSON body
                        // at end of generation.
                    }
                }

                // Check for EOS or max tokens
                if (c.llama_vocab_is_eog(eng.vocab, next_tok) or conn.gen_count >= conn.max_tokens) {
                    conn.cleanup(&scheduler, &eng, config.model_path, log_path);
                    continue;
                }

                // Decode-probe P8 — commit_frontier.
                const t_commit_start = decode_probe_mod.now();
                const commit_result = scheduler.commitCurrentFrontierAndQueueNext(entry.session.id, next_tok);
                decode_probe_state.commit_frontier.record(decode_probe_mod.now() - t_commit_start);
                commit_result catch {
                    conn.cleanup(&scheduler, &eng, config.model_path, log_path);
                    continue;
                };
            }
        }

        if (service_policy.prefill_placement == .scheduler_loop_chunked) {
            const tmpl_cache_ptr: ?*template_cache_mod.TemplateCache = if (tmpl_cache) |*tc| tc else null;
            // Decode-probe P9 — prefill_chunk.
            //
            // 2026-04-19 optimization: gate on `scheduler.pool.countState(.processing_prompt) > 0`
            // before entering `advanceOneProcessingPromptChunk`. Agent C measured
            // 0.48 ms/decode-token wasted here when zero sessions were in
            // processing_prompt (the inner function scanned all conns +
            // session() hash lookup per conn despite no work). `countState`
            // is a linear enum scan over the session pool (~50 ns at
            // MAX_CONCURRENT=16) — cheaper than the full advance pass.
            //
            // Predicted gain (Agent C): ~+12 tok/s single-req decode.
            // Parity preserved: the gated call is a pure optimization; when
            // count > 0 the original code path fires verbatim.
            const t_prefill_start = decode_probe_mod.now();
            if (scheduler.pool.countState(.processing_prompt) > 0) {
                advanceOneProcessingPromptChunk(
                    &conns,
                    &next_prefill_slot,
                    &scheduler,
                    &eng,
                    tmpl_cache_ptr,
                    config.model_path,
                    log_path,
                );
            }
            decode_probe_state.prefill_chunk.record(decode_probe_mod.now() - t_prefill_start);
        }

        // Decode-probe P0 close — loop_iter + loop_iter_work.
        const iter_delta_ns = decode_probe_mod.now() - t_iter_start;
        decode_probe_state.loop_iter.record(iter_delta_ns);
        if (iter_did_work) decode_probe_state.loop_iter_work.record(iter_delta_ns);
    }
}

/// Set up a new connection: read HTTP request, parse, tokenize, prefill, send SSE headers.
/// Returns true on success.
/// Outcome of a connection attempt. Coproduct-complete enumeration of
/// caller decisions. See docs/ARCHITECTURAL_MANIFESTO.md axis B.
///
///   .streaming      — ActiveConn is now active; slot kept.
///   .handled_closed — SUCCESS handler (/v1/models, /metrics/*, /mcp)
///                     wrote its response + closed. Caller is silent.
///   .error_written  — FAILURE handler wrote a specific HTTP error body
///                     (400/500/etc) for its specific reason, and closed
///                     the stream. Caller MUST NOT double-write (the
///                     earlier bool signature led to 503-on-top-of-400
///                     response corruption + BADF panic on Darwin).
///   .failure        — setup could not proceed and no error body was
///                     written yet; caller transports the typed ingress
///                     failure and closes the stream.
///
/// Adding a new handler that writes its own error body? Return
/// .error_written after closing the stream — do NOT return
/// .failure.
const SetupOutcome = union(enum) {
    streaming,
    handled_closed,
    error_written,
    failure: ServeIngressFailure,
};

const ServeIngressRoute = enum {
    models,
    mcp,
    metrics_paged_kv_state,
    metrics_batch_state,
    metrics_grammar_cache,
    metrics_serve_summary,
    metrics_prom,
    /// Wave 6.C5 — RequestLease state snapshot (NDJSON sink + wrap
    /// + RequestLease counters). Surfaces the bootstrap.PipelineState
    /// so ops can see how many requests are in-flight, how many have
    /// been discharged/aborted, and how many NDJSON evidence lines
    /// have been written — without needing to tail the NDJSON file.
    metrics_request_lease_state,
    /// Decode-probe plan 2026-04-19 — per-stage ns for the serve decode
    /// hot path. Implementation: `handleDecodeProbeMetrics` +
    /// `decode_probe.zig`. Reports `llama_decode`, `sample_then_read`,
    /// `sse_write`, `append_response`, `tool_buf_feed`, `commit_frontier`,
    /// `collect_frontier`, `prefill_chunk`, `loop_iter` / `loop_iter_work`.
    metrics_decode_probe,
    chat_completions,
    unknown,

    fn classify(first_line: []const u8) ServeIngressRoute {
        if (std.mem.indexOf(u8, first_line, "/v1/models") != null) return .models;
        if (std.mem.indexOf(u8, first_line, "/mcp") != null) return .mcp;
        if (std.mem.indexOf(u8, first_line, "/metrics/paged_kv_state") != null) return .metrics_paged_kv_state;
        if (std.mem.indexOf(u8, first_line, "/metrics/batch_state") != null) return .metrics_batch_state;
        if (std.mem.indexOf(u8, first_line, "/metrics/grammar_cache") != null) return .metrics_grammar_cache;
        if (std.mem.indexOf(u8, first_line, "/metrics/serve_summary") != null) return .metrics_serve_summary;
        if (std.mem.indexOf(u8, first_line, "/metrics/request_lease_state") != null) return .metrics_request_lease_state;
        if (std.mem.indexOf(u8, first_line, "/metrics/decode_probe") != null) return .metrics_decode_probe;
        if (std.mem.indexOf(u8, first_line, "/metrics/prom") != null) return .metrics_prom;
        if (std.mem.indexOf(u8, first_line, "/v1/chat/completions") != null) return .chat_completions;
        return .unknown;
    }

    fn isInlineHandled(self: ServeIngressRoute) bool {
        return switch (self) {
            .models,
            .mcp,
            .metrics_paged_kv_state,
            .metrics_batch_state,
            .metrics_grammar_cache,
            .metrics_serve_summary,
            .metrics_request_lease_state,
            .metrics_decode_probe,
            .metrics_prom,
            => true,
            .chat_completions, .unknown => false,
        };
    }
};

const ServeIngressFailure = enum {
    no_free_slot,
    malformed_http_request,
    request_too_large,
    sampler_init_failed,

    fn detail(self: ServeIngressFailure) []const u8 {
        return switch (self) {
            .no_free_slot => "stage=ingress reason=no_free_slot",
            .malformed_http_request => "stage=ingress reason=malformed_http_request",
            .request_too_large => "stage=ingress reason=request_too_large",
            .sampler_init_failed => "stage=ingress reason=sampler_init_failed",
        };
    }

    fn statusCode(self: ServeIngressFailure) u16 {
        return switch (self) {
            .no_free_slot => 503,
            .malformed_http_request => 400,
            .request_too_large => 413,
            .sampler_init_failed => 500,
        };
    }

    fn retryAfterSeconds(self: ServeIngressFailure) ?u32 {
        return switch (self) {
            .no_free_slot => 1,
            .malformed_http_request, .request_too_large, .sampler_init_failed => null,
        };
    }

    fn clientMessage(self: ServeIngressFailure) []const u8 {
        return switch (self) {
            .no_free_slot => "Server busy\n",
            .malformed_http_request => "Malformed HTTP request",
            .request_too_large => "Request too large",
            .sampler_init_failed => "Sampler init failed",
        };
    }
};

const ServeRequestFailure = enum {
    path_not_found,
    model_not_found,
    no_messages,
    template_apply_failed,
    tokenize_failed,
    preflight_prepare_failed,

    fn detail(self: ServeRequestFailure) []const u8 {
        return switch (self) {
            .path_not_found => "stage=request reason=path_not_found",
            .model_not_found => "stage=request reason=model_not_found",
            .no_messages => "stage=request reason=no_messages",
            .template_apply_failed => "stage=request reason=template_apply_failed",
            .tokenize_failed => "stage=request reason=tokenize_failed",
            .preflight_prepare_failed => "stage=request reason=preflight_prepare_failed",
        };
    }

    fn statusCode(self: ServeRequestFailure) u16 {
        return switch (self) {
            .path_not_found, .model_not_found => 404,
            .no_messages => 400,
            .template_apply_failed, .tokenize_failed, .preflight_prepare_failed => 500,
        };
    }

    fn contentType(self: ServeRequestFailure) []const u8 {
        return switch (self) {
            .model_not_found => "application/json",
            else => "text/plain",
        };
    }

    fn clientMessage(self: ServeRequestFailure) []const u8 {
        return switch (self) {
            .path_not_found => "Not Found",
            .model_not_found => "{\"error\":{\"message\":\"model not found; see /v1/models\",\"type\":\"invalid_request_error\",\"code\":\"model_not_found\"}}",
            .no_messages => "No messages in body",
            .template_apply_failed => "Template apply failed",
            .tokenize_failed => "Tokenize failed",
            .preflight_prepare_failed => "Serve request preflight failed",
        };
    }
};

const ServeAuxFailure = enum {
    paged_kv_admission_none,
    ragged_init_failed,
    ragged_snapshot_failed,

    fn detail(self: ServeAuxFailure) []const u8 {
        return switch (self) {
            .paged_kv_admission_none => "stage=aux reason=admission_policy_none",
            .ragged_init_failed => "stage=aux reason=ragged_init_failed",
            .ragged_snapshot_failed => "stage=aux reason=ragged_snapshot_failed",
        };
    }

    fn statusCode(self: ServeAuxFailure) u16 {
        return switch (self) {
            .paged_kv_admission_none => 404,
            .ragged_init_failed, .ragged_snapshot_failed => 500,
        };
    }

    fn contentType(self: ServeAuxFailure) []const u8 {
        return switch (self) {
            .paged_kv_admission_none => "application/json",
            .ragged_init_failed, .ragged_snapshot_failed => "text/plain",
        };
    }

    fn clientMessage(self: ServeAuxFailure) []const u8 {
        return switch (self) {
            .paged_kv_admission_none => "{\"error\":\"admission policy is none; no pool\"}",
            .ragged_init_failed => "ragged init failed\n",
            .ragged_snapshot_failed => "ragged snapshot failed\n",
        };
    }
};

const HttpOkOptions = struct {
    access_control_allow_origin: bool = false,
    connection_close: bool = true,
};

const SseUsageEvent = struct {
    prompt_tokens: u32,
    completion_tokens: ?u32 = null,
    cached_tokens: ?u32 = null,

    fn formatJson(self: SseUsageEvent, buffer: []u8) []const u8 {
        const cached_tokens = self.cached_tokens orelse 0;
        if (self.completion_tokens) |completion_tokens| {
            return std.fmt.bufPrint(
                buffer,
                "{{\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d}}}}}",
                .{
                    self.prompt_tokens,
                    completion_tokens,
                    self.prompt_tokens + completion_tokens,
                    cached_tokens,
                },
            ) catch "";
        }
        return std.fmt.bufPrint(
            buffer,
            "{{\"usage\":{{\"prompt_tokens\":{d},\"cached_tokens\":{d}}}}}",
            .{ self.prompt_tokens, cached_tokens },
        ) catch "";
    }
};

const ChatCompletionChoice = union(enum) {
    stop: []const u8,
    tool_call: struct {
        name: []const u8,
        arguments: []const u8,
    },
};

const ChatCompletionResponse = struct {
    choice: ChatCompletionChoice,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32 = 0,

    fn formatJson(self: ChatCompletionResponse, buffer: []u8) []const u8 {
        return switch (self.choice) {
            .tool_call => |tool_call| blk: {
                var args_esc_buf: [4096]u8 = undefined;
                const args_esc = jsonEscape(tool_call.arguments, args_esc_buf[0..]);
                var name_esc_buf: [512]u8 = undefined;
                const name_esc = jsonEscape(tool_call.name, name_esc_buf[0..]);
                break :blk std.fmt.bufPrint(
                    buffer,
                    "{{\"id\":\"chatcmpl-zigllm\",\"object\":\"chat.completion\"," ++
                        "\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":null," ++
                        "\"tool_calls\":[{{\"id\":\"call_zigllm_1\",\"type\":\"function\"," ++
                        "\"function\":{{\"name\":\"{s}\",\"arguments\":\"{s}\"}}}}]}}," ++
                        "\"finish_reason\":\"tool_calls\"}}]," ++
                        "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d}}}}}",
                    .{
                        name_esc,
                        args_esc,
                        self.prompt_tokens,
                        self.completion_tokens,
                        self.prompt_tokens + self.completion_tokens,
                        self.cached_tokens,
                    },
                ) catch "{}";
            },
            .stop => |content| blk: {
                var esc_buf: [8192]u8 = undefined;
                const escaped = jsonEscape(content, esc_buf[0..]);
                break :blk std.fmt.bufPrint(
                    buffer,
                    "{{\"id\":\"chatcmpl-zigllm\",\"object\":\"chat.completion\"," ++
                        "\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{s}\"}},\"finish_reason\":\"stop\"}}]," ++
                        "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d}}}}}",
                    .{
                        escaped,
                        self.prompt_tokens,
                        self.completion_tokens,
                        self.prompt_tokens + self.completion_tokens,
                        self.cached_tokens,
                    },
                ) catch "{}";
            },
        };
    }
};

const McpFailure = union(enum) {
    missing_method,
    method_not_found: []const u8,
    missing_tool_name,
    unknown_tool,
    missing_prompt,
    template_failed,
    tokenize_failed,
    prefill_failed,
    sampler_failed,

    fn codeString(self: McpFailure) []const u8 {
        return switch (self) {
            .missing_method => "parse_error",
            .method_not_found => "method_not_found",
            .missing_tool_name, .unknown_tool, .missing_prompt => "invalid_params",
            .template_failed, .tokenize_failed, .prefill_failed, .sampler_failed => "internal_error",
        };
    }

    fn message(self: McpFailure) []const u8 {
        return switch (self) {
            .missing_method => "Missing method",
            .method_not_found => |method| method,
            .missing_tool_name => "Missing tool name",
            .unknown_tool => "Unknown tool",
            .missing_prompt => "Missing prompt",
            .template_failed => "Template failed",
            .tokenize_failed => "Tokenize failed",
            .prefill_failed => "Prefill failed",
            .sampler_failed => "Sampler failed",
        };
    }
};

const PreparedChatCompletionIngress = struct {
    params: RequestParams,
    messages: []const engine_mod.chat_template.ChatMessage,
    user_id: []const u8,
    prompt_hash: u64,
    tokens: []const c.llama_token,
};

const PreparedChatCompletionOutcome = union(enum) {
    ready: PreparedChatCompletionIngress,
    early: SetupOutcome,
};

const LaunchContext = struct {
    engine: *engine_mod.Engine,
    scheduler: *scheduler_mod.Scheduler,
    sampler: *c.llama_sampler,
    tokens: []const c.llama_token,
    template_match: ?template_cache_mod.MatchResult,
    failure_stage: exec_bridge.LaunchStage = .unknown,
};

const SetupLiveLease = struct {
    stream: *const std.net.Stream,
    scheduler: *scheduler_mod.Scheduler,
    session_id: scheduler_mod.SessionId,
    sampler: *c.llama_sampler,
    active: bool = true,

    fn writeStreamingPrelude(self: *SetupLiveLease, prompt_tokens: u32, cached_tokens: u32) bool {
        writeSseHeaders(self.stream) catch return false;
        if (cached_tokens > 0) {
            writeSseUsageEvent(self.stream, .{
                .prompt_tokens = prompt_tokens,
                .cached_tokens = cached_tokens,
            }) catch return false;
        }
        return true;
    }

    fn writeImmediateCompletion(self: *SetupLiveLease, stream_mode: bool, response: ChatCompletionResponse) void {
        if (stream_mode) {
            writeSseDone(self.stream) catch {};
            return;
        }
        writeChatCompletionResponse(self.stream, response) catch {};
    }

    fn closeHandled(self: *SetupLiveLease) SetupOutcome {
        if (self.active) {
            self.scheduler.destroySession(self.session_id);
            c.llama_sampler_free(self.sampler);
            self.stream.close();
            self.active = false;
        }
        return .handled_closed;
    }

    fn disarm(self: *SetupLiveLease) void {
        self.active = false;
    }
};

fn handleServeInlineRoute(
    route: ServeIngressRoute,
    raw_stream: *const std.net.Stream,
    body: []const u8,
    eng: *engine_mod.Engine,
    scheduler: *scheduler_mod.Scheduler,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    chat: *engine_mod.ChatTemplate,
    system_prompt: ?[]const u8,
    config: *const ServeConfig,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
    service_policy: RequestServicePolicy,
    pipeline_state: *bootstrap.PipelineState,
) SetupOutcome {
    switch (route) {
        .models => {
            handleModels(
                raw_stream,
                eng.model,
                std.mem.sliceTo(config.model_path, 0),
                config.model_aliases,
            ) catch {};
        },
        .mcp => {
            handleMcp(raw_stream, body, eng, chat, system_prompt) catch {};
        },
        .metrics_paged_kv_state => {
            handlePagedKvState(raw_stream, scheduler, page_budget_capacity) catch {};
        },
        .metrics_batch_state => {
            handleBatchState(raw_stream, scheduler) catch {};
        },
        .metrics_grammar_cache => {
            handleGrammarCacheMetrics(raw_stream) catch {};
        },
        .metrics_serve_summary => {
            handleServeSummaryMetrics(raw_stream, scheduler, eng, config, tmpl_cache, page_budget_capacity, service_policy) catch {};
        },
        .metrics_request_lease_state => {
            handleRequestLeaseStateMetrics(raw_stream, pipeline_state) catch {};
        },
        .metrics_decode_probe => {
            handleDecodeProbeMetrics(raw_stream) catch {};
        },
        .metrics_prom => {
            handlePromMetrics(raw_stream, scheduler, eng, config, tmpl_cache, page_budget_capacity, service_policy) catch {};
        },
        .chat_completions, .unknown => unreachable,
    }
    raw_stream.close();
    return .handled_closed;
}

/// Wave 6.C5 — `/metrics/request_lease_state`.
/// Emits a JSON document with the live `bootstrap.PipelineState`
/// snapshot: acquire / discharge / abort counters, NDJSON events
/// written, whether the arrow-pipeline flag is currently enabled.
///
/// Why a separate endpoint vs. piggy-back on `/metrics/serve_summary`:
/// the serve summary is a high-traffic page; the lease-state metrics
/// are written on EVERY request that enters the arrow pipeline. Keeping
/// them on their own route lets ops tail them at higher granularity
/// without pulling the expensive page-budget / grammar-cache / etc
/// rollups each time.
fn handleRequestLeaseStateMetrics(
    raw_stream: *const std.net.Stream,
    pipeline_state: *bootstrap.PipelineState,
) !void {
    const snap = bootstrap.requestLeaseStateSnapshot(pipeline_state);

    var body_buf: [1024]u8 = undefined;
    const body = try std.fmt.bufPrint(&body_buf,
        "{{" ++
            "\"schema_version\":1," ++
            "\"config_enabled\":{}," ++
            "\"evidence_open\":{}," ++
            "\"lease\":{{" ++
                "\"acquired_total\":{d}," ++
                "\"discharged_total\":{d}," ++
                "\"aborted_total\":{d}," ++
                "\"transitions_total\":{d}" ++
            "}}," ++
            "\"wrap\":{{" ++
                "\"entered_total\":{d}," ++
                "\"completed_total\":{d}" ++
            "}}," ++
            "\"evidence\":{{" ++
                "\"events_written\":{d}," ++
                "\"events_dropped\":{d}," ++
                "\"rotations\":{d}" ++
            "}}" ++
        "}}",
        .{
            snap.config_enabled,
            snap.evidence_open,
            snap.acquired_total,
            snap.discharged_total,
            snap.aborted_total,
            snap.transitions_total,
            snap.entered_total,
            snap.completed_total,
            snap.evidence_events_written,
            snap.evidence_events_dropped,
            snap.evidence_rotations,
        },
    );

    var header_buf: [256]u8 = undefined;
    const header = try std.fmt.bufPrint(&header_buf,
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: application/json\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Connection: close\r\n" ++
            "\r\n",
        .{body.len},
    );
    try raw_stream.writeAll(header);
    try raw_stream.writeAll(body);
}

/// Decode-probe plan 2026-04-19 — `/metrics/decode_probe`.
/// Emits a JSON document with the per-stage ns/calls snapshot of the
/// serve decode hot path. See
/// docs/decode_probe_plan_research_2026_04_19.md §4 for the schema and
/// §6 for how each stage maps back to a concrete hypothesis about the
/// 22% decode gap.
///
/// Stage surface:
///   - loop_iter / loop_iter_work → event-loop wall ns (idle + work vs
///     only work)
///   - collect_frontier          → per-iter frontier scan
///   - llama_decode              → CPU ns of the shared batched forward
///   - sample_then_read          → sample+detokenize span (captures the
///                                 Metal barrier attributed to sampler)
///   - append_response           → per-conn response buffer growth
///   - tool_buf_feed             → tool-call detector scan
///   - sse_write                 → SSE frame format + socket.write
///   - commit_frontier           → pending_token install + n_past bump
///   - prefill_chunk             → scheduler_loop_chunked prefill pass
///
/// Scrape cost is ≤ 2 µs (10 atomic loads + one bufPrint into a 2 KiB
/// stack buffer + 1 socket write). This endpoint is safe to hit on every
/// event-loop turn.
fn handleDecodeProbeMetrics(raw_stream: *const std.net.Stream) !void {
    const snap = decode_probe_state.snapshot();

    var body_buf: [2048]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&body_buf);
    try snap.writeJson(fbs.writer());
    const body = fbs.getWritten();

    var header_buf: [256]u8 = undefined;
    const header = try std.fmt.bufPrint(&header_buf,
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: application/json\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Connection: close\r\n" ++
            "\r\n",
        .{body.len},
    );
    try raw_stream.writeAll(header);
    try raw_stream.writeAll(body);
}

/// Application-boundary translation for `/v1/chat/completions`:
/// validate model id, parse chat messages, render the template,
/// tokenize the prompt, and enforce request token budget.
fn prepareChatCompletionIngress(
    raw_stream: *const std.net.Stream,
    request_body: []const u8,
    eng: *engine_mod.Engine,
    chat: *engine_mod.ChatTemplate,
    system_prompt: ?[]const u8,
    config: *const ServeConfig,
    ingress_capacity: request_ingress_budget.ChatIngressCapacity,
    token_capacity: request_token_budget.ServeTokenCapacity,
    message_storage: []engine_mod.chat_template.ChatMessage,
) PreparedChatCompletionOutcome {
    {
        var primary_id_buf: [256]u8 = undefined;
        const primary_id = deriveModelId(eng.model, std.mem.sliceTo(config.model_path, 0), &primary_id_buf);
        if (!isKnownModelId(request_body, primary_id, config.model_aliases)) {
            return .{ .early = handleServeRequestFailure(raw_stream, .model_not_found) };
        }
    }

    const chat_request = ParsedServeChatRequest.parse(
        request_body,
        system_prompt,
        message_storage,
    ) catch |err| switch (err) {
        error.NoMessages => return .{ .early = handleServeRequestFailure(raw_stream, .no_messages) },
        error.MessageCountExceedsLimit => {
            writeMessageCountBudgetError(raw_stream, ingress_capacity.max_request_messages);
            raw_stream.close();
            return .{ .early = .error_written };
        },
    };

    const formatted = chat.apply(chat_request.messages, true) catch {
        return .{ .early = handleServeRequestFailure(raw_stream, .template_apply_failed) };
    };
    const prompt_hash = hashPrompt(formatted);

    const tokens = eng.tokenizeAlloc(formatted, false) catch {
        return .{ .early = handleServeRequestFailure(raw_stream, .tokenize_failed) };
    };
    errdefer eng.alloc.free(tokens);

    const token_budget = request_token_budget.RequestTokenBudget.init(
        @intCast(tokens.len),
        chat_request.params.max_tokens,
        token_capacity,
    );
    if (!token_budget.fits()) {
        writeTokenBudgetError(raw_stream, token_budget);
        raw_stream.close();
        return .{ .early = .error_written };
    }

    return .{
        .ready = .{
            .params = chat_request.params,
            .messages = chat_request.messages,
            .user_id = chat_request.user_id,
            .prompt_hash = prompt_hash,
            .tokens = tokens,
        },
    };
}

// Wave 6.C5 — Arrow-pipeline-facing signature for `setupConnection`.
//
// The parity-gate body (bootstrap.runViaLease) takes an `inner_fn` of
// shape `fn (Ctx, In) Outcome`. We can't bind 17-argument `setupConnection`
// directly into that shape, so we pack the per-request args into one
// struct (`SetupConnectionArgs`) and keep the Ctx a single pointer to
// a `SetupConnectionCtx` wrapper. The inner function then unpacks and
// dispatches verbatim to `setupConnection`. Zero inner behavioural
// change → parity holds by construction.
pub const SetupConnectionArgs = struct {
    conn: *ActiveConn,
    raw_stream: *const std.net.Stream,
    slot_idx: usize,
};

pub const SetupConnectionCtx = struct {
    eng: *engine_mod.Engine,
    scheduler: *scheduler_mod.Scheduler,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    chat: *engine_mod.ChatTemplate,
    system_prompt: ?[]const u8,
    config: *const ServeConfig,
    ingress_capacity: request_ingress_budget.ChatIngressCapacity,
    template_capacity: template_budget.ServeTemplateCapacity,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
    service_policy: RequestServicePolicy,
    token_capacity: request_token_budget.ServeTokenCapacity,
    alloc: std.mem.Allocator,
    consumer_registry: *const dispatch_consumer.ConsumerRegistry,
    request_spine_runtime: *serve_request_spine.Runtime,
    pipeline_state: *bootstrap.PipelineState,
};

/// Classifier used by `bootstrap.runViaLease` to know whether the
/// inner outcome is a success or a failure. Must match every variant
/// of `SetupOutcome`. The `accounting` payload stays zeroed — the
/// inner imperative path already records tokens / wall-ms elsewhere;
/// we only need to trigger the discharge-vs-abort branch.
fn classifySetupOutcome(outcome: SetupOutcome) bootstrap.OutcomeClass {
    return .{
        .is_ok = switch (outcome) {
            .streaming, .handled_closed, .error_written => true,
            .failure => false,
        },
    };
}

/// Packed-args adapter over `setupConnection`. Signature satisfies
/// `fn (Ctx, In) Outcome` required by `bootstrap.runViaLease`.
fn setupConnectionInner(ctx: *SetupConnectionCtx, args: SetupConnectionArgs) SetupOutcome {
    return setupConnection(
        args.conn,
        args.raw_stream,
        ctx.eng,
        ctx.scheduler,
        ctx.tmpl_cache,
        ctx.chat,
        args.slot_idx,
        ctx.system_prompt,
        ctx.config,
        ctx.ingress_capacity,
        ctx.template_capacity,
        ctx.page_budget_capacity,
        ctx.service_policy,
        ctx.token_capacity,
        ctx.alloc,
        ctx.consumer_registry,
        ctx.request_spine_runtime,
        ctx.pipeline_state,
    );
}

/// Arrow-pipeline-facing entry point. Additive to `setupConnection`;
/// enabled by `ServeConfig.use_arrow_pipeline`. Behaviour-preserving:
/// the inner call is BYTE-IDENTICAL to `setupConnection(...)`, we
/// only wrap it in the Wave 6.C1 LeaseWrap jacket with a Wave 6.C4
/// NDJSON evidence sink attached.
///
/// Parity: guaranteed by construction in this commit — the inner
/// body is unchanged. The gate `zig build test-serve-parity` holds
/// 100/100 (see commit message). Wave 7+ will start migrating the
/// inner body to `T1 >>> T2 >>> T3 >>> T4 >>> T5 >>> T6` arrow
/// composition; at that point the gate keeps the rewrite honest.
fn setupConnectionArrow(
    pipeline_state: *bootstrap.PipelineState,
    conn: *ActiveConn,
    raw_stream: *const std.net.Stream,
    eng: *engine_mod.Engine,
    scheduler: *scheduler_mod.Scheduler,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    chat: *engine_mod.ChatTemplate,
    slot_idx: usize,
    system_prompt: ?[]const u8,
    config: *const ServeConfig,
    ingress_capacity: request_ingress_budget.ChatIngressCapacity,
    template_capacity: template_budget.ServeTemplateCapacity,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
    service_policy: RequestServicePolicy,
    token_capacity: request_token_budget.ServeTokenCapacity,
    alloc: std.mem.Allocator,
    consumer_registry: *const dispatch_consumer.ConsumerRegistry,
    request_spine_runtime: *serve_request_spine.Runtime,
) SetupOutcome {
    var ctx: SetupConnectionCtx = .{
        .eng = eng,
        .scheduler = scheduler,
        .tmpl_cache = tmpl_cache,
        .chat = chat,
        .system_prompt = system_prompt,
        .config = config,
        .ingress_capacity = ingress_capacity,
        .template_capacity = template_capacity,
        .page_budget_capacity = page_budget_capacity,
        .service_policy = service_policy,
        .token_capacity = token_capacity,
        .alloc = alloc,
        .consumer_registry = consumer_registry,
        .request_spine_runtime = request_spine_runtime,
        .pipeline_state = pipeline_state,
    };
    const args: SetupConnectionArgs = .{
        .conn = conn,
        .raw_stream = raw_stream,
        .slot_idx = slot_idx,
    };
    return bootstrap.runViaLease(
        pipeline_state,
        *SetupConnectionCtx,
        SetupConnectionArgs,
        SetupOutcome,
        setupConnectionInner,
        classifySetupOutcome,
        &ctx,
        args,
    );
}

fn setupConnection(
    conn: *ActiveConn,
    raw_stream: *const std.net.Stream,
    eng: *engine_mod.Engine,
    scheduler: *scheduler_mod.Scheduler,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    chat: *engine_mod.ChatTemplate,
    slot_idx: usize,
    system_prompt: ?[]const u8,
    config: *const ServeConfig,
    ingress_capacity: request_ingress_budget.ChatIngressCapacity,
    template_capacity: template_budget.ServeTemplateCapacity,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
    service_policy: RequestServicePolicy,
    token_capacity: request_token_budget.ServeTokenCapacity,
    alloc: std.mem.Allocator,
    consumer_registry: *const dispatch_consumer.ConsumerRegistry,
    request_spine_runtime: *serve_request_spine.Runtime,
    pipeline_state: *bootstrap.PipelineState,
) SetupOutcome {
    var buf: [request_ingress_budget.chat_http_body_hard_cap_bytes]u8 = undefined;
    const request = http_request_reader.readRequest(raw_stream, buf[0..ingress_capacity.max_http_body_bytes]) catch |err| switch (err) {
        error.MalformedRequest => return .{ .failure = .malformed_http_request },
        error.RequestTooLarge => return .{ .failure = .request_too_large },
        error.Aborted => return .{ .failure = .malformed_http_request },
    };
    const route = ServeIngressRoute.classify(request.first_line);

    // Route: /v1/models, /mcp, /metrics/paged_kv_state, /v1/chat/completions.
    //
    // IMPORTANT: every "handled and done" path below must close the stream
    // itself. The caller treats `return false` as either "done, close
    // silently" or "setup failed, send 503". If a handler writes its
    // response but leaves the stream open, the caller's 503 gets
    // concatenated onto the client's view of the response and corrupts
    // the JSON. Bug caught 2026-04-17 in regression.
    if (route.isInlineHandled()) {
        return handleServeInlineRoute(
            route,
            raw_stream,
            request.body,
            eng,
            scheduler,
            tmpl_cache,
            chat,
            system_prompt,
            config,
            page_budget_capacity,
            service_policy,
            pipeline_state,
        );
    }

    if (route != .chat_completions) {
        return handleServeRequestFailure(raw_stream, .path_not_found);
    }

    // Parse messages through the explicit ingress contract. The stack array
    // stays sized to the hard cap, while the runtime slice enforces the
    // operator-visible request budget. Overflow is now a typed 400 instead of
    // silently truncating later turns.
    var message_storage: [request_ingress_budget.chat_request_message_hard_cap]engine_mod.chat_template.ChatMessage = undefined;
    const prepared = switch (prepareChatCompletionIngress(
        raw_stream,
        request.body,
        eng,
        chat,
        system_prompt,
        config,
        ingress_capacity,
        token_capacity,
        message_storage[0..ingress_capacity.max_request_messages],
    )) {
        .ready => |ready| ready,
        .early => |outcome| return outcome,
    };
    const req_params = prepared.params;
    const messages = prepared.messages;
    const user_id = prepared.user_id;
    const prompt_hash = prepared.prompt_hash;
    const tokens = prepared.tokens;
    defer eng.alloc.free(tokens);
    const prompt_tokens_u32: u32 = @intCast(tokens.len);

    // Determine effective grammar. Two default grammars ship out of the
    // box: JSON and SQL. Auto-enabled when the user's prompt unambiguously
    // asks for that formal output mode. Grammar-constrained decode + the
    // jump-forward fast path combine for a noticeable speedup on these
    // workloads; the grammar also guarantees well-formed output.
    const json_grammar = "root ::= \"{\" ws members ws \"}\" ws\nmembers ::= pair (\",\" ws pair)*\npair ::= ws string ws \":\" ws value\nvalue ::= string | number | \"true\" | \"false\" | \"null\" | \"{\" ws members ws \"}\" | \"[\" ws values ws \"]\"\nvalues ::= value (\",\" ws value)*\nstring ::= \"\\\"\" [^\"]* \"\\\"\"\nnumber ::= [\"-\"]? [0-9]+ (\".\" [0-9]+)?\nws ::= [ \\t\\n]*\n";
    // SQL: deliberately permissive — we don't want to reject syntactically
    // valid queries the model emits. Enforces only that the output starts
    // with a SQL keyword (SELECT, INSERT, etc.) and terminates with a
    // semicolon. Between the keyword and ";" we allow any printable ASCII
    // except ';' — that's loose enough to admit real queries and strict
    // enough to prevent the model from lapsing into English prose.
    // GBNF's char-class escapes are finicky, so we enumerate explicit
    // ranges rather than escape metachars.
    const sql_grammar = "root ::= kw body \";\"\nkw ::= \"SELECT\" | \"INSERT\" | \"UPDATE\" | \"DELETE\" | \"CREATE\" | \"DROP\" | \"ALTER\" | \"WITH\"\nbody ::= bodychar+\nbodychar ::= [A-Za-z0-9_ \\t\\n,.()*=<>!'\"`@#$%^&+/|] | \"-\" | \"[\" | \"]\" | \":\" | \"?\"\n";

    // YAML: one-or-more lines. Each line is either `key: value` or `- item`.
    // Body bytes are an explicit set of printable ASCII (GBNF char-class is
    // picky about ranges with dashes; enumerate safe ranges and list the
    // special chars individually).
    const yaml_grammar = "root ::= line (\"\\n\" line)* \"\\n\"?\nline ::= kv | item\nkv ::= key \":\" \" \" body\nitem ::= \"-\" \" \" body\nkey ::= keychar+\nkeychar ::= [A-Za-z0-9_]\nbody ::= bodychar*\nbodychar ::= [A-Za-z0-9 \\t.,()/'\"] | \"_\" | \"-\" | \":\" | \"?\" | \"!\" | \"@\" | \"#\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"[\" | \"]\" | \"{\" | \"}\" | \"<\" | \">\" | \"|\" | \";\"\n";

    // Regex: permissive printable ASCII. The original version enumerated
    // 35 single-char alternatives (`rchar ::= [A-Za-z0-9] | " " | ...`),
    // which turned out to be pathological — the GBNF sampler spent ~2s
    // PER TOKEN validating each of 151K vocab entries against all 35
    // branches. A 20-token request took 41s. Self-audit 2026-04-17
    // caught this. Fix: collapse to a single char class. Char-class
    // matching is O(1) per token.
    // GBNF char classes: `-` is a range operator; put it at the END to
    // get it as a literal. `\` and `[` `]` don't reliably escape inside
    // char classes — omit them (rare in practice for regex output).
    // `"` inside char class needs `\"` escape.
    const regex_grammar = "root ::= [A-Za-z0-9 \\t!#$%&'()*+,./:;<=>?@^_`{|}~\\\"-]+\n";

    // Markdown table: header row, separator row (|---|---|), then data rows.
    // Permissive cell content; require pipe delimiters on each row.
    const markdown_table_grammar = "root ::= row \"\\n\" sep \"\\n\" row (\"\\n\" row)* \"\\n\"?\nrow ::= \"|\" cell (\"|\" cell)* \"|\"\ncell ::= cellchar*\ncellchar ::= [A-Za-z0-9 \\t.,()'\"] | \"_\" | \"-\" | \":\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"/\" | \"<\" | \">\" | \";\"\nsep ::= \"|\" sepcell (\"|\" sepcell)* \"|\"\nsepcell ::= \" \"? \"-\" \"-\"+ \" \"?\n";

    // Python: must start with `def `, `import `, `from `, or `class `.
    // After that, permissive printable body.
    const python_grammar = "root ::= prefix body\nprefix ::= \"def \" | \"import \" | \"from \" | \"class \"\nbody ::= bodychar*\nbodychar ::= [A-Za-z0-9 \\t\\n.,()'\"] | \"_\" | \"-\" | \":\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"/\" | \"<\" | \">\" | \";\" | \"[\" | \"]\" | \"{\" | \"}\" | \"|\" | \"^\" | \"~\" | \"`\"\n";

    // Bash: shebang line, or start with a common command keyword. Body is
    // permissive printable ASCII.
    const bash_grammar = "root ::= prefix body\nprefix ::= \"#!/\" | \"echo \" | \"ls\" | \"cd \" | \"cat \" | \"grep \" | \"sed \" | \"awk \" | \"for \" | \"if \" | \"while \" | \"export \" | \"source \" | \"curl \" | \"set \"\nbody ::= bodychar*\nbodychar ::= [A-Za-z0-9 \\t\\n.,()'\"] | \"_\" | \"-\" | \":\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"/\" | \"<\" | \">\" | \";\" | \"[\" | \"]\" | \"{\" | \"}\" | \"|\" | \"^\" | \"~\" | \"`\"\n";

    // Zig: fenced code block with an explicit closing fence. This is the
    // smallest honest contract for "return Zig code": start marker,
    // code lines, then a mandatory end marker. Body is intentionally
    // permissive printable ASCII; structure matters more than full syntax.
    const zig_fenced_grammar = "root ::= \"```zig\\n\" line* \"```\" \"\\n\"?\nline ::= code_text \"\\n\"\ncode_text ::= code_char*\ncode_char ::= [A-Za-z0-9 \\t.,()'\"/] | \"_\" | \"-\" | \":\" | \";\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"<\" | \">\" | \"[\" | \"]\" | \"{\" | \"}\" | \"|\" | \"^\" | \"~\"\n";

    // HTML: must begin with `<tag>` and have a permissive body that may
    // continue with more tags, text, and closing tags. Keep this minimal —
    // GBNF's char-class parser is fussy about ordering certain punctuation.
    // Model sees the "<" prefix + permissive body.
    const html_grammar = "root ::= \"<\" body\nbody ::= bodychar*\nbodychar ::= [A-Za-z0-9 \\t\\n.,()'\"/] | \"_\" | \"-\" | \":\" | \";\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"<\" | \">\" | \"[\" | \"]\" | \"{\" | \"}\" | \"|\" | \"^\" | \"~\" | \"`\"\n";

    // TOML: one-or-more lines. Each line is either a `[section]` header or
    // a `key = value` pair. Values are permissive printable ASCII. Trailing
    // newline optional.
    const toml_grammar = "root ::= tline (\"\\n\" tline)* \"\\n\"?\ntline ::= section | pair | \"\"\nsection ::= \"[\" skey \"]\"\npair ::= skey \" = \" val\nskey ::= keychar+\nkeychar ::= [A-Za-z0-9_]\nval ::= valchar+\nvalchar ::= [A-Za-z0-9 \\t.,()/'\"] | \"_\" | \"-\" | \":\" | \";\" | \"?\" | \"!\" | \"@\" | \"#\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"<\" | \">\" | \"|\" | \"{\" | \"}\"\n";

    // INI: similar to TOML, but more permissive about whitespace around `=`.
    // Lines are `[section]` headers, `key=value` or `key = value` pairs, or
    // empty lines.
    const ini_grammar = "root ::= iline (\"\\n\" iline)* \"\\n\"?\niline ::= section | pair | \"\"\nsection ::= \"[\" skey \"]\"\npair ::= skey sp \"=\" sp val\nsp ::= \" \"*\nskey ::= keychar+\nkeychar ::= [A-Za-z0-9_.]\nval ::= valchar+\nvalchar ::= [A-Za-z0-9 \\t.,()/'\"] | \"_\" | \"-\" | \":\" | \";\" | \"?\" | \"!\" | \"@\" | \"#\" | \"%\" | \"&\" | \"*\" | \"+\" | \"<\" | \">\" | \"|\" | \"{\" | \"}\"\n";

    // CSV: one or more rows, each row has at least one field. Fields are
    // comma-separated. Field content is permissive printable ASCII minus
    // comma and newline; quoted-string form optional.
    const csv_grammar = "root ::= row (\"\\n\" row)* \"\\n\"?\nrow ::= field (\",\" field)*\nfield ::= qfield | bfield\nqfield ::= \"\\\"\" qchar* \"\\\"\"\nqchar ::= [A-Za-z0-9 \\t.] | \"_\" | \"-\" | \":\" | \";\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"/\" | \"<\" | \">\" | \"|\" | \"(\" | \")\" | \"[\" | \"]\" | \"{\" | \"}\" | \",\" | \"'\"\nbfield ::= bchar*\nbchar ::= [A-Za-z0-9 \\t.] | \"_\" | \"-\" | \":\" | \";\" | \"?\" | \"!\" | \"@\" | \"#\" | \"$\" | \"%\" | \"&\" | \"*\" | \"+\" | \"=\" | \"/\" | \"<\" | \">\" | \"|\" | \"(\" | \")\" | \"[\" | \"]\" | \"{\" | \"}\" | \"'\"\n";

    var auto_mode: FormalIntent = .none;
    if (req_params.auto_formal_intent and req_params.grammar == null and !req_params.json_mode) {
        auto_mode = detectFormalIntent(messages);
        if (auto_mode != .none) {
            std.debug.print("[auto-formal-intent] {s} intent detected; enabling built-in grammar\n", .{@tagName(auto_mode)});
        }
    }
    const effective_grammar: ?[]const u8 = req_params.grammar orelse blk: {
        if (req_params.json_mode) break :blk json_grammar;
        break :blk switch (auto_mode) {
            .json => json_grammar,
            .sql => sql_grammar,
            .yaml => yaml_grammar,
            .regex => regex_grammar,
            .markdown_table => markdown_table_grammar,
            .python => python_grammar,
            .bash => bash_grammar,
            .zig => zig_fenced_grammar,
            .html => html_grammar,
            .toml => toml_grammar,
            .ini => ini_grammar,
            .csv => csv_grammar,
            .none => null,
        };
    };

    const sampler_recipe = ResolvedSamplerRecipe.resolve(req_params, config);

    // Phase 2 (sampler_optimization_research_2026_04_19): bracket
    // chain_init + chain_add cost so we can measure per-request
    // init time. Grammar compile is inside getOrBuildGrammarSampler
    // which uses its own cache (getOrBuildGrammarSampler -> shared
    // prototype clone). Probe span covers init + chain_add; if the
    // grammar path hits the cache it's a fast clone, if it misses
    // the compile cost is included (documented in research doc §7).
    const t_sampler_init_start = decode_probe_mod.now();

    // Create per-request sampler chain from the already-resolved recipe.
    const sparams = c.llama_sampler_chain_default_params();
    const request_sampler = c.llama_sampler_chain_init(sparams) orelse return .{ .failure = .sampler_init_failed };

    // Grammar sampler (must be added BEFORE temperature/greedy).
    // Uses the grammar compile cache: first request with a given BNF pays
    // the ~200ms compile cost, subsequent requests clone the cached
    // prototype in <1ms.
    if (effective_grammar) |grammar_str| {
        // Tag origin at the boundary: wire if it came from the HTTP
        // request body (still JSON-escaped), literal if it's one of our
        // built-in default grammars (json_grammar, sql_grammar, etc.,
        // which are Zig string literals already in native GBNF).
        const tagged: origin_mod.TaggedBytes = if (req_params.grammar != null)
            origin_mod.TaggedBytes.fromWire(grammar_str)
        else
            origin_mod.TaggedBytes.fromLiteral(grammar_str);
        if (getOrBuildGrammarSampler(eng.vocab, tagged)) |gs| {
            c.llama_sampler_chain_add(request_sampler, gs);
        }
    }
    sampler_recipe.install(request_sampler);
    decode_probe_state.sampler_init.record(decode_probe_mod.now() - t_sampler_init_start);

    // Context caching: check if system prompt is already cached
    var cached_tokens: u32 = 0;
    if (req_params.cache_control and messages.len > 0) {
        // Hash the first message (system prompt) for cache key
        const cache_hash = hashPrompt(messages[0].content);
        if (lookupCache(cache_hash)) |hit| {
            cached_tokens = hit.entry.n_tokens;
            std.debug.print("[cache] Hit: {d} cached tokens (hash={x})\n", .{ cached_tokens, cache_hash });
        } else {
            // Register for future hits
            registerCache(cache_hash, @intCast(tokens.len), req_params.cache_ttl);
            std.debug.print("[cache] Miss: registered {d} tokens (hash={x}, ttl={d}s)\n", .{ tokens.len, cache_hash, req_params.cache_ttl });
        }
    }

    // Peek at TemplateCache first so admission knows the shared-prefix length
    // and can budget only the effective (prompt - matched_prefix + gen) pages.
    // Matching a cached system prompt means those prefix tokens are already
    // in llama's KV; admission doesn't need to reserve page budget for them.
    var matched_prefix: u32 = 0;
    var template_match_opt: ?template_cache_mod.MatchResult = null;
    var prefix_retention_guard_local: ?scheduler_mod.prefix_retention.RetainGuard = null;
    if (tmpl_cache) |tc| {
        if (tc.match(tokens)) |m| {
            matched_prefix = m.matched_tokens;
            template_match_opt = m;
            // Acquire a retention guard so TemplateCache cannot evict
            // this seq_id while we're mid-prefill. Released when
            // ActiveConn.cleanup() runs, or via the errdefer-like
            // release below if setup never reaches setupConnection.
            if (tc.retention) |led| {
                prefix_retention_guard_local = led.acquire(m.template_seq) catch null;
            }
        }
    }
    // If we bail out before handing prefix_retention_guard_local to ActiveConn,
    // release it so the count doesn't leak. Once transferred (set to
    // null here), this defer becomes a no-op.
    defer if (prefix_retention_guard_local) |*g| g.release();
    const prefix_hash = hashTokenPrefix(tokens, matched_prefix);
    const request_facts: serve_request_spine.RequestFacts = .{
        .token_count = tokens.len,
        .prompt_hash = prompt_hash,
        .prefix_hash = prefix_hash,
        .matched_prefix = matched_prefix,
        .requires_exact = effective_grammar != null,
        .stream = req_params.stream,
        .cache_control = req_params.cache_control,
    };

    var preflight = serve_request_spine.prepareDenseRequest(alloc, request_spine_runtime, request_facts) catch {
        c.llama_sampler_free(request_sampler);
        return handleServeRequestFailure(raw_stream, .preflight_prepare_failed);
    };
    defer preflight.deinit();

    var launch_ctx = LaunchContext{
        .engine = eng,
        .scheduler = scheduler,
        .sampler = request_sampler,
        .tokens = tokens,
        .template_match = template_match_opt,
    };
    var bound_execution: ?exec_bridge.BoundExecution = null;
    var consumer_truth_class: dispatch_consumer.TruthClass = .metadata_only;
    if (preflight.plan.state() == .selected) {
        if (exec_bridge.bindSelectedExecution(
            consumer_registry,
            &preflight.plan,
            @ptrCast(&launch_ctx),
        )) |bound| {
            bound_execution = bound;
            consumer_truth_class = bound.truth_class;
        } else |err| {
            exec_bridge.rejectSelectedBinding(&preflight.plan, err);
        }
    }

    if (preflight.preflightFailure()) |failure| {
        return handlePreflightFailure(
            raw_stream,
            request_sampler,
            request_spine_runtime,
            &preflight,
            request_facts,
            failure,
        );
    }

    // Serve-time Resource Algebra admission gate. Opt-in via
    // --admission-policy page-budget. `reserved_page_budget_slot` is released
    // unconditionally at function exit via defer so every error path frees
    // the slot back to the pool. Transferred to ActiveConn on success so
    // cleanup() does the final release after onTokensWritten accounting.
    var reserved_page_budget_slot: ?u32 = null;
    defer if (reserved_page_budget_slot) |s| {
        if (scheduler.admission) |adm| adm.release(s);
    };
    if (scheduler.admission) |adm| {
        const picked = service_policy.selectAdmissionSlot(adm);
        if (picked == null) {
            notePageBudgetSlotScanFull();
            return handleLiveRequestFailure(
                raw_stream,
                request_sampler,
                request_spine_runtime,
                &preflight,
                request_facts,
                .admission_all_slots_occupied,
            );
        }
        // Effective prompt = total prompt tokens minus whatever TemplateCache
        // already has in llama's KV. Clamp to 0 when the match somehow
        // exceeds the prompt (shouldn't happen but defensive).
        const effective_prompt: u32 = if (matched_prefix >= prompt_tokens_u32) 0 else prompt_tokens_u32 - matched_prefix;
        const dec = adm.admit(picked.?, effective_prompt, req_params.max_tokens);
        if (!dec.admitted) {
            notePageBudgetReject(dec.reason);
            std.debug.print(
                "[serve][page-budget] denied reason=\"{s}\" slot={d} pages_requested={d} free_before={d} free_after={d} effective_prompt={d} max_tokens={d}\n",
                .{
                    dec.reason.text(),
                    dec.slot,
                    dec.pages_requested,
                    dec.pages_free_before,
                    dec.pages_free_after,
                    effective_prompt,
                    req_params.max_tokens,
                },
            );
            return handleLiveRequestFailure(
                raw_stream,
                request_sampler,
                request_spine_runtime,
                &preflight,
                request_facts,
                liveRequestFailureForAdmissionReason(dec.reason),
            );
        }
        reserved_page_budget_slot = picked;
    }

    const bound = bound_execution orelse {
        return handleLiveRequestFailure(
            raw_stream,
            request_sampler,
            request_spine_runtime,
            &preflight,
            request_facts,
            .missing_bound_execution,
        );
    };
    const launch_result = bound.execute() catch |err| {
        const failure: exec_bridge.LiveRequestFailure = .{
            .live_shell = exec_bridge.classifyExecuteLiveShellFailure(err, launch_ctx.failure_stage),
        };
        std.debug.print(
            "[serve-launch] failed stage={s} err={} detail=\"{s}\" tokens={d} matched_prefix={d}\n",
            .{
                @tagName(launch_ctx.failure_stage),
                err,
                failure.failureDetail(),
                tokens.len,
                matched_prefix,
            },
        );
        return handleLiveRequestFailure(
            raw_stream,
            request_sampler,
            request_spine_runtime,
            &preflight,
            request_facts,
            failure,
        );
    };
    const live_shell = switch (launch_result) {
        .simulated => {
            return handleLiveRequestFailure(
                raw_stream,
                request_sampler,
                request_spine_runtime,
                &preflight,
                request_facts,
                .{ .live_shell = .simulated_result },
            );
        },
        .metadata_only => {
            return handleLiveRequestFailure(
                raw_stream,
                request_sampler,
                request_spine_runtime,
                &preflight,
                request_facts,
                .{ .live_shell = .metadata_only_result },
            );
        },
        .live => |live| live,
    };
    request_spine_runtime.notePreparedRequest(&preflight, request_facts) catch |err| {
        std.debug.print("[serve-spine] request note skipped: {}\n", .{err});
    };

    const session_id: scheduler_mod.SessionId = @intCast(live_shell.session_id orelse {
        return handleLiveRequestFailure(
            raw_stream,
            request_sampler,
            request_spine_runtime,
            &preflight,
            request_facts,
            .{ .live_shell = .missing_session_id },
        );
    });
    const residency = live_shell.residency orelse {
        return handleLiveRequestFailure(
            raw_stream,
            request_sampler,
            request_spine_runtime,
            &preflight,
            request_facts,
            .{ .live_shell = .missing_residency },
        );
    };
    var setup_live = SetupLiveLease{
        .stream = raw_stream,
        .scheduler = scheduler,
        .session_id = session_id,
        .sampler = request_sampler,
    };
    // Auto-register this request's prompt in the template cache so future
    // requests with the same prefix hit seq_cp instead of doing a full
    // prefill. Phase 5 measured this path at 11× on 7B RAG. Before this
    // wiring, only --system was registered — cache was static.
    //
    // registerFromSeq dedups by hash, LRU-evicts when full. Skip the call
    // if we already matched a template (KV is already shared) or if the
    // prompt is tiny (under 64 tokens isn't worth a slot). Use the
    // generating seq from the scheduler once residency is available.

    if (matched_prefix > 0) {
        cached_tokens = @max(cached_tokens, matched_prefix);
    }

    // Send SSE headers only when streaming. Non-streaming clients get
    // headers + body at cleanup time (one application/json response).
    if (req_params.stream) {
        if (!setup_live.writeStreamingPrelude(@intCast(tokens.len), cached_tokens)) {
            return setup_live.closeHandled();
        }
    }

    // Per-user LoRA: apply user-specific adapter if available
    if (user_id.len > 0) {
        _ = getUserLoraAdapter(eng, user_id);
    }

    conn.* = .{
        .active = true,
        .stream = raw_stream.*,
        .session_id = setup_live.session_id,
        .backend_residency_id = residency.backend_residency_id,
        .sampler = setup_live.sampler,
        .gen_count = 0,
        .max_tokens = req_params.max_tokens,
        .tool_buf = tool_detect.ToolCallBuffer.init(),
        .stream_mode = req_params.stream,
        .prompt_tokens = prompt_tokens_u32,
        .cached_tokens = cached_tokens,
        .logical_program_id = preflight.plan.request.logical_program_id,
        .selected_kernel_name = preflight.selectedKernelName(),
        .admission_lane = preflight.admission.lane(),
        .fingerprint_hash = preflight.fingerprint_hash,
        .decision_state = preflight.plan.state(),
        .consumer_truth_class = consumer_truth_class,
        .exact_mode = preflight.exact,
        .prefix_resident = preflight.prefix_resident,
        .identity_truth = preflight.identity_truth,
        .prefix_register_pending = tmpl_cache != null and
            tokens.len >= template_capacity.min_prefix_register_tokens and
            @as(u32, @intCast(tokens.len)) > matched_prefix,
        .matched_prefix_tokens = matched_prefix,
    };
    setup_live.disarm();

    // Store prompt text for logging (last user message)
    if (messages.len > 0) {
        const last_msg = messages[messages.len - 1].content;
        const copy_len = @min(last_msg.len, conn.prompt_buf.len);
        @memcpy(conn.prompt_buf[0..copy_len], last_msg[0..copy_len]);
        conn.prompt_len = copy_len;
    }

    // Store user_id
    if (user_id.len > 0) {
        const uid_len = @min(user_id.len, conn.user_id_buf.len);
        @memcpy(conn.user_id_buf[0..uid_len], user_id[0..uid_len]);
        conn.user_id_len = uid_len;
    }

    // Transfer admission slot ownership from the handler-local to the
    // connection struct. The defer at the top of this function would
    // otherwise release the slot on successful return, while the stream
    // continues decoding in the main event loop. cleanup() releases it
    // after noting actual decoded tokens.
    if (reserved_page_budget_slot) |s| {
        conn.page_budget_slot = @intCast(s);
        reserved_page_budget_slot = null;
    }
    // Transfer retention guard ownership (if any). Null-out the local
    // so the handler's defer becomes a no-op — cleanup() now owns the
    // release.
    if (prefix_retention_guard_local) |g| {
        conn.prefix_retention_guard = g;
        prefix_retention_guard_local = null;
    }

    const live_state = if (scheduler.session(session_id)) |session|
        @tagName(session.state)
    else
        "missing";
    std.debug.print(
        "[+] New stream (slot {d}, seq {d}, session {d}, state={s}, {d} prompt tokens, matched_prefix={d}, plan={s}, kernel={s}, consumer_truth={s}, lpi={s}, identity={s}, fp={x})\n",
        .{
            slot_idx,
            residency.backend_residency_id,
            session_id,
            live_state,
            tokens.len,
            matched_prefix,
            @tagName(conn.decision_state),
            conn.selected_kernel_name,
            conn.consumer_truth_class.asString(),
            conn.logical_program_id,
            conn.identity_truth.asString(),
            conn.fingerprint_hash,
        },
    );
    return .streaming;
}

fn hashTokenPrefix(tokens: []const c.llama_token, prefix_len: u32) u64 {
    if (prefix_len == 0) return 0;
    const len: usize = @min(tokens.len, @as(usize, @intCast(prefix_len)));
    var h: u64 = 0xcbf29ce484222325;
    const p: u64 = 0x100000001b3;
    for (tokens[0..len]) |tok| {
        const v: u32 = @bitCast(tok);
        h ^= v;
        h *%= p;
    }
    return h;
}

/// U1 mixed-batch helper — collect session ids of any active conn whose
/// scheduler-side state is `.processing_prompt`. Fills `out_ids` up to its
/// capacity; returns the number written. Uses `next_prefill_slot` as a
/// round-robin starting index so no single prompt starves at high `c`.
/// Zero heap alloc; linear scan over conns.
fn collectPrefillCandidates(
    conns: *[MAX_CONCURRENT]ActiveConn,
    next_prefill_slot: *usize,
    scheduler: *scheduler_mod.Scheduler,
    out_ids: []scheduler_mod.SessionId,
) usize {
    if (conns.len == 0 or out_ids.len == 0) return 0;
    const start: usize = next_prefill_slot.* % conns.len;
    var n: usize = 0;
    var scanned: usize = 0;
    var idx = start;
    while (scanned < conns.len and n < out_ids.len) : (scanned += 1) {
        defer idx = (idx + 1) % conns.len;
        const conn = &conns[idx];
        if (!conn.active) continue;
        const sess = scheduler.session(conn.session_id) orelse continue;
        if (sess.state != .processing_prompt) continue;
        // Advance the round-robin cursor to the slot AFTER the first hit.
        // This matches `advanceOneProcessingPromptChunk:3584`'s fair
        // continuation: next tick resumes one past where we started work.
        if (n == 0) next_prefill_slot.* = (idx + 1) % conns.len;
        out_ids[n] = conn.session_id;
        n += 1;
    }
    return n;
}

/// Post-decode dispatch for a `.prefill_chunk` entry returned by the shared
/// `runDecodePrefillBatch` call. Advances `s.n_past`, and on prompt
/// completion does the same prefix-cache register + first-token sample +
/// install-pending sequence as the solo `advanceOneProcessingPromptChunk`
/// path (shape difference: llama_decode has already run in the shared
/// batch, so this helper must NOT fire a second decode).
fn finalizeMixedPrefillEntry(
    conn: *ActiveConn,
    entry: scheduler_mod.BatchEntry,
    scheduler: *scheduler_mod.Scheduler,
    eng: *engine_mod.Engine,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    model_path: []const u8,
    log_path: ?[]const u8,
) void {
    const s = entry.session;
    s.n_past += entry.n_tokens;
    s.touch();

    _ = @atomicRmw(u64, &prefill_chunk_steps_total, .Add, 1, .monotonic);
    _ = @atomicRmw(
        u64,
        &prefill_chunk_tokens_total,
        .Add,
        entry.n_tokens,
        .monotonic,
    );

    const completed = s.n_past >= s.n_tokens;
    if (!completed) return;

    // Mirror Scheduler.tick() prefill-chunk branch: flip to .generating
    // and sample the first decoded token using the entry's logit_index.
    s.state = .generating;
    _ = @atomicRmw(u64, &prefill_sessions_completed_total, .Add, 1, .monotonic);

    if (tmpl_cache) |tc| {
        if (conn.prefix_register_pending) {
            const token_count_u32: u32 = @intCast(s.n_tokens);
            if (token_count_u32 > conn.matched_prefix_tokens) {
                if (tc.registerFromSeq(s.seq_id, s.tokens[0..s.n_tokens])) |_| {} else |err| {
                    std.debug.print("[prefix-cache] deferred registerFromSeq skipped: {}\n", .{err});
                }
            }
            conn.prefix_register_pending = false;
        }
    }

    // Phase 2 (sampler_optimization_research_2026_04_19): count the
    // first-decoded-token sample whenever a prefill completes, mirroring
    // advanceOneProcessingPromptChunk:3625-3628. Without this probe the
    // sampler_sample counter under-reports.
    const t_first_sample_start = std.time.nanoTimestamp();
    const first_tok = c.llama_sampler_sample(conn.sampler.?, eng.ctx, entry.logit_index);
    const first_sample_elapsed_ns: u64 = @intCast(@max(std.time.nanoTimestamp() - t_first_sample_start, 0));
    decode_probe_state.sampler_sample.record(@intCast(first_sample_elapsed_ns));
    if (c.llama_vocab_is_eog(eng.vocab, first_tok)) {
        conn.cleanup(scheduler, eng, model_path, log_path);
        return;
    }

    scheduler.installDecodeFrontierToken(conn.session_id, first_tok) catch {
        conn.cleanup(scheduler, eng, model_path, log_path);
        return;
    };
    const residency = scheduler.prefixResidency(conn.session_id) catch {
        conn.cleanup(scheduler, eng, model_path, log_path);
        return;
    };
    conn.backend_residency_id = residency.backend_residency_id;
    std.debug.print(
        "[serve-prefill-mixed] prompt resident session={d} backend_residency_id={d} prompt_tokens={d}\n",
        .{ conn.session_id, conn.backend_residency_id, conn.prompt_tokens },
    );
}

fn advanceOneProcessingPromptChunk(
    conns: *[MAX_CONCURRENT]ActiveConn,
    next_prefill_slot: *usize,
    scheduler: *scheduler_mod.Scheduler,
    eng: *engine_mod.Engine,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    model_path: []const u8,
    log_path: ?[]const u8,
) void {
    if (conns.len == 0) return;

    var scanned: usize = 0;
    var idx = next_prefill_slot.*;
    while (scanned < conns.len) : (scanned += 1) {
        const slot_idx = idx;
        idx = (idx + 1) % conns.len;

        const conn = &conns[slot_idx];
        if (!conn.active) continue;

        const sess = scheduler.session(conn.session_id) orelse {
            conn.cleanup(scheduler, eng, model_path, log_path);
            continue;
        };
        if (sess.state != .processing_prompt) continue;

        next_prefill_slot.* = idx;
        const progress = scheduler.advancePromptResidencyChunk(conn.session_id) catch |err| {
            std.debug.print(
                "[serve-prefill] failed slot={d} session={d} err={}\n",
                .{ slot_idx, conn.session_id, err },
            );
            conn.cleanup(scheduler, eng, model_path, log_path);
            return;
        };
        _ = @atomicRmw(u64, &prefill_chunk_steps_total, .Add, 1, .monotonic);
        _ = @atomicRmw(
            u64,
            &prefill_chunk_tokens_total,
            .Add,
            progress.tokens_prefilled,
            .monotonic,
        );
        if (!progress.completed) return;

        _ = @atomicRmw(u64, &prefill_sessions_completed_total, .Add, 1, .monotonic);

        if (tmpl_cache) |tc| {
            if (conn.prefix_register_pending) {
                if (scheduler.session(conn.session_id)) |finished_session| {
                    const token_count_u32: u32 = @intCast(finished_session.n_tokens);
                    if (token_count_u32 > conn.matched_prefix_tokens) {
                        if (tc.registerFromSeq(finished_session.seq_id, finished_session.tokens[0..finished_session.n_tokens])) |_| {} else |err| {
                            std.debug.print("[prefix-cache] deferred registerFromSeq skipped: {}\n", .{err});
                        }
                    }
                }
                conn.prefix_register_pending = false;
            }
        }

        // Phase 2 (sampler_optimization_research_2026_04_19): also
        // count the setupConnection-time immediate-first-token sample
        // (fires only when prefill completes in the same step). Without
        // this probe the sampler_sample counter would underreport when
        // the scheduler manages to schedule + prefill + sample in one
        // iteration (uncommon but real).
        const t_first_sample_start = std.time.nanoTimestamp();
        const first_tok = c.llama_sampler_sample(conn.sampler.?, eng.ctx, progress.final_logit_index.?);
        const first_sample_elapsed_ns: u64 = @intCast(@max(std.time.nanoTimestamp() - t_first_sample_start, 0));
        decode_probe_state.sampler_sample.record(@intCast(first_sample_elapsed_ns));
        if (c.llama_vocab_is_eog(eng.vocab, first_tok)) {
            conn.cleanup(scheduler, eng, model_path, log_path);
            return;
        }

        scheduler.installDecodeFrontierToken(conn.session_id, first_tok) catch {
            conn.cleanup(scheduler, eng, model_path, log_path);
            return;
        };
        const residency = scheduler.prefixResidency(conn.session_id) catch {
            conn.cleanup(scheduler, eng, model_path, log_path);
            return;
        };
        conn.backend_residency_id = residency.backend_residency_id;
        std.debug.print(
            "[serve-prefill] prompt resident slot={d} session={d} backend_residency_id={d} prompt_tokens={d}\n",
            .{ slot_idx, conn.session_id, conn.backend_residency_id, conn.prompt_tokens },
        );
        return;
    }

    next_prefill_slot.* = idx;
}

fn serveConsumerLaunchExec(plan: *const dispatch_consumer.DispatchPlanView) dispatch_consumer.ConsumerError!dispatch_consumer.ExecutionResult {
    const raw_ctx = plan.full_plan orelse return error.NotExecutable;
    const ctx: *LaunchContext = @ptrCast(@alignCast(@constCast(raw_ctx)));
    var session_id: scheduler_mod.SessionId = 0;
    var keep_session = false;
    errdefer if (!keep_session and session_id != 0) {
        ctx.scheduler.destroySession(session_id);
    };

    if (ctx.template_match) |m| {
        ctx.failure_stage = .create_prefix_session;
        session_id = ctx.scheduler.createSessionWithPrefix(ctx.tokens, m.template_seq, m.matched_tokens) catch {
            return error.InternalError;
        };
    } else {
        ctx.failure_stage = .create_session;
        session_id = ctx.scheduler.createSession(ctx.tokens) catch {
            return error.InternalError;
        };
    }

    ctx.failure_stage = .residency;
    const residency = ctx.scheduler.prefixResidency(session_id) catch {
        return error.InternalError;
    };

    ctx.failure_stage = .unknown;
    keep_session = true;
    return .{ .live = .{
        .tokens_emitted = 0,
        .session_id = session_id,
        .residency = .{
            .backend_residency_id = residency.backend_residency_id,
            .n_past = residency.n_past,
            .resident = residency.resident,
        },
    } };
}

fn writeInternalServerMessage(stream: *const std.net.Stream, message: []const u8) void {
    writeHttpFailure(stream, 500, null, message);
}

fn handleServeIngressFailure(raw_stream: *const std.net.Stream, failure: ServeIngressFailure) void {
    std.debug.print("[serve-ingress] refused detail=\"{s}\"\n", .{failure.detail()});
    writeHttpFailure(
        raw_stream,
        failure.statusCode(),
        failure.retryAfterSeconds(),
        failure.clientMessage(),
    );
    raw_stream.close();
}

fn handleServeRequestFailure(
    raw_stream: *const std.net.Stream,
    failure: ServeRequestFailure,
) SetupOutcome {
    std.debug.print("[serve-request] failed detail=\"{s}\"\n", .{failure.detail()});
    if (std.mem.eql(u8, failure.contentType(), "application/json")) {
        var hdr_buf: [256]u8 = undefined;
        const body = failure.clientMessage();
        const headers = std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n\r\n",
            .{
                failure.statusCode(),
                switch (failure.statusCode()) {
                    400 => "Bad Request",
                    404 => "Not Found",
                    500 => "Internal Server Error",
                    503 => "Service Unavailable",
                    else => "Error",
                },
                failure.contentType(),
                body.len,
            },
        ) catch "";
        _ = raw_stream.write(headers) catch {};
        _ = raw_stream.write(body) catch {};
    } else {
        writeHttpFailure(raw_stream, failure.statusCode(), null, failure.clientMessage());
    }
    raw_stream.close();
    return .error_written;
}

fn writeHttpOkResponse(
    stream: *const std.net.Stream,
    content_type: []const u8,
    body: []const u8,
    options: HttpOkOptions,
) !void {
    var hdr_buf: [320]u8 = undefined;
    const headers = if (!options.access_control_allow_origin and !options.connection_close)
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n\r\n",
            .{ content_type, body.len },
        )
    else if (!options.access_control_allow_origin and options.connection_close)
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ content_type, body.len },
        )
    else if (options.access_control_allow_origin and !options.connection_close)
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {d}\r\n\r\n",
            .{ content_type, body.len },
        )
    else
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ content_type, body.len },
        );
    _ = try stream.write(headers);
    _ = try stream.write(body);
}

fn formatSseHeaders(buffer: []u8) []const u8 {
    return std.fmt.bufPrint(
        buffer,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        .{},
    ) catch "";
}

fn writeSseHeaders(stream: *const std.net.Stream) !void {
    var hdr_buf: [160]u8 = undefined;
    const headers = formatSseHeaders(hdr_buf[0..]);
    std.debug.assert(headers.len > 0);
    _ = try stream.write(headers);
}

fn formatSseEvent(buffer: []u8, event_name: ?[]const u8, data: []const u8) []const u8 {
    return if (event_name) |name|
        std.fmt.bufPrint(buffer, "event: {s}\ndata: {s}\n\n", .{ name, data }) catch ""
    else
        std.fmt.bufPrint(buffer, "data: {s}\n\n", .{data}) catch "";
}

fn writeSseEvent(stream: *const std.net.Stream, event_name: ?[]const u8, data: []const u8) !void {
    var event_buf: [4096]u8 = undefined;
    const event = formatSseEvent(event_buf[0..], event_name, data);
    if (event.len == 0) return;
    _ = stream.write(event) catch return error.ClientDisconnected;
}

fn writeSseUsageEvent(stream: *const std.net.Stream, usage: SseUsageEvent) !void {
    var payload_buf: [256]u8 = undefined;
    const payload = usage.formatJson(payload_buf[0..]);
    if (payload.len == 0) return;
    try writeSseEvent(stream, null, payload);
}

fn writeSseDone(stream: *const std.net.Stream) !void {
    try writeSseEvent(stream, null, "[DONE]");
}

fn writeChatCompletionResponse(stream: *const std.net.Stream, response: ChatCompletionResponse) !void {
    var body_buf: [16384]u8 = undefined;
    const body = response.formatJson(body_buf[0..]);
    try writeHttpOkResponse(
        stream,
        "application/json",
        body,
        .{ .connection_close = true },
    );
}

fn writeServeAuxFailure(stream: *const std.net.Stream, failure: ServeAuxFailure) void {
    std.debug.print("[serve-aux] failed detail=\"{s}\"\n", .{failure.detail()});
    if (std.mem.eql(u8, failure.contentType(), "application/json")) {
        var hdr_buf: [256]u8 = undefined;
        const body = failure.clientMessage();
        const headers = std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n\r\n",
            .{
                failure.statusCode(),
                switch (failure.statusCode()) {
                    400 => "Bad Request",
                    404 => "Not Found",
                    500 => "Internal Server Error",
                    503 => "Service Unavailable",
                    else => "Error",
                },
                failure.contentType(),
                body.len,
            },
        ) catch "";
        _ = stream.write(headers) catch {};
        _ = stream.write(body) catch {};
        return;
    }
    writeHttpFailure(stream, failure.statusCode(), null, failure.clientMessage());
}

fn handleLiveRequestFailure(
    raw_stream: *const std.net.Stream,
    smpl: *c.llama_sampler,
    runtime: *serve_request_spine.Runtime,
    prepared: *const serve_request_spine.PreparedRequest,
    facts: serve_request_spine.RequestFacts,
    failure: exec_bridge.LiveRequestFailure,
) SetupOutcome {
    runtime.noteLiveRequestFailure(
        prepared,
        facts,
        failure,
    ) catch |err| {
        std.debug.print("[serve-spine] execution failure note skipped: {}\n", .{err});
    };
    std.debug.print("[serve-live] failed detail=\"{s}\"\n", .{failure.failureDetail()});
    c.llama_sampler_free(smpl);
    writeHttpFailure(raw_stream, failure.statusCode(), failure.retryAfterSeconds(), failure.clientMessage());
    raw_stream.close();
    return .error_written;
}

fn handlePreflightFailure(
    raw_stream: *const std.net.Stream,
    smpl: *c.llama_sampler,
    runtime: *serve_request_spine.Runtime,
    prepared: *const serve_request_spine.PreparedRequest,
    facts: serve_request_spine.RequestFacts,
    failure: serve_request_spine.PreflightFailure,
) SetupOutcome {
    runtime.notePreparedRequest(prepared, facts) catch |err| {
        std.debug.print("[serve-spine] request note skipped: {}\n", .{err});
    };
    c.llama_sampler_free(smpl);
    var body_buf: [384]u8 = undefined;
    writeHttpFailure(
        raw_stream,
        failure.statusCode(),
        failure.retryAfterSeconds(),
        failure.clientMessage(body_buf[0..]),
    );
    raw_stream.close();
    return .error_written;
}

fn writeHttpFailure(
    stream: *const std.net.Stream,
    status_code: u16,
    retry_after_seconds: ?u32,
    message: []const u8,
) void {
    var resp_buf: [192]u8 = undefined;
    const status_text = switch (status_code) {
        400 => "Bad Request",
        413 => "Payload Too Large",
        404 => "Not Found",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        else => "Error",
    };
    const resp = (if (retry_after_seconds) |retry_after|
        std.fmt.bufPrint(
            &resp_buf,
            "HTTP/1.1 {d} {s}\r\nRetry-After: {d}\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ status_code, status_text, retry_after, message.len, message },
        )
    else
        std.fmt.bufPrint(
            &resp_buf,
            "HTTP/1.1 {d} {s}\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ status_code, status_text, message.len, message },
        )) catch return;
    _ = stream.write(resp) catch {};
}

// Wave Flag-Engage Phase 2 — pin the new ServeConfig defaults to catch
// any future commit that silently regresses the flips documented in
// docs/flag_engage_research_2026_04_19.md. Sister assertions (for
// PipelineConfig + GrammarCache shim) live in
// src/test_flags_engaged_smoke.zig; ServeConfig has to be asserted
// in-file because importing serve.zig from an integration test would
// drag in the entire C dep chain.
//
// `model_path` has no default (it is the only required field); pass a
// trivial sentinel just to construct the struct — the test asserts only
// the use_arrow_pipeline default.
test "FE.D1 ServeConfig.use_arrow_pipeline defaults to TRUE (Phase 2 flip)" {
    const cfg: ServeConfig = .{ .model_path = "" };
    try std.testing.expect(cfg.use_arrow_pipeline);
}

test "ServeIngressFailure keeps busy, malformed, and sampler setup transport separate" {
    try std.testing.expectEqualStrings(
        "stage=ingress reason=no_free_slot",
        ServeIngressFailure.no_free_slot.detail(),
    );
    try std.testing.expectEqual(@as(u16, 503), ServeIngressFailure.no_free_slot.statusCode());
    try std.testing.expectEqual(@as(?u32, 1), ServeIngressFailure.no_free_slot.retryAfterSeconds());
    try std.testing.expectEqualStrings(
        "Server busy\n",
        ServeIngressFailure.no_free_slot.clientMessage(),
    );

    try std.testing.expectEqualStrings(
        "stage=ingress reason=malformed_http_request",
        ServeIngressFailure.malformed_http_request.detail(),
    );
    try std.testing.expectEqual(@as(u16, 400), ServeIngressFailure.malformed_http_request.statusCode());
    try std.testing.expectEqual(@as(?u32, null), ServeIngressFailure.malformed_http_request.retryAfterSeconds());
    try std.testing.expectEqualStrings(
        "Malformed HTTP request",
        ServeIngressFailure.malformed_http_request.clientMessage(),
    );

    try std.testing.expectEqualStrings(
        "stage=ingress reason=request_too_large",
        ServeIngressFailure.request_too_large.detail(),
    );
    try std.testing.expectEqual(@as(u16, 413), ServeIngressFailure.request_too_large.statusCode());
    try std.testing.expectEqualStrings(
        "Request too large",
        ServeIngressFailure.request_too_large.clientMessage(),
    );

    try std.testing.expectEqual(@as(u16, 500), ServeIngressFailure.sampler_init_failed.statusCode());
    try std.testing.expectEqualStrings(
        "Sampler init failed",
        ServeIngressFailure.sampler_init_failed.clientMessage(),
    );
}

test "ServeIngressRoute keeps inline handlers separate from live chat setup" {
    try std.testing.expectEqual(ServeIngressRoute.models, ServeIngressRoute.classify("GET /v1/models HTTP/1.1"));
    try std.testing.expect(ServeIngressRoute.models.isInlineHandled());

    try std.testing.expectEqual(ServeIngressRoute.mcp, ServeIngressRoute.classify("POST /mcp HTTP/1.1"));
    try std.testing.expect(ServeIngressRoute.mcp.isInlineHandled());

    try std.testing.expectEqual(
        ServeIngressRoute.metrics_serve_summary,
        ServeIngressRoute.classify("GET /metrics/serve_summary HTTP/1.1"),
    );
    try std.testing.expect(ServeIngressRoute.metrics_serve_summary.isInlineHandled());

    try std.testing.expectEqual(
        ServeIngressRoute.metrics_decode_probe,
        ServeIngressRoute.classify("GET /metrics/decode_probe HTTP/1.1"),
    );
    try std.testing.expect(ServeIngressRoute.metrics_decode_probe.isInlineHandled());

    try std.testing.expectEqual(
        ServeIngressRoute.chat_completions,
        ServeIngressRoute.classify("POST /v1/chat/completions HTTP/1.1"),
    );
    try std.testing.expect(!ServeIngressRoute.chat_completions.isInlineHandled());

    try std.testing.expectEqual(ServeIngressRoute.unknown, ServeIngressRoute.classify("GET /not-found HTTP/1.1"));
    try std.testing.expect(!ServeIngressRoute.unknown.isInlineHandled());
}

test "ServeRequestFailure keeps request-path 404, 400, and 500 responses typed" {
    try std.testing.expectEqualStrings(
        "stage=request reason=path_not_found",
        ServeRequestFailure.path_not_found.detail(),
    );
    try std.testing.expectEqual(@as(u16, 404), ServeRequestFailure.path_not_found.statusCode());
    try std.testing.expectEqualStrings("text/plain", ServeRequestFailure.path_not_found.contentType());
    try std.testing.expectEqualStrings("Not Found", ServeRequestFailure.path_not_found.clientMessage());

    try std.testing.expectEqualStrings(
        "stage=request reason=model_not_found",
        ServeRequestFailure.model_not_found.detail(),
    );
    try std.testing.expectEqualStrings(
        "application/json",
        ServeRequestFailure.model_not_found.contentType(),
    );
    try std.testing.expectEqualStrings(
        "{\"error\":{\"message\":\"model not found; see /v1/models\",\"type\":\"invalid_request_error\",\"code\":\"model_not_found\"}}",
        ServeRequestFailure.model_not_found.clientMessage(),
    );

    try std.testing.expectEqual(@as(u16, 400), ServeRequestFailure.no_messages.statusCode());
    try std.testing.expectEqualStrings("No messages in body", ServeRequestFailure.no_messages.clientMessage());
    try std.testing.expectEqual(@as(u16, 500), ServeRequestFailure.preflight_prepare_failed.statusCode());
    try std.testing.expectEqualStrings(
        "Serve request preflight failed",
        ServeRequestFailure.preflight_prepare_failed.clientMessage(),
    );
}

test "ServeAuxFailure keeps metrics-side 404 and ragged 500 responses typed" {
    try std.testing.expectEqualStrings(
        "stage=aux reason=admission_policy_none",
        ServeAuxFailure.paged_kv_admission_none.detail(),
    );
    try std.testing.expectEqual(@as(u16, 404), ServeAuxFailure.paged_kv_admission_none.statusCode());
    try std.testing.expectEqualStrings(
        "application/json",
        ServeAuxFailure.paged_kv_admission_none.contentType(),
    );
    try std.testing.expectEqualStrings(
        "{\"error\":\"admission policy is none; no pool\"}",
        ServeAuxFailure.paged_kv_admission_none.clientMessage(),
    );

    try std.testing.expectEqual(@as(u16, 500), ServeAuxFailure.ragged_init_failed.statusCode());
    try std.testing.expectEqualStrings(
        "ragged init failed\n",
        ServeAuxFailure.ragged_init_failed.clientMessage(),
    );
    try std.testing.expectEqualStrings(
        "stage=aux reason=ragged_snapshot_failed",
        ServeAuxFailure.ragged_snapshot_failed.detail(),
    );
}

test "McpFailure keeps JSON-RPC code and message transport typed" {
    const missing_method: McpFailure = .missing_method;
    try std.testing.expectEqualStrings("parse_error", missing_method.codeString());
    try std.testing.expectEqualStrings("Missing method", missing_method.message());

    const missing_method_call: McpFailure = .{ .method_not_found = "tools/missing" };
    try std.testing.expectEqualStrings("method_not_found", missing_method_call.codeString());
    try std.testing.expectEqualStrings("tools/missing", missing_method_call.message());

    const missing_prompt: McpFailure = .missing_prompt;
    try std.testing.expectEqualStrings("invalid_params", missing_prompt.codeString());
    try std.testing.expectEqualStrings("Missing prompt", missing_prompt.message());
    const prefill_failed: McpFailure = .prefill_failed;
    try std.testing.expectEqualStrings("internal_error", prefill_failed.codeString());
    try std.testing.expectEqualStrings("Prefill failed", prefill_failed.message());
}

test "formatMcpErrorBody preserves request id when the error is request-correlated" {
    var buf: [256]u8 = undefined;
    const missing_prompt: McpFailure = .missing_prompt;
    try std.testing.expectEqualStrings(
        "{\"jsonrpc\":\"2.0\",\"id\":42,\"error\":{\"code\":\"invalid_params\",\"message\":\"Missing prompt\"}}",
        formatMcpErrorBody(buf[0..], 42, missing_prompt),
    );
    try std.testing.expectEqualStrings(
        "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":\"parse_error\",\"message\":\"Missing method\"}}",
        formatMcpErrorBody(buf[0..], null, .missing_method),
    );
}

test "formatMcpResultBody shares the JSON-RPC success envelope" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"resources\":[]}}",
        formatMcpResultBody(buf[0..], 7, "{\"resources\":[]}"),
    );
}

test "SseUsageEvent keeps cache-only and completion usage payloads distinct" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"usage\":{\"prompt_tokens\":8,\"cached_tokens\":3}}",
        (SseUsageEvent{ .prompt_tokens = 8, .cached_tokens = 3 }).formatJson(buf[0..]),
    );
    try std.testing.expectEqualStrings(
        "{\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":5,\"total_tokens\":13,\"cached_tokens\":3}}",
        (SseUsageEvent{ .prompt_tokens = 8, .completion_tokens = 5, .cached_tokens = 3 }).formatJson(buf[0..]),
    );
}

test "SSE transport helpers share headers and event envelopes" {
    var header_buf: [192]u8 = undefined;
    try std.testing.expectEqualStrings(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        formatSseHeaders(header_buf[0..]),
    );

    var event_buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "data: {\"usage\":{\"prompt_tokens\":8,\"cached_tokens\":3}}\n\n",
        formatSseEvent(event_buf[0..], null, "{\"usage\":{\"prompt_tokens\":8,\"cached_tokens\":3}}"),
    );
    try std.testing.expectEqualStrings(
        "event: tool_call\ndata: {\"name\":\"weather\",\"arguments\":{}}\n\n",
        formatSseEvent(event_buf[0..], "tool_call", "{\"name\":\"weather\",\"arguments\":{}}"),
    );
}

test "ChatCompletionResponse shares stop and tool-call response bodies" {
    var buf: [16384]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"id\":\"chatcmpl-zigllm\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hi\\n\\\"zig\\\"\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":5,\"total_tokens\":13,\"cached_tokens\":3}}",
        (ChatCompletionResponse{
            .choice = .{ .stop = "hi\n\"zig\"" },
            .prompt_tokens = 8,
            .completion_tokens = 5,
            .cached_tokens = 3,
        }).formatJson(buf[0..]),
    );
    try std.testing.expectEqualStrings(
        "{\"id\":\"chatcmpl-zigllm\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_zigllm_1\",\"type\":\"function\",\"function\":{\"name\":\"weather\",\"arguments\":\"{\\\"city\\\":\\\"sf\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":0,\"total_tokens\":8,\"cached_tokens\":3}}",
        (ChatCompletionResponse{
            .choice = .{ .tool_call = .{
                .name = "weather",
                .arguments = "{\"city\":\"sf\"}",
            } },
            .prompt_tokens = 8,
            .completion_tokens = 0,
            .cached_tokens = 3,
        }).formatJson(buf[0..]),
    );
}

fn findConnBySessionId(conns: *[MAX_CONCURRENT]ActiveConn, session_id: scheduler_mod.SessionId) ?usize {
    for (conns, 0..) |*conn, i| {
        if (conn.active and conn.session_id == session_id) return i;
    }
    return null;
}

/// GET /metrics/paged_kv_state — emit the live PagePool + PageTable as a
/// paged_kv_snapshot JSON document. Pipe into
/// `paged-kv-invariant-diagnostic --input <file>` to re-check the
/// Resource Algebra invariant against a running server. Returns 404
/// when the admission policy is `.none` (no pool exists).
fn handlePagedKvState(
    stream: *const std.net.Stream,
    scheduler: *scheduler_mod.Scheduler,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
) !void {
    const adm_opt = scheduler.admission;
    if (adm_opt == null) {
        writeServeAuxFailure(stream, .paged_kv_admission_none);
        return;
    }
    const adm = adm_opt.?;

    // Translate live state into the snapshot wire schema via bounded stack
    // buffers so this handler is alloc-free.
    var headers_buf: [1024]paged_kv_snapshot.PageHeader = undefined;
    const n_pages = adm.pool.cfg.num_pages;
    if (n_pages > headers_buf.len) return;
    for (0..n_pages) |i| {
        headers_buf[i] = .{
            .page_id = @intCast(i),
            .ref_count = adm.pool.headers[i].ref_count,
            .backend_offset = adm.pool.headers[i].backend_offset,
        };
    }

    var free_buf: [1024]u32 = undefined;
    const free_len: usize = if (adm.pool.free_top < 0) 0 else @intCast(adm.pool.free_top + 1);
    if (free_len > free_buf.len) return;
    for (0..free_len) |i| free_buf[i] = adm.pool.free_stack[i];

    var in_use_buf: [64]bool = undefined;
    const n_slots = adm.cfg.max_requests;
    if (n_slots > in_use_buf.len) return;
    for (0..n_slots) |i| in_use_buf[i] = adm.table.in_use[i];

    var req_buf: [64]paged_kv_snapshot.Request = undefined;
    var pages_scratch: [64 * 64]u32 = undefined;
    var req_count: usize = 0;
    var pages_cursor: usize = 0;
    for (0..n_slots) |i| {
        if (!adm.table.in_use[i]) continue;
        const rp = adm.table.request_pages[i];
        if (req_count >= req_buf.len) break;
        if (pages_cursor + rp.n_pages > pages_scratch.len) break;
        const slice = pages_scratch[pages_cursor .. pages_cursor + rp.n_pages];
        for (0..rp.n_pages) |j| slice[j] = rp.pages[j];
        pages_cursor += rp.n_pages;
        req_buf[req_count] = .{
            .slot = @intCast(i),
            .pages = slice,
            .n_pages = rp.n_pages,
            .last_page_len = rp.last_page_len,
        };
        req_count += 1;
    }

    const snap = paged_kv_snapshot.Snapshot{
        .pool = .{
            .num_pages = n_pages,
            .page_size = adm.pool.cfg.page_size,
            .max_inflight_requests = page_budget_capacity.max_inflight_requests,
            .headroom_requests = page_budget_capacity.headroom_requests,
            .max_requests = adm.pool.cfg.max_requests,
            .max_pages_per_request = adm.pool.cfg.max_pages_per_request,
            .headers = headers_buf[0..n_pages],
            .free_stack = free_buf[0..free_len],
            .free_top = adm.pool.free_top,
        },
        .table = .{
            .in_use = in_use_buf[0..n_slots],
            .requests = req_buf[0..req_count],
        },
    };

    var body_buf: [64 * 1024]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&body_buf);
    paged_kv_snapshot.write(fbs.writer(), &snap) catch return;
    const body_slice = fbs.getWritten();

    try writeHttpOkResponse(
        stream,
        "application/json",
        body_slice,
        .{ .connection_close = true },
    );
}

/// GET /metrics/batch_state — emit the live generating sessions as a
/// RaggedBatch JSON document (kind: "ragged_batch", version: "1.0"). One
/// entry per session in state=.generating: n_query_tokens=1, n_kv_prior=
/// n_past, kind=decode. This is the live counterpart to the RaggedBatch
/// structure consumed by batch_builder, wrapped in the same schema so
/// external tooling can parse it.
fn handleBatchState(
    stream: *const std.net.Stream,
    scheduler: *scheduler_mod.Scheduler,
) !void {
    // Use the process page allocator for this transient snapshot; the
    // RaggedBatch is short-lived and deinit() releases its own buffers.
    const alloc = std.heap.page_allocator;

    var ragged = scheduler_mod.RaggedBatch.init(alloc, MAX_CONCURRENT * 4, MAX_CONCURRENT) catch {
        writeServeAuxFailure(stream, .ragged_init_failed);
        return;
    };
    defer ragged.deinit();

    scheduler.snapshotGeneratingAsRagged(&ragged) catch {
        writeServeAuxFailure(stream, .ragged_snapshot_failed);
        return;
    };

    var body_buf: [32 * 1024]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&body_buf);
    ragged.write(fbs.writer()) catch return;
    const body_slice = fbs.getWritten();

    try writeHttpOkResponse(
        stream,
        "application/json",
        body_slice,
        .{ .connection_close = true },
    );
}

/// GET /metrics/grammar_cache — dump the live grammar-prototype LRU cache.
/// Returns { max_slots, active_slots, total_hits, total_misses,
/// total_evictions, entries:[{slot, hash, last_used_ms_ago}] }. Only active
/// slots appear in `entries`. Times are computed against the wall clock at
/// handler entry so the dump is internally consistent.
fn handleGrammarCacheMetrics(stream: *const std.net.Stream) !void {
    const now_ns = std.time.nanoTimestamp();
    const hits = @atomicLoad(u64, &grammar_cache_hits, .monotonic);
    const misses = @atomicLoad(u64, &grammar_cache_misses, .monotonic);
    const evictions = @atomicLoad(u64, &grammar_cache_evictions, .monotonic);

    var active_count: usize = 0;
    for (&grammar_cache) |*entry| {
        if (entry.active) active_count += 1;
    }

    var body_buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&body_buf);
    const w = fbs.writer();
    try w.print(
        "{{\"max_slots\":{d},\"active_slots\":{d},\"total_hits\":{d},\"total_misses\":{d},\"total_evictions\":{d},\"entries\":[",
        .{ MAX_GRAMMAR_CACHE, active_count, hits, misses, evictions },
    );
    var first = true;
    for (&grammar_cache, 0..) |*entry, i| {
        if (!entry.active) continue;
        const dt_ns: i128 = now_ns - entry.last_used_ns;
        const dt_ms: i128 = if (dt_ns < 0) 0 else @divTrunc(dt_ns, 1_000_000);
        if (!first) try w.writeByte(',');
        first = false;
        try w.print(
            "{{\"slot\":{d},\"hash\":\"0x{x:0>16}\",\"last_used_ms_ago\":{d}}}",
            .{ i, entry.hash, dt_ms },
        );
    }
    try w.writeAll("]}");
    const body_slice = fbs.getWritten();

    try writeHttpOkResponse(
        stream,
        "application/json",
        body_slice,
        .{ .connection_close = true },
    );
}

/// GET /metrics/serve_summary — aggregate server-wide snapshot:
/// { max_concurrent, grammar_cache:{hits,misses,evictions,active},
///   prefix_cache_enabled, prefix_cache:{...}, admission_policy }.
/// `prefix_cache_enabled` reflects actual runtime availability, not just the
/// requested CLI flag. The nested counters let dashboards distinguish
/// disabled from stale/evicting/non-hitting prefix cache behaviour.
fn handleServeSummaryMetrics(
    stream: *const std.net.Stream,
    scheduler: *scheduler_mod.Scheduler,
    eng: *engine_mod.Engine,
    config: *const ServeConfig,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
    service_policy: RequestServicePolicy,
) !void {
    const hits = @atomicLoad(u64, &grammar_cache_hits, .monotonic);
    const misses = @atomicLoad(u64, &grammar_cache_misses, .monotonic);
    const evictions = @atomicLoad(u64, &grammar_cache_evictions, .monotonic);
    const decode_steps = @atomicLoad(u64, &decode_batch_steps_total, .monotonic);
    const decode_truncations = @atomicLoad(u64, &decode_batch_truncations_total, .monotonic);
    const decode_token_stops = @atomicLoad(
        u64,
        &decode_batch_token_capacity_stops_total,
        .monotonic,
    );
    const decode_entry_stops = @atomicLoad(
        u64,
        &decode_batch_entry_capacity_stops_total,
        .monotonic,
    );
    const decode_packed_sessions = @atomicLoad(
        u64,
        &decode_batch_packed_sessions_total,
        .monotonic,
    );
    const decode_skipped_not_ready = @atomicLoad(
        u64,
        &decode_batch_skipped_not_ready_total,
        .monotonic,
    );
    const page_budget_slot_scan_full = @atomicLoad(u64, &page_budget_slot_scan_full_total, .monotonic);
    const page_budget_reject_over_capacity = @atomicLoad(u64, &page_budget_reject_over_capacity_total, .monotonic);
    const page_budget_reject_slot_taken = @atomicLoad(u64, &page_budget_reject_slot_taken_total, .monotonic);
    const page_budget_reject_slot_out_of_range = @atomicLoad(u64, &page_budget_reject_slot_out_of_range_total, .monotonic);
    const page_budget_reject_internal_error = @atomicLoad(u64, &page_budget_reject_internal_error_total, .monotonic);
    const client_disconnects = @atomicLoad(u64, &client_disconnects_total, .monotonic);
    const post_decode_sample_calls = @atomicLoad(u64, &post_decode_sample_calls_total, .monotonic);
    const post_decode_sample_ns = @atomicLoad(u64, &post_decode_sample_ns_total, .monotonic);
    const post_decode_detok_calls = @atomicLoad(u64, &post_decode_detokenize_calls_total, .monotonic);
    const post_decode_detok_ns = @atomicLoad(u64, &post_decode_detokenize_ns_total, .monotonic);
    const prefill_steps = @atomicLoad(u64, &prefill_chunk_steps_total, .monotonic);
    const prefill_tokens = @atomicLoad(u64, &prefill_chunk_tokens_total, .monotonic);
    const prefill_completed = @atomicLoad(u64, &prefill_sessions_completed_total, .monotonic);
    var active_count: usize = 0;
    for (&grammar_cache) |*entry| {
        if (entry.active) active_count += 1;
    }

    const policy_str: []const u8 = switch (config.admission_policy) {
        .none => "none",
        .page_budget => "page-budget",
    };
    const page_budget_on = config.admission_policy == .page_budget;
    const page_budget_enabled_str: []const u8 = if (page_budget_on) "true" else "false";
    const page_budget_metrics = if (page_budget_on) scheduler.admission else null;
    const page_budget_free_pages: u32 = if (page_budget_metrics) |adm| adm.freePages() else 0;
    const page_budget_admitted: u64 = if (page_budget_metrics) |adm| adm.n_admitted else 0;
    const page_budget_rejected: u64 = if (page_budget_metrics) |adm| adm.n_rejected else 0;
    const page_budget_released: u64 = if (page_budget_metrics) |adm| adm.n_released else 0;
    const page_budget_utilization_pct: u32 = if (page_budget_metrics) |adm| adm.utilizationPct() else 0;
    const continuation_bias_str: []const u8 = if (service_policy.prefer_incumbent_continuation) "true" else "false";
    const prefix_active = tmpl_cache != null;
    const prefix_str: []const u8 = if (prefix_active) "true" else "false";
    const prefill_chunk_tokens = scheduler.cfg.prefill_chunk_size;
    const kv_defrag_trigger_ratio = eng.cfg.defrag_thold;
    const template_capacity = template_budget.ServeTemplateCapacity.resolve(
        config.max_template_render_bytes,
        config.max_template_tokens,
        config.min_prefix_register_tokens,
    ) catch template_budget.ServeTemplateCapacity{
        .chat_template_scratch_bytes = config.max_template_render_bytes orelse template_budget.chat_template_scratch_standard_bytes,
        .prefix_cache_tokens_per_template = @max(@as(u32, 1), config.max_template_tokens),
        .min_prefix_register_tokens = config.min_prefix_register_tokens orelse template_budget.prefix_cache_runtime_register_default_tokens,
    };
    const prefix_stats = if (tmpl_cache) |tc| tc.stats() else template_cache_mod.Stats{
        .active_templates = 0,
        .max_templates = template_cache_mod.MAX_TEMPLATES,
        .tokens_per_template = template_capacity.prefix_cache_tokens_per_template,
        .match_hits = 0,
        .match_misses = 0,
        .load_hits = 0,
        .load_misses = 0,
        .saves = 0,
        .evictions = 0,
        .stale_deletes = 0,
    };

    var body_buf: [8704]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&body_buf);
    const w = fbs.writer();
    try w.print(
        "{{\"max_concurrent\":{d},\"grammar_cache\":{{\"hits\":{d},\"misses\":{d},\"evictions\":{d},\"active\":{d}}},\"decode_batching\":{{\"steps\":{d},\"truncations\":{d},\"token_capacity_stops\":{d},\"entry_capacity_stops\":{d},\"packed_sessions\":{d},\"skipped_not_ready\":{d}}},",
        .{
            page_budget_capacity.max_inflight_requests,
            hits,
            misses,
            evictions,
            active_count,
            decode_steps,
            decode_truncations,
            decode_token_stops,
            decode_entry_stops,
            decode_packed_sessions,
            decode_skipped_not_ready,
        },
    );
    try w.print(
        "\"completion\":{{\"client_disconnects\":{d}}},\"post_decode_cpu\":{{\"sample_calls\":{d},\"sample_ns\":{d},\"detokenize_calls\":{d},\"detokenize_ns\":{d}}},\"prefill_progress\":{{\"chunk_steps\":{d},\"tokens\":{d},\"sessions_completed\":{d}}},\"scheduler_budget\":{{\"prefill_chunk_tokens\":{d},\"kv_defrag_trigger_ratio\":{d:.3}}},\"prefix_cache_enabled\":{s},\"template_budget\":{{\"render_scratch_bytes\":{d},\"min_prefix_register_tokens\":{d}}},",
        .{
            client_disconnects,
            post_decode_sample_calls,
            post_decode_sample_ns,
            post_decode_detok_calls,
            post_decode_detok_ns,
            prefill_steps,
            prefill_tokens,
            prefill_completed,
            prefill_chunk_tokens,
            kv_defrag_trigger_ratio,
            prefix_str,
            template_capacity.chat_template_scratch_bytes,
            template_capacity.min_prefix_register_tokens,
        },
    );
    try w.print(
        "\"prefix_cache\":{{\"active\":{d},\"max_slots\":{d},\"tokens_per_template\":{d},\"min_runtime_register_tokens\":{d},\"hits\":{d},\"misses\":{d},\"load_hits\":{d},\"load_misses\":{d},\"saves\":{d},\"evictions\":{d},\"stale_deletes\":{d}}},",
        .{
            prefix_stats.active_templates,
            prefix_stats.max_templates,
            prefix_stats.tokens_per_template,
            template_capacity.min_prefix_register_tokens,
            prefix_stats.match_hits,
            prefix_stats.match_misses,
            prefix_stats.load_hits,
            prefix_stats.load_misses,
            prefix_stats.saves,
            prefix_stats.evictions,
            prefix_stats.stale_deletes,
        },
    );
    try w.print(
        "\"page_budget\":{{\"enabled\":{s},\"headroom_requests\":{d},\"page_size_tokens\":{d},\"max_inflight_requests\":{d},\"max_requests\":{d},\"max_pages_per_request\":{d},\"pool_pages\":{d},\"pool_tokens\":{d},\"free_pages\":{d},\"admitted\":{d},\"rejected\":{d},\"released\":{d},\"utilization_pct\":{d},\"reject_reasons\":{{\"slot_scan_full\":{d},\"over_capacity\":{d},\"slot_taken\":{d},\"slot_out_of_range\":{d},\"internal_error\":{d}}}}},\"admission_policy\":\"{s}\",\"service_policy\":{{\"accept_slot_scan\":\"{s}\",\"admission_slot_scan\":\"{s}\",\"prefill_placement\":\"{s}\",\"decode_order\":\"{s}\",\"prefer_incumbent_continuation\":{s}}}}}",
        .{
            page_budget_enabled_str,
            page_budget_capacity.headroom_requests,
            page_budget_capacity.page_size_tokens,
            page_budget_capacity.max_inflight_requests,
            page_budget_capacity.max_requests,
            page_budget_capacity.max_pages_per_request,
            page_budget_capacity.pool_pages,
            page_budget_capacity.poolTokens(),
            page_budget_free_pages,
            page_budget_admitted,
            page_budget_rejected,
            page_budget_released,
            page_budget_utilization_pct,
            page_budget_slot_scan_full,
            page_budget_reject_over_capacity,
            page_budget_reject_slot_taken,
            page_budget_reject_slot_out_of_range,
            page_budget_reject_internal_error,
            policy_str,
            service_policy.acceptSlotScanLabel(),
            service_policy.admissionSlotScanLabel(),
            service_policy.prefillPlacementLabel(),
            service_policy.decodeOrderLabel(),
            continuation_bias_str,
        },
    );
    const body = fbs.getWritten();

    try writeHttpOkResponse(
        stream,
        "application/json",
        body,
        .{ .connection_close = true },
    );
}

/// GET /metrics/prom — Prometheus text exposition of the same state the
/// JSON /metrics endpoints return. Content-Type is the Prometheus standard
/// `text/plain; version=0.0.4`. Each metric line ends with `\n`; there is
/// no trailing blank line. Counters and gauges are labelled per the Prom
/// conventions (`# HELP`, `# TYPE`).
/// The prefix-cache enabled gauge reflects actual runtime availability.
fn handlePromMetrics(
    stream: *const std.net.Stream,
    scheduler: *scheduler_mod.Scheduler,
    eng: *engine_mod.Engine,
    config: *const ServeConfig,
    tmpl_cache: ?*template_cache_mod.TemplateCache,
    page_budget_capacity: page_budget_contract.ServePageBudgetCapacity,
    service_policy: RequestServicePolicy,
) !void {
    const hits = @atomicLoad(u64, &grammar_cache_hits, .monotonic);
    const misses = @atomicLoad(u64, &grammar_cache_misses, .monotonic);
    const evictions = @atomicLoad(u64, &grammar_cache_evictions, .monotonic);
    const decode_steps = @atomicLoad(u64, &decode_batch_steps_total, .monotonic);
    const decode_truncations = @atomicLoad(u64, &decode_batch_truncations_total, .monotonic);
    const decode_token_stops = @atomicLoad(
        u64,
        &decode_batch_token_capacity_stops_total,
        .monotonic,
    );
    const decode_entry_stops = @atomicLoad(
        u64,
        &decode_batch_entry_capacity_stops_total,
        .monotonic,
    );
    const decode_packed_sessions = @atomicLoad(
        u64,
        &decode_batch_packed_sessions_total,
        .monotonic,
    );
    const decode_skipped_not_ready = @atomicLoad(
        u64,
        &decode_batch_skipped_not_ready_total,
        .monotonic,
    );
    const page_budget_slot_scan_full = @atomicLoad(u64, &page_budget_slot_scan_full_total, .monotonic);
    const page_budget_reject_over_capacity = @atomicLoad(u64, &page_budget_reject_over_capacity_total, .monotonic);
    const page_budget_reject_slot_taken = @atomicLoad(u64, &page_budget_reject_slot_taken_total, .monotonic);
    const page_budget_reject_slot_out_of_range = @atomicLoad(u64, &page_budget_reject_slot_out_of_range_total, .monotonic);
    const page_budget_reject_internal_error = @atomicLoad(u64, &page_budget_reject_internal_error_total, .monotonic);
    const client_disconnects = @atomicLoad(u64, &client_disconnects_total, .monotonic);
    const post_decode_sample_calls = @atomicLoad(u64, &post_decode_sample_calls_total, .monotonic);
    const post_decode_sample_ns = @atomicLoad(u64, &post_decode_sample_ns_total, .monotonic);
    const post_decode_detok_calls = @atomicLoad(u64, &post_decode_detokenize_calls_total, .monotonic);
    const post_decode_detok_ns = @atomicLoad(u64, &post_decode_detokenize_ns_total, .monotonic);
    const prefill_steps = @atomicLoad(u64, &prefill_chunk_steps_total, .monotonic);
    const prefill_tokens = @atomicLoad(u64, &prefill_chunk_tokens_total, .monotonic);
    const prefill_completed = @atomicLoad(u64, &prefill_sessions_completed_total, .monotonic);
    var active_count: usize = 0;
    for (&grammar_cache) |*entry| {
        if (entry.active) active_count += 1;
    }

    const prefix_active = tmpl_cache != null;
    const prefix_on: u8 = if (prefix_active) 1 else 0;
    const prefill_chunk_tokens = scheduler.cfg.prefill_chunk_size;
    const kv_defrag_trigger_ratio = eng.cfg.defrag_thold;
    const page_budget_on: u8 = switch (config.admission_policy) {
        .none => 0,
        .page_budget => 1,
    };
    const page_budget_metrics = if (config.admission_policy == .page_budget) scheduler.admission else null;
    const page_budget_free_pages: u32 = if (page_budget_metrics) |adm| adm.freePages() else 0;
    const page_budget_admitted: u64 = if (page_budget_metrics) |adm| adm.n_admitted else 0;
    const page_budget_rejected: u64 = if (page_budget_metrics) |adm| adm.n_rejected else 0;
    const page_budget_released: u64 = if (page_budget_metrics) |adm| adm.n_released else 0;
    const page_budget_utilization_pct: u32 = if (page_budget_metrics) |adm| adm.utilizationPct() else 0;
    const continuation_bias_str: []const u8 = if (service_policy.prefer_incumbent_continuation) "true" else "false";
    const template_capacity = template_budget.ServeTemplateCapacity.resolve(
        config.max_template_render_bytes,
        config.max_template_tokens,
        config.min_prefix_register_tokens,
    ) catch template_budget.ServeTemplateCapacity{
        .chat_template_scratch_bytes = config.max_template_render_bytes orelse template_budget.chat_template_scratch_standard_bytes,
        .prefix_cache_tokens_per_template = @max(@as(u32, 1), config.max_template_tokens),
        .min_prefix_register_tokens = config.min_prefix_register_tokens orelse template_budget.prefix_cache_runtime_register_default_tokens,
    };
    const prefix_stats = if (tmpl_cache) |tc| tc.stats() else template_cache_mod.Stats{
        .active_templates = 0,
        .max_templates = template_cache_mod.MAX_TEMPLATES,
        .tokens_per_template = template_capacity.prefix_cache_tokens_per_template,
        .match_hits = 0,
        .match_misses = 0,
        .load_hits = 0,
        .load_misses = 0,
        .saves = 0,
        .evictions = 0,
        .stale_deletes = 0,
    };

    var body_buf: [14848]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&body_buf);
    const w = fbs.writer();
    try w.print(
        "# HELP zigllm_grammar_cache_hits Total grammar cache hits since server start\n" ++
            "# TYPE zigllm_grammar_cache_hits counter\n" ++
            "zigllm_grammar_cache_hits {d}\n" ++
            "# HELP zigllm_grammar_cache_misses Total grammar cache misses\n" ++
            "# TYPE zigllm_grammar_cache_misses counter\n" ++
            "zigllm_grammar_cache_misses {d}\n" ++
            "# HELP zigllm_grammar_cache_evictions Total grammar cache LRU evictions\n" ++
            "# TYPE zigllm_grammar_cache_evictions counter\n" ++
            "zigllm_grammar_cache_evictions {d}\n" ++
            "# HELP zigllm_grammar_cache_active_slots Currently-populated cache slots\n" ++
            "# TYPE zigllm_grammar_cache_active_slots gauge\n" ++
            "zigllm_grammar_cache_active_slots {d}\n" ++
            "# HELP zigllm_grammar_cache_max_slots Cache capacity\n" ++
            "# TYPE zigllm_grammar_cache_max_slots gauge\n" ++
            "zigllm_grammar_cache_max_slots {d}\n" ++
            "# HELP zigllm_decode_batch_steps_total Total decode batch-formation attempts\n" ++
            "# TYPE zigllm_decode_batch_steps_total counter\n" ++
            "zigllm_decode_batch_steps_total {d}\n" ++
            "# HELP zigllm_decode_batch_truncations_total Decode batches that stopped at a physical batch boundary\n" ++
            "# TYPE zigllm_decode_batch_truncations_total counter\n" ++
            "zigllm_decode_batch_truncations_total {d}\n" ++
            "# HELP zigllm_decode_batch_token_capacity_stops_total Decode batches truncated by token capacity\n" ++
            "# TYPE zigllm_decode_batch_token_capacity_stops_total counter\n" ++
            "zigllm_decode_batch_token_capacity_stops_total {d}\n" ++
            "# HELP zigllm_decode_batch_entry_capacity_stops_total Decode batches truncated by entry-slot capacity\n" ++
            "# TYPE zigllm_decode_batch_entry_capacity_stops_total counter\n" ++
            "zigllm_decode_batch_entry_capacity_stops_total {d}\n" ++
            "# HELP zigllm_decode_batch_packed_sessions_total Total decode-ready sessions packed into shared batches\n" ++
            "# TYPE zigllm_decode_batch_packed_sessions_total counter\n" ++
            "zigllm_decode_batch_packed_sessions_total {d}\n" ++
            "# HELP zigllm_decode_batch_skipped_not_ready_total Candidates skipped because they were not decode-ready\n" ++
            "# TYPE zigllm_decode_batch_skipped_not_ready_total counter\n" ++
            "zigllm_decode_batch_skipped_not_ready_total {d}\n",
        .{
            hits,
            misses,
            evictions,
            active_count,
            MAX_GRAMMAR_CACHE,
            decode_steps,
            decode_truncations,
            decode_token_stops,
            decode_entry_stops,
            decode_packed_sessions,
            decode_skipped_not_ready,
        },
    );
    try w.print(
        "# HELP zigllm_client_disconnects_total Requests cleaned up after the client disconnected\n" ++
            "# TYPE zigllm_client_disconnects_total counter\n" ++
            "zigllm_client_disconnects_total {d}\n" ++
            "# HELP zigllm_post_decode_sample_calls_total Number of sampler invocations after shared decode\n" ++
            "# TYPE zigllm_post_decode_sample_calls_total counter\n" ++
            "zigllm_post_decode_sample_calls_total {d}\n" ++
            "# HELP zigllm_post_decode_sample_ns_total Host CPU nanoseconds spent in llama_sampler_sample after shared decode\n" ++
            "# TYPE zigllm_post_decode_sample_ns_total counter\n" ++
            "zigllm_post_decode_sample_ns_total {d}\n" ++
            "# HELP zigllm_post_decode_detokenize_calls_total Number of token-to-piece calls after shared decode\n" ++
            "# TYPE zigllm_post_decode_detokenize_calls_total counter\n" ++
            "zigllm_post_decode_detokenize_calls_total {d}\n" ++
            "# HELP zigllm_post_decode_detokenize_ns_total Host CPU nanoseconds spent in llama_token_to_piece after shared decode\n" ++
            "# TYPE zigllm_post_decode_detokenize_ns_total counter\n" ++
            "zigllm_post_decode_detokenize_ns_total {d}\n" ++
            "# HELP zigllm_prefill_chunk_steps_total Number of prefill chunks advanced from the serve main loop\n" ++
            "# TYPE zigllm_prefill_chunk_steps_total counter\n" ++
            "zigllm_prefill_chunk_steps_total {d}\n" ++
            "# HELP zigllm_prefill_chunk_tokens_total Prompt tokens advanced by serve-loop prefill chunking\n" ++
            "# TYPE zigllm_prefill_chunk_tokens_total counter\n" ++
            "zigllm_prefill_chunk_tokens_total {d}\n" ++
            "# HELP zigllm_prefill_sessions_completed_total Sessions whose prompt residency completed in the serve main loop\n" ++
            "# TYPE zigllm_prefill_sessions_completed_total counter\n" ++
            "zigllm_prefill_sessions_completed_total {d}\n" ++
            "# HELP zigllm_max_concurrent Effective concurrency cap\n" ++
            "# TYPE zigllm_max_concurrent gauge\n" ++
            "zigllm_max_concurrent {d}\n" ++
            "# HELP zigllm_scheduler_prefill_chunk_tokens Configured serve-mode prompt tokens advanced per scheduler step\n" ++
            "# TYPE zigllm_scheduler_prefill_chunk_tokens gauge\n" ++
            "zigllm_scheduler_prefill_chunk_tokens {d}\n" ++
            "# HELP zigllm_scheduler_kv_defrag_trigger_ratio KV fragmentation ratio that triggers compaction\n" ++
            "# TYPE zigllm_scheduler_kv_defrag_trigger_ratio gauge\n" ++
            "zigllm_scheduler_kv_defrag_trigger_ratio {d:.3}\n" ++
            "# HELP zigllm_prefix_cache_enabled 1 if the template prefix cache is on\n" ++
            "# TYPE zigllm_prefix_cache_enabled gauge\n" ++
            "zigllm_prefix_cache_enabled {d}\n",
        .{
            client_disconnects,
            post_decode_sample_calls,
            post_decode_sample_ns,
            post_decode_detok_calls,
            post_decode_detok_ns,
            prefill_steps,
            prefill_tokens,
            prefill_completed,
            page_budget_capacity.max_inflight_requests,
            prefill_chunk_tokens,
            kv_defrag_trigger_ratio,
            prefix_on,
        },
    );
    try w.print(
        "# HELP zigllm_prefix_cache_active_templates Currently-active template cache slots\n" ++
            "# TYPE zigllm_prefix_cache_active_templates gauge\n" ++
            "zigllm_prefix_cache_active_templates {d}\n" ++
            "# HELP zigllm_prefix_cache_max_slots Template cache slot capacity\n" ++
            "# TYPE zigllm_prefix_cache_max_slots gauge\n" ++
            "zigllm_prefix_cache_max_slots {d}\n" ++
            "# HELP zigllm_template_render_scratch_bytes Configured serve-mode chat-template render scratch budget in bytes\n" ++
            "# TYPE zigllm_template_render_scratch_bytes gauge\n" ++
            "zigllm_template_render_scratch_bytes {d}\n" ++
            "# HELP zigllm_prefix_cache_tokens_per_template Configured max tokens per template\n" ++
            "# TYPE zigllm_prefix_cache_tokens_per_template gauge\n" ++
            "zigllm_prefix_cache_tokens_per_template {d}\n" ++
            "# HELP zigllm_prefix_cache_min_runtime_register_tokens Smallest prompt length eligible for runtime prefix auto-registration\n" ++
            "# TYPE zigllm_prefix_cache_min_runtime_register_tokens gauge\n" ++
            "zigllm_prefix_cache_min_runtime_register_tokens {d}\n" ++
            "# HELP zigllm_prefix_cache_hits Total longest-prefix match hits\n" ++
            "# TYPE zigllm_prefix_cache_hits counter\n" ++
            "zigllm_prefix_cache_hits {d}\n" ++
            "# HELP zigllm_prefix_cache_misses Total longest-prefix match misses\n" ++
            "# TYPE zigllm_prefix_cache_misses counter\n" ++
            "zigllm_prefix_cache_misses {d}\n" ++
            "# HELP zigllm_prefix_cache_load_hits Disk seq-state loads that restored a cached template\n" ++
            "# TYPE zigllm_prefix_cache_load_hits counter\n" ++
            "zigllm_prefix_cache_load_hits {d}\n" ++
            "# HELP zigllm_prefix_cache_load_misses Disk seq-state load misses or invalidations\n" ++
            "# TYPE zigllm_prefix_cache_load_misses counter\n" ++
            "zigllm_prefix_cache_load_misses {d}\n" ++
            "# HELP zigllm_prefix_cache_saves Disk seq-state saves for cold registrations\n" ++
            "# TYPE zigllm_prefix_cache_saves counter\n" ++
            "zigllm_prefix_cache_saves {d}\n" ++
            "# HELP zigllm_prefix_cache_evictions Template cache LRU evictions\n" ++
            "# TYPE zigllm_prefix_cache_evictions counter\n" ++
            "zigllm_prefix_cache_evictions {d}\n" ++
            "# HELP zigllm_prefix_cache_stale_deletes Invalid/stale cache files deleted after verification failures\n" ++
            "# TYPE zigllm_prefix_cache_stale_deletes counter\n" ++
            "zigllm_prefix_cache_stale_deletes {d}\n" ++
            "# HELP zigllm_admission_policy_page_budget 1 if page-budget policy is active\n" ++
            "# TYPE zigllm_admission_policy_page_budget gauge\n" ++
            "zigllm_admission_policy_page_budget {d}\n" ++
            "# HELP zigllm_page_budget_headroom_requests Extra request/page headroom beyond max_inflight_requests\n" ++
            "# TYPE zigllm_page_budget_headroom_requests gauge\n" ++
            "zigllm_page_budget_headroom_requests {d}\n" ++
            "# HELP zigllm_page_budget_page_size_tokens Tokens represented by one page-budget page\n" ++
            "# TYPE zigllm_page_budget_page_size_tokens gauge\n" ++
            "zigllm_page_budget_page_size_tokens {d}\n" ++
            "# HELP zigllm_page_budget_max_inflight_requests Admission contract for request slots before headroom\n" ++
            "# TYPE zigllm_page_budget_max_inflight_requests gauge\n" ++
            "zigllm_page_budget_max_inflight_requests {d}\n" ++
            "# HELP zigllm_page_budget_max_requests Total request slots after headroom is applied\n" ++
            "# TYPE zigllm_page_budget_max_requests gauge\n" ++
            "zigllm_page_budget_max_requests {d}\n" ++
            "# HELP zigllm_page_budget_max_pages_per_request Maximum pages any one request may hold\n" ++
            "# TYPE zigllm_page_budget_max_pages_per_request gauge\n" ++
            "zigllm_page_budget_max_pages_per_request {d}\n" ++
            "# HELP zigllm_page_budget_pool_pages Total pages reserved for the page-budget pool\n" ++
            "# TYPE zigllm_page_budget_pool_pages gauge\n" ++
            "zigllm_page_budget_pool_pages {d}\n" ++
            "# HELP zigllm_page_budget_pool_tokens Total token capacity represented by the page-budget pool\n" ++
            "# TYPE zigllm_page_budget_pool_tokens gauge\n" ++
            "zigllm_page_budget_pool_tokens {d}\n" ++
            "# HELP zigllm_page_budget_free_pages Live free-page count in the page-budget pool\n" ++
            "# TYPE zigllm_page_budget_free_pages gauge\n" ++
            "zigllm_page_budget_free_pages {d}\n" ++
            "# HELP zigllm_page_budget_utilization_pct Live page-budget utilization percentage\n" ++
            "# TYPE zigllm_page_budget_utilization_pct gauge\n" ++
            "zigllm_page_budget_utilization_pct {d}\n" ++
            "# HELP zigllm_page_budget_admitted_total Requests admitted by the page-budget gate\n" ++
            "# TYPE zigllm_page_budget_admitted_total counter\n" ++
            "zigllm_page_budget_admitted_total {d}\n" ++
            "# HELP zigllm_page_budget_rejected_total Requests rejected by the page-budget gate\n" ++
            "# TYPE zigllm_page_budget_rejected_total counter\n" ++
            "zigllm_page_budget_rejected_total {d}\n" ++
            "# HELP zigllm_page_budget_released_total Admission leases released back to the page-budget pool\n" ++
            "# TYPE zigllm_page_budget_released_total counter\n" ++
            "zigllm_page_budget_released_total {d}\n" ++
            "# HELP zigllm_page_budget_reject_reason_total Page-budget rejects split by concrete reason\n" ++
            "# TYPE zigllm_page_budget_reject_reason_total counter\n" ++
            "zigllm_page_budget_reject_reason_total{{reason=\"slot_scan_full\"}} {d}\n" ++
            "zigllm_page_budget_reject_reason_total{{reason=\"over_capacity\"}} {d}\n" ++
            "zigllm_page_budget_reject_reason_total{{reason=\"slot_taken\"}} {d}\n" ++
            "zigllm_page_budget_reject_reason_total{{reason=\"slot_out_of_range\"}} {d}\n" ++
            "zigllm_page_budget_reject_reason_total{{reason=\"internal_error\"}} {d}\n",
        .{
            prefix_stats.active_templates,
            prefix_stats.max_templates,
            template_capacity.chat_template_scratch_bytes,
            prefix_stats.tokens_per_template,
            template_capacity.min_prefix_register_tokens,
            prefix_stats.match_hits,
            prefix_stats.match_misses,
            prefix_stats.load_hits,
            prefix_stats.load_misses,
            prefix_stats.saves,
            prefix_stats.evictions,
            prefix_stats.stale_deletes,
            page_budget_on,
            page_budget_capacity.headroom_requests,
            page_budget_capacity.page_size_tokens,
            page_budget_capacity.max_inflight_requests,
            page_budget_capacity.max_requests,
            page_budget_capacity.max_pages_per_request,
            page_budget_capacity.pool_pages,
            page_budget_capacity.poolTokens(),
            page_budget_free_pages,
            page_budget_utilization_pct,
            page_budget_admitted,
            page_budget_rejected,
            page_budget_released,
            page_budget_slot_scan_full,
            page_budget_reject_over_capacity,
            page_budget_reject_slot_taken,
            page_budget_reject_slot_out_of_range,
            page_budget_reject_internal_error,
        },
    );
    try w.print(
        "# HELP zigllm_service_policy_info Static serve-side service policy contract\n" ++
            "# TYPE zigllm_service_policy_info gauge\n" ++
            "zigllm_service_policy_info{{accept_slot_scan=\"{s}\",admission_slot_scan=\"{s}\",prefill_placement=\"{s}\",decode_order=\"{s}\",prefer_incumbent_continuation=\"{s}\"}} 1\n",
        .{
            service_policy.acceptSlotScanLabel(),
            service_policy.admissionSlotScanLabel(),
            service_policy.prefillPlacementLabel(),
            service_policy.decodeOrderLabel(),
            continuation_bias_str,
        },
    );
    const body_slice = fbs.getWritten();

    try writeHttpOkResponse(
        stream,
        "text/plain; version=0.0.4",
        body_slice,
        .{ .connection_close = true },
    );
}

/// Extract a human-readable model id. Preference order:
///   1. GGUF metadata key "general.name" (authoritative — what the model
///      author recorded at train time)
///   2. Basename of model path, minus .gguf extension + trailing
///      `-00001-of-NNNNN` split indices
/// Fallback is "default" so existing clients don't break if both paths
/// fail. U档, 2026-04-17.
fn deriveModelId(model_ptr: ?*c.llama_model, model_path: []const u8, out_buf: []u8) []const u8 {
    if (model_ptr) |m| {
        const key = "general.name";
        const n = c.llama_model_meta_val_str(m, key, out_buf.ptr, out_buf.len);
        if (n > 0) return out_buf[0..@intCast(n)];
    }
    // Fallback: basename without .gguf and without split suffix.
    var end = model_path.len;
    if (std.mem.endsWith(u8, model_path, ".gguf")) end -= 5;
    // Strip `-00001-of-NNNNN` split index if present (llama.cpp auto-handles
    // sibling parts via the first file).
    if (std.mem.lastIndexOf(u8, model_path[0..end], "-of-")) |ofpos| {
        // Walk back past the NNNNN before `-of-` (5 digits typical).
        var split_start = ofpos;
        while (split_start > 0 and model_path[split_start - 1] != '-') : (split_start -= 1) {}
        if (split_start > 0) split_start -= 1; // consume the dash
        end = split_start;
    }
    var start: usize = 0;
    if (std.mem.lastIndexOfScalar(u8, model_path[0..end], '/')) |slash| start = slash + 1;
    const name = model_path[start..end];
    const n = @min(name.len, out_buf.len);
    @memcpy(out_buf[0..n], name[0..n]);
    return out_buf[0..n];
}

fn handleModels(
    stream: *const std.net.Stream,
    model_ptr: ?*c.llama_model,
    model_path: []const u8,
    aliases: []const []const u8,
) !void {
    var id_buf: [256]u8 = undefined;
    const model_id = deriveModelId(model_ptr, model_path, &id_buf);
    var esc_buf: [512]u8 = undefined;
    const id_escaped = jsonEscape(model_id, &esc_buf);

    var body_buf: [4096]u8 = undefined;
    var w: usize = 0;
    // Build JSON incrementally so we can append N alias entries.
    const head = std.fmt.bufPrint(body_buf[w..], "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"local\"}}", .{id_escaped}) catch return;
    w += head.len;
    for (aliases) |alias| {
        var alias_esc_buf: [512]u8 = undefined;
        const alias_esc = jsonEscape(alias, &alias_esc_buf);
        const chunk = std.fmt.bufPrint(body_buf[w..], ",{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"local\"}}", .{alias_esc}) catch break;
        w += chunk.len;
    }
    const tail = "]}";
    if (w + tail.len <= body_buf.len) {
        @memcpy(body_buf[w .. w + tail.len], tail);
        w += tail.len;
    }
    const body = body_buf[0..w];

    try writeHttpOkResponse(
        stream,
        "application/json",
        body,
        .{ .connection_close = true },
    );
}

/// Validate request's `"model"` field against the primary id + aliases.
/// Empty/missing "model" or exact match returns true (request routes to
/// the primary engine). Unknown id returns false (caller emits 404).
/// AA档, 2026-04-17.
fn isKnownModelId(
    req_body: []const u8,
    primary_id: []const u8,
    aliases: []const []const u8,
) bool {
    const requested = findJsonTopLevelString(req_body, "model") orelse return true;
    if (requested.len == 0) return true;
    if (std.mem.eql(u8, requested, primary_id)) return true;
    for (aliases) |alias| {
        if (std.mem.eql(u8, requested, alias)) return true;
    }
    return false;
}

/// Formal output mode the server detected from the user's prompt. Each
/// mode maps to a default grammar that's both correct (well-formed output)
/// and fast (jump-forward skips structural tokens). Extend by adding a
/// variant + needle list + grammar + switch arm.
const FormalIntent = enum { none, json, sql, yaml, regex, markdown_table, python, bash, zig, html, toml, ini, csv };

/// Match any needle from `needles` against a lower-cased tail of each
/// message (last-message-first). Returns true on first match.
fn scanNeedles(
    messages: []const engine_mod.chat_template.ChatMessage,
    needles: []const []const u8,
) bool {
    var i: usize = messages.len;
    while (i > 0) {
        i -= 1;
        const content = messages[i].content;
        // 4 KB window from the tail — that's where the ask lives in real
        // chat transcripts. Bigger windows just burn cycles on context.
        var buf: [4096]u8 = undefined;
        const scan_len = @min(content.len, buf.len);
        const start = content.len - scan_len;
        for (0..scan_len) |j| {
            const ch = content[start + j];
            buf[j] = if (ch >= 'A' and ch <= 'Z') ch + 32 else ch;
        }
        const hay = buf[0..scan_len];
        for (needles) |n| {
            if (std.mem.indexOf(u8, hay, n) != null) return true;
        }
    }
    return false;
}

fn containsNeedleWithLeftBoundary(hay: []const u8, needle: []const u8) bool {
    var search_from: usize = 0;
    while (std.mem.indexOfPos(u8, hay, search_from, needle)) |idx| {
        if (idx == 0 or !std.ascii.isAlphanumeric(hay[idx - 1])) return true;
        search_from = idx + 1;
    }
    return false;
}

/// Match when any `lhs` needle and any `rhs` needle both appear inside the
/// same lower-cased message tail. Useful for intent phrases like
/// ".zig extension mentioned" + "user is asking us to write/return code".
fn scanNeedlePair(
    messages: []const engine_mod.chat_template.ChatMessage,
    lhs: []const []const u8,
    rhs: []const []const u8,
) bool {
    var i: usize = messages.len;
    while (i > 0) {
        i -= 1;
        const content = messages[i].content;
        var buf: [4096]u8 = undefined;
        const scan_len = @min(content.len, buf.len);
        const start = content.len - scan_len;
        for (0..scan_len) |j| {
            const ch = content[start + j];
            buf[j] = if (ch >= 'A' and ch <= 'Z') ch + 32 else ch;
        }
        const hay = buf[0..scan_len];

        var has_lhs = false;
        for (lhs) |needle| {
            if (std.mem.indexOf(u8, hay, needle) != null) {
                has_lhs = true;
                break;
            }
        }
        if (!has_lhs) continue;
        for (rhs) |needle| {
            if (containsNeedleWithLeftBoundary(hay, needle)) return true;
        }
    }
    return false;
}

/// Auto-detect a formal-output mode from the user's prompt. Conservative:
/// only matches phrasings where the user clearly asks for a structured
/// output. Priority: SQL > JSON (SQL phrasings like "write a SQL query"
/// are unambiguous; JSON is more common but also more likely to over-fire
/// on prompts that merely discuss JSON). When both match, we prefer the
/// more specific one.
fn detectFormalIntent(messages: []const engine_mod.chat_template.ChatMessage) FormalIntent {
    // --- PASS 1: primary-intent JSON (self-audit #4, 2026-04-17).
    // "respond in JSON", "reply with JSON", "output as JSON" — verbs that
    // UNAMBIGUOUSLY mean "your output should be JSON". These must win
    // against downstream matchers like HTML's broader "HTML snippet",
    // otherwise "Respond in JSON with an HTML snippet" fires HTML.
    // Weaker JSON phrases ("json format", "valid json") stay in PASS 2.
    const json_primary_needles = [_][]const u8{
        "respond in json",
        "respond with json",
        "reply in json",
        "reply with json",
        "return json",
        "return a json",
        "output json",
        "output a json",
        "output the response as json",
        "answer in json",
        "answer as json",
        "format as json",
        "format your response as json",
        "as a json object",
        "as a json array",
    };
    if (scanNeedles(messages, &json_primary_needles)) return .json;

    // --- PASS 2: mode-specific needles, priority-ordered.
    const sql_needles = [_][]const u8{
        "write a sql",
        "write sql",
        "return a sql",
        "return sql",
        "output sql",
        "generate sql",
        "sql query",
        "sql statement",
        "produce a sql",
        "in sql,",
        "valid sql",
        "only sql",
        "sql only",
    };
    if (scanNeedles(messages, &sql_needles)) return .sql;

    // HTML — model emits an HTML fragment. Put before YAML/JSON so
    // "respond in HTML" doesn't race with any JSON-ish matcher.
    const html_needles = [_][]const u8{
        "respond in html",
        "reply in html",
        "write html",
        "return html",
        "return an html",
        "output html",
        "output as html",
        "html snippet",
        "html fragment",
        "html format",
        "valid html",
        "html only",
        "only html",
        "as html",
        "in html format",
    };
    if (scanNeedles(messages, &html_needles)) return .html;

    // TOML — config-file output. Put before YAML: TOML and YAML share the
    // "config" shape but TOML phrasings are unambiguous.
    const toml_needles = [_][]const u8{
        "respond in toml",
        "reply in toml",
        "write toml",
        "return toml",
        "return a toml",
        "output toml",
        "output as toml",
        "toml config",
        "toml format",
        "valid toml",
        "toml only",
        "only toml",
        "as toml",
        "in toml format",
        "in toml,",
    };
    if (scanNeedles(messages, &toml_needles)) return .toml;

    // INI — classic `[section]` + `key=value` file. Simpler than TOML.
    const ini_needles = [_][]const u8{
        "write ini",
        "write an ini",
        "return ini",
        "return an ini",
        "output ini",
        "output as ini",
        "ini file",
        "ini format",
        "as ini",
        ".ini config",
        ".ini file",
        "valid ini",
        "ini only",
        "only ini",
        "in ini format",
    };
    if (scanNeedles(messages, &ini_needles)) return .ini;

    // CSV — comma-separated values. Put before YAML so "in CSV" doesn't race
    // with the "in yaml" matcher via overlap.
    const csv_needles = [_][]const u8{
        "as csv",
        "in csv",
        "comma-separated values",
        "comma separated values",
        "csv format",
        "csv rows",
        "csv output",
        "output csv",
        "output as csv",
        "return csv",
        "return a csv",
        "write csv",
        "valid csv",
        "csv only",
        "only csv",
    };
    if (scanNeedles(messages, &csv_needles)) return .csv;

    // YAML — unambiguous "yaml" mentions. Put before JSON so "output as yaml"
    // doesn't race with any JSON matcher.
    const yaml_needles = [_][]const u8{
        "respond in yaml",
        "reply in yaml",
        "return yaml",
        "return a yaml",
        "output yaml",
        "output as yaml",
        "format as yaml",
        "yaml format",
        "valid yaml",
        "yaml only",
        "only yaml",
        "as yaml",
        "in yaml format",
        "yaml output",
    };
    if (scanNeedles(messages, &yaml_needles)) return .yaml;

    // Regex — the model emits a regex literal.
    const regex_needles = [_][]const u8{
        "write a regex",
        "write regex",
        "return a regex",
        "return regex",
        "output a regex",
        "output regex",
        "regex pattern",
        "regular expression",
        "regex that matches",
        "regex only",
        "only a regex",
        "give me a regex",
        "produce a regex",
    };
    if (scanNeedles(messages, &regex_needles)) return .regex;

    // Markdown table — pipe-delimited tables with a separator row.
    const table_needles = [_][]const u8{
        "markdown table",
        "as a markdown table",
        "in a markdown table",
        "as a table",
        "pipe-delimited table",
        "format as a table",
        "format as table",
        "output a table",
        "output as table",
        "return a table",
        "return as a table",
        "table format",
        "table only",
    };
    if (scanNeedles(messages, &table_needles)) return .markdown_table;

    // Zig — prefer explicit "return code" signals. A raw ```zig fence can
    // appear in prompts that merely show input code, so require an output
    // verb when we infer from fence syntax alone.
    const zig_fence_needles = [_][]const u8{
        "```zig",
        "``` zig",
    };
    const output_request_needles = [_][]const u8{
        "respond in",
        "respond with",
        "reply in",
        "reply with",
        "return ",
        "write ",
        "output ",
        "format ",
        "wrap ",
        "give ",
        "emit ",
    };
    if (scanNeedlePair(messages, &zig_fence_needles, &output_request_needles)) return .zig;

    const zig_needles = [_][]const u8{
        "write a zig",
        "write zig",
        "zig function",
        "zig code",
        "zig snippet",
        "zig source",
        "zig program",
        "return zig",
        "output zig",
        "generate zig",
        "zig only",
        "only zig",
        "in zig,",
        "as zig",
    };
    if (scanNeedles(messages, &zig_needles)) return .zig;

    const zig_extension_needles = [_][]const u8{".zig"};
    const zig_file_action_needles = [_][]const u8{
        "write ",
        "create ",
        "generate ",
        "make ",
        "save ",
        "return ",
        "output ",
        "produce ",
        "emit ",
    };
    if (scanNeedlePair(messages, &zig_extension_needles, &zig_file_action_needles)) return .zig;

    // Python — function or script. Check before JSON since "output python"
    // overlaps on the word "output" only — needle requires "python".
    const python_needles = [_][]const u8{
        "write a python",
        "write python",
        "python function",
        "python script",
        "python code",
        "in python,",
        "return python",
        "output python",
        "generate python",
        "python only",
        "only python",
        "valid python",
        "python program",
        "python snippet",
    };
    if (scanNeedles(messages, &python_needles)) return .python;

    // Bash — shell script / one-liner.
    const bash_needles = [_][]const u8{
        "write a bash",
        "write bash",
        "bash script",
        "bash command",
        "bash one-liner",
        "shell script",
        "shell command",
        "in bash,",
        "output bash",
        "return bash",
        "bash only",
        "only bash",
        "generate bash",
        "bash snippet",
    };
    if (scanNeedles(messages, &bash_needles)) return .bash;

    // PASS 2 JSON — weaker phrases that can appear in prose about JSON
    // (e.g. "JSON format" in "Explain the history of JSON format").
    // These trigger only after all other modes have been checked, so
    // over-triggering on descriptive prompts is minimized.
    const json_needles = [_][]const u8{
        "valid json",
        "json format",
        "json only",
        "only json",
        "json output",
    };
    if (scanNeedles(messages, &json_needles)) return .json;

    return .none;
}

/// Legacy shim for the existing caller. Kept to preserve the code path
/// name used by prior commits and docs. Prefer detectFormalIntent in new
/// code.
fn detectJsonIntent(messages: []const engine_mod.chat_template.ChatMessage) bool {
    return detectFormalIntent(messages) == .json;
}

/// Parse per-request parameters from the JSON body.
fn parseRequestParams(body: []const u8) RequestParams {
    var params = RequestParams{};

    if (findJsonBoolValue(body, "\"auto_formal_intent\"")) |enabled| {
        params.auto_formal_intent = enabled;
    } else if (findJsonBoolValue(body, "\"auto_grammar\"")) |enabled| {
        params.auto_formal_intent = enabled;
    }
    if (findJsonStringValue(body, "\"grammar\"")) |grammar| {
        if (grammar.len == 0) {
            // Keep the documented "grammar: \"\"" escape hatch: no explicit
            // grammar, and auto formal-intent guessing is disabled.
            params.grammar = null;
            params.auto_formal_intent = false;
        } else {
            params.grammar = grammar;
        }
    }
    if (findJsonIntValue(body, "\"max_completion_tokens\"")) |mt| {
        params.max_tokens = @intCast(@max(1, @min(mt, 8192)));
    } else if (findJsonIntValue(body, "\"max_tokens\"")) |mt| {
        params.max_tokens = @intCast(@max(1, @min(mt, 8192)));
    }
    if (findJsonFloatValue(body, "\"temperature\"")) |t| {
        params.temperature = @max(@as(f32, 0), t);
    }
    if (findJsonIntValue(body, "\"top_k\"")) |tk| {
        params.top_k = @intCast(@max(@as(i64, 1), @min(tk, std.math.maxInt(i32))));
    }
    if (findJsonFloatValue(body, "\"top_p\"")) |tp| {
        params.top_p = std.math.clamp(tp, @as(f32, 0.0), @as(f32, 1.0));
    }
    if (findJsonIntValue(body, "\"seed\"")) |seed| {
        params.seed = @intCast(@max(@as(i64, 0), @min(seed, std.math.maxInt(u32))));
    }
    if (std.mem.indexOf(u8, body, "\"json_object\"")) |_| {
        if (std.mem.indexOf(u8, body, "\"response_format\"")) |_| {
            params.json_mode = true;
        }
    }
    // Parse `stream` field. Scan for "stream": followed by true/false
    // literal. Default remains true (legacy behaviour).
    if (std.mem.indexOf(u8, body, "\"stream\"")) |key_idx| {
        var p = key_idx + "\"stream\"".len;
        while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) : (p += 1) {}
        if (p + 5 <= body.len and std.mem.eql(u8, body[p .. p + 5], "false")) {
            params.stream = false;
        } else if (p + 4 <= body.len and std.mem.eql(u8, body[p .. p + 4], "true")) {
            params.stream = true;
        }
    }
    // Context caching API
    if (std.mem.indexOf(u8, body, "\"cache_control\"")) |_| {
        params.cache_control = true;
        if (findJsonIntValue(body, "\"ttl\"")) |ttl| {
            params.cache_ttl = @intCast(@max(1, @min(ttl, 3600)));
        }
    }
    return params;
}

/// Find a top-level JSON string value by key name.
/// Searches for "key":"value" pattern, skipping occurrences where the key
/// appears as a value (e.g., "role":"user" won't match when searching for "user" key).
fn findJsonTopLevelString(body: []const u8, key_name: []const u8) ?[]const u8 {
    // Search for "key_name" : "value" pattern
    var search_pos: usize = 0;
    while (search_pos < body.len) {
        // Find the key with quotes
        const key_start = std.mem.indexOfPos(u8, body, search_pos, "\"") orelse return null;
        const key_end = std.mem.indexOfPos(u8, body, key_start + 1, "\"") orelse return null;
        const found_key = body[key_start + 1 .. key_end];

        if (std.mem.eql(u8, found_key, key_name)) {
            // Skip whitespace and colon after the key
            var p = key_end + 1;
            while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) : (p += 1) {}
            if (p >= body.len or body[p] != '"') {
                search_pos = key_end + 1;
                continue;
            }
            p += 1;
            const val_start = p;
            while (p < body.len) : (p += 1) {
                if (body[p] == '"' and (p == 0 or body[p - 1] != '\\')) break;
            }
            return body[val_start..p];
        }
        search_pos = key_end + 1;
    }
    return null;
}

fn findJsonStringValue(body: []const u8, key: []const u8) ?[]const u8 {
    const key_pos = std.mem.indexOf(u8, body, key) orelse return null;
    const after_key = key_pos + key.len;
    var p = after_key;
    while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) : (p += 1) {}
    if (p >= body.len or body[p] != '"') return null;
    p += 1;
    const start = p;
    while (p < body.len) : (p += 1) {
        if (body[p] == '"' and (p == 0 or body[p - 1] != '\\')) break;
    }
    return body[start..p];
}

/// Decode JSON-style backslash escapes into `out_buf`. Used for fields
/// where the raw wire bytes aren't acceptable downstream — notably
/// `grammar`, where llama.cpp's GBNF parser needs real newlines.
/// Handles \n \t \r \" \\ \/ \b \f \u00XX. Any other escape is passed
/// through with the backslash stripped. Returns the decoded slice
/// inside out_buf.
fn jsonUnescape(input: []const u8, out_buf: []u8) []const u8 {
    var w: usize = 0;
    var i: usize = 0;
    while (i < input.len and w < out_buf.len) {
        const ch = input[i];
        if (ch == '\\' and i + 1 < input.len) {
            const esc = input[i + 1];
            switch (esc) {
                'n' => {
                    out_buf[w] = '\n';
                    i += 2;
                    w += 1;
                },
                't' => {
                    out_buf[w] = '\t';
                    i += 2;
                    w += 1;
                },
                'r' => {
                    out_buf[w] = '\r';
                    i += 2;
                    w += 1;
                },
                '"' => {
                    out_buf[w] = '"';
                    i += 2;
                    w += 1;
                },
                '\\' => {
                    out_buf[w] = '\\';
                    i += 2;
                    w += 1;
                },
                '/' => {
                    out_buf[w] = '/';
                    i += 2;
                    w += 1;
                },
                'b' => {
                    out_buf[w] = 0x08;
                    i += 2;
                    w += 1;
                },
                'f' => {
                    out_buf[w] = 0x0c;
                    i += 2;
                    w += 1;
                },
                'u' => {
                    // Minimal \u00XX handler for JSON control-char escapes.
                    // Surrogate pairs / full UCS-2 would need multi-byte
                    // UTF-8 emit; a grammar almost never needs those, so
                    // punt on out-of-ASCII codepoints by dropping.
                    if (i + 6 > input.len) {
                        i += 2;
                        continue;
                    }
                    const hex = input[i + 2 .. i + 6];
                    const cp = std.fmt.parseInt(u16, hex, 16) catch {
                        i += 6;
                        continue;
                    };
                    if (cp < 0x80) {
                        out_buf[w] = @intCast(cp);
                        w += 1;
                    }
                    i += 6;
                },
                else => {
                    out_buf[w] = esc;
                    i += 2;
                    w += 1;
                },
            }
        } else {
            out_buf[w] = ch;
            i += 1;
            w += 1;
        }
    }
    return out_buf[0..w];
}

fn findJsonIntValue(body: []const u8, key: []const u8) ?i64 {
    const key_pos = std.mem.indexOf(u8, body, key) orelse return null;
    const after_key = key_pos + key.len;
    var p = after_key;
    while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) : (p += 1) {}
    const start = p;
    while (p < body.len and (body[p] >= '0' and body[p] <= '9')) : (p += 1) {}
    if (p == start) return null;
    return std.fmt.parseInt(i64, body[start..p], 10) catch null;
}

fn findJsonFloatValue(body: []const u8, key: []const u8) ?f32 {
    const key_pos = std.mem.indexOf(u8, body, key) orelse return null;
    const after_key = key_pos + key.len;
    var p = after_key;
    while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) : (p += 1) {}
    const start = p;
    while (p < body.len and ((body[p] >= '0' and body[p] <= '9') or body[p] == '.' or body[p] == '-')) : (p += 1) {}
    if (p == start) return null;
    return std.fmt.parseFloat(f32, body[start..p]) catch null;
}

fn writeSseToolCallEvent(stream: *const std.net.Stream, tc: tool_detect.ToolCall) !void {
    var name_buf: [512]u8 = undefined;
    const name = jsonEscape(tc.name, name_buf[0..]);
    var payload_buf: [2048]u8 = undefined;
    const payload = std.fmt.bufPrint(
        &payload_buf,
        "{{\"name\":\"{s}\",\"arguments\":{s}}}",
        .{ name, tc.arguments },
    ) catch return;
    try writeSseEvent(stream, "tool_call", payload);
}

fn findJsonBoolValue(body: []const u8, key: []const u8) ?bool {
    const key_pos = std.mem.indexOf(u8, body, key) orelse return null;
    const after_key = key_pos + key.len;
    var p = after_key;
    while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) : (p += 1) {}
    if (p + 4 <= body.len and std.mem.eql(u8, body[p .. p + 4], "true")) return true;
    if (p + 5 <= body.len and std.mem.eql(u8, body[p .. p + 5], "false")) return false;
    return null;
}

fn formatSseTokenPayload(buffer: []u8, text: []const u8) []const u8 {
    var escaped_buf: [512]u8 = undefined;
    const escaped = jsonEscape(text, escaped_buf[0..]);
    return std.fmt.bufPrint(
        buffer,
        "{{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}",
        .{escaped},
    ) catch "";
}

fn writeSseToken(stream: *const std.net.Stream, vocab: *const c.llama_vocab, tok: c.llama_token, piece_buf: []u8) !void {
    const n = c.llama_token_to_piece(vocab, tok, piece_buf.ptr, @intCast(piece_buf.len), 0, true);
    if (n <= 0) return;
    const text = piece_buf[0..@intCast(n)];
    var payload_buf: [768]u8 = undefined;
    const payload = formatSseTokenPayload(payload_buf[0..], text);
    if (payload.len == 0) return;
    try writeSseEvent(stream, null, payload);
}

// ============================================================
// MCP (Model Context Protocol) Handler — Task 2
// ============================================================
//
// MCP is a JSON-RPC 2.0 protocol. We implement:
//   - initialize: return server capabilities
//   - tools/list: return available tools (our model = one "generate" tool)
//   - tools/call: run inference and return result
//
// This lets Claude Code (or any MCP client) delegate tasks to zigllm.

fn handleMcp(
    stream: *const std.net.Stream,
    body: []const u8,
    eng: *engine_mod.Engine,
    chat: *engine_mod.ChatTemplate,
    system_prompt: ?[]const u8,
) !void {
    // Extract id first so typed error transport can preserve correlation
    // even when method routing fails.
    const id_opt = findJsonIntValue(body, "\"id\"");

    // Extract JSON-RPC method
    const method = findJsonStringValue(body, "\"method\"") orelse {
        try sendMcpFailure(stream, null, .missing_method);
        return;
    };

    // Extract id (for JSON-RPC response)
    const id_str = id_opt orelse 0;

    if (std.mem.eql(u8, method, "initialize")) {
        try handleMcpInitialize(stream, id_str);
    } else if (std.mem.eql(u8, method, "tools/list")) {
        try handleMcpToolsList(stream, id_str);
    } else if (std.mem.eql(u8, method, "tools/call")) {
        try handleMcpToolsCall(stream, body, id_str, eng, chat, system_prompt);
    } else if (std.mem.eql(u8, method, "resources/list")) {
        try handleMcpResourcesList(stream, id_str);
    } else {
        try sendMcpFailure(stream, id_opt, .{ .method_not_found = method });
    }
}

fn handleMcpInitialize(stream: *const std.net.Stream, id: i64) !void {
    var buf: [2048]u8 = undefined;
    const result_body = std.fmt.bufPrint(&buf,
        \\{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}},"resources":{{}}}},"serverInfo":{{"name":"zigllm","version":"0.1.0"}}}}
    , .{}) catch return;
    try sendMcpResult(stream, id, result_body);
}

fn handleMcpToolsList(stream: *const std.net.Stream, id: i64) !void {
    var buf: [4096]u8 = undefined;
    const result_body = std.fmt.bufPrint(&buf,
        \\{{"tools":[{{"name":"generate","description":"Generate text using the local LLM model. Send a prompt, get a response.","inputSchema":{{"type":"object","properties":{{"prompt":{{"type":"string","description":"The prompt to send to the model"}},"max_tokens":{{"type":"integer","description":"Maximum tokens to generate (default: 512)"}},"temperature":{{"type":"number","description":"Sampling temperature (0=greedy, default: 0)"}}}},"required":["prompt"]}}}}]}}
    , .{}) catch return;
    try sendMcpResult(stream, id, result_body);
}

fn handleMcpToolsCall(
    stream: *const std.net.Stream,
    body: []const u8,
    id: i64,
    eng: *engine_mod.Engine,
    chat: *engine_mod.ChatTemplate,
    system_prompt: ?[]const u8,
) !void {
    // Extract the tool name and arguments from params
    const tool_name = findJsonStringValue(body, "\"name\"") orelse {
        try sendMcpFailure(stream, id, .missing_tool_name);
        return;
    };

    if (!std.mem.eql(u8, tool_name, "generate")) {
        try sendMcpFailure(stream, id, .unknown_tool);
        return;
    }

    // Extract the prompt from arguments
    const prompt_text = findJsonStringValue(body, "\"prompt\"") orelse {
        try sendMcpFailure(stream, id, .missing_prompt);
        return;
    };

    // Build messages and format
    var messages: [2]engine_mod.chat_template.ChatMessage = undefined;
    var n_msg: usize = 0;
    if (system_prompt) |sys| {
        messages[n_msg] = .{ .role = .system, .content = sys };
        n_msg += 1;
    }
    messages[n_msg] = .{ .role = .user, .content = prompt_text };
    n_msg += 1;

    const formatted = chat.apply(messages[0..n_msg], true) catch {
        try sendMcpFailure(stream, id, .template_failed);
        return;
    };

    var tok_buf: [4096]c.llama_token = undefined;
    const tokens = eng.tokenizeInto(formatted, &tok_buf, false) catch {
        try sendMcpFailure(stream, id, .tokenize_failed);
        return;
    };

    // Use seq_id MAX_CONCURRENT (reserved for MCP)
    const seq_id: c.llama_seq_id = MAX_CONCURRENT;
    _ = c.llama_memory_seq_rm(c.llama_get_memory(eng.ctx), seq_id, -1, -1);

    eng.prefill(seq_id, tokens, 0) catch {
        try sendMcpFailure(stream, id, .prefill_failed);
        return;
    };

    // Create sampler
    const sparams = c.llama_sampler_chain_default_params();
    const smpl = c.llama_sampler_chain_init(sparams) orelse {
        try sendMcpFailure(stream, id, .sampler_failed);
        return;
    };
    defer c.llama_sampler_free(smpl);
    c.llama_sampler_chain_add(smpl, c.llama_sampler_init_greedy());

    // Generate synchronously
    var output: [8192]u8 = undefined;
    var out_len: usize = 0;
    var tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
    var pos: c.llama_pos = @intCast(tokens.len);
    var gen_count: u32 = 0;
    const max_gen: u32 = 512;
    var piece_buf: [256]u8 = undefined;

    while (gen_count < max_gen) : (gen_count += 1) {
        if (c.llama_vocab_is_eog(eng.vocab, tok)) break;

        const n = c.llama_token_to_piece(eng.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
        if (n > 0) {
            const piece = piece_buf[0..@intCast(n)];
            if (out_len + piece.len < output.len) {
                @memcpy(output[out_len .. out_len + piece.len], piece);
                out_len += piece.len;
            }
        }

        eng.decodeOne(seq_id, tok, pos) catch break;
        pos += 1;
        tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
    }

    // Clean up seq
    _ = c.llama_memory_seq_rm(c.llama_get_memory(eng.ctx), seq_id, -1, -1);

    // JSON-escape the output
    var escaped: [16384]u8 = undefined;
    var esc_len: usize = 0;
    for (output[0..out_len]) |ch| {
        switch (ch) {
            '"' => {
                if (esc_len + 2 <= escaped.len) {
                    escaped[esc_len] = '\\';
                    esc_len += 1;
                    escaped[esc_len] = '"';
                    esc_len += 1;
                }
            },
            '\\' => {
                if (esc_len + 2 <= escaped.len) {
                    escaped[esc_len] = '\\';
                    esc_len += 1;
                    escaped[esc_len] = '\\';
                    esc_len += 1;
                }
            },
            '\n' => {
                if (esc_len + 2 <= escaped.len) {
                    escaped[esc_len] = '\\';
                    esc_len += 1;
                    escaped[esc_len] = 'n';
                    esc_len += 1;
                }
            },
            '\r' => {
                if (esc_len + 2 <= escaped.len) {
                    escaped[esc_len] = '\\';
                    esc_len += 1;
                    escaped[esc_len] = 'r';
                    esc_len += 1;
                }
            },
            else => {
                if (esc_len < escaped.len) {
                    escaped[esc_len] = ch;
                    esc_len += 1;
                }
            },
        }
    }

    // Build MCP response
    var resp_buf: [32768]u8 = undefined;
    const result_body = std.fmt.bufPrint(&resp_buf,
        \\{{"content":[{{"type":"text","text":"{s}"}}],"isError":false}}
    , .{escaped[0..esc_len]}) catch return;
    try sendMcpResult(stream, id, result_body);

    std.debug.print("[mcp] tools/call generate: {d} tokens\n", .{gen_count});
}

fn handleMcpResourcesList(stream: *const std.net.Stream, id: i64) !void {
    var buf: [512]u8 = undefined;
    const result_body = std.fmt.bufPrint(&buf,
        \\{{"resources":[]}}
    , .{}) catch return;
    try sendMcpResult(stream, id, result_body);
}

fn formatMcpErrorBody(buffer: []u8, id: ?i64, failure: McpFailure) []const u8 {
    return if (id) |request_id|
        std.fmt.bufPrint(
            buffer,
            \\{{"jsonrpc":"2.0","id":{d},"error":{{"code":"{s}","message":"{s}"}}}}
        ,
            .{ request_id, failure.codeString(), failure.message() },
        ) catch ""
    else
        std.fmt.bufPrint(
            buffer,
            \\{{"jsonrpc":"2.0","id":null,"error":{{"code":"{s}","message":"{s}"}}}}
        ,
            .{ failure.codeString(), failure.message() },
        ) catch "";
}

fn formatMcpResultBody(buffer: []u8, id: i64, result_json: []const u8) []const u8 {
    return std.fmt.bufPrint(
        buffer,
        "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{s}}}",
        .{ id, result_json },
    ) catch "";
}

fn sendMcpResult(stream: *const std.net.Stream, id: i64, result_json: []const u8) !void {
    var buf: [32768]u8 = undefined;
    const resp_body = formatMcpResultBody(buf[0..], id, result_json);
    try sendJsonResponse(stream, resp_body);
}

fn sendMcpFailure(stream: *const std.net.Stream, id: ?i64, failure: McpFailure) !void {
    var buf: [2048]u8 = undefined;
    const resp_body = formatMcpErrorBody(buf[0..], id, failure);
    try sendJsonResponse(stream, resp_body);
}

fn sendJsonResponse(stream: *const std.net.Stream, json_body: []const u8) !void {
    try writeHttpOkResponse(
        stream,
        "application/json",
        json_body,
        .{ .access_control_allow_origin = true, .connection_close = false },
    );
}

test "formal intent: zig fence plus output verb selects zig mode" {
    const messages = [_]engine_mod.chat_template.ChatMessage{
        .{
            .role = .user,
            .content = "Return the answer in a ```zig fenced block with one small helper function.",
        },
    };
    try std.testing.expectEqual(FormalIntent.zig, detectFormalIntent(messages[0..]));
}

test "formal intent: .zig file request selects zig mode" {
    const messages = [_]engine_mod.chat_template.ChatMessage{
        .{
            .role = .user,
            .content = "Write some file .zig that parses CLI args and prints them.",
        },
    };
    try std.testing.expectEqual(FormalIntent.zig, detectFormalIntent(messages[0..]));
}

test "formal intent: bare zig code fence in input does not auto-fire" {
    const messages = [_]engine_mod.chat_template.ChatMessage{
        .{
            .role = .user,
            .content = "Explain what this code does:\n```zig\nconst x: i32 = 1;\n```\nNo rewrite needed.",
        },
    };
    try std.testing.expectEqual(FormalIntent.none, detectFormalIntent(messages[0..]));
}

test "parseRequestParams: explicit auto_formal_intent false is honored" {
    const params = parseRequestParams("{\"auto_formal_intent\":false}");
    try std.testing.expect(!params.auto_formal_intent);
}

test "ParsedServeChatRequest.parse rejects requests that exceed the message budget" {
    const body =
        "{\"messages\":[" ++
        "{\"role\":\"user\",\"content\":\"one\"}," ++
        "{\"role\":\"assistant\",\"content\":\"two\"}" ++
        "]}";
    var storage: [1]engine_mod.chat_template.ChatMessage = undefined;

    try std.testing.expectError(
        error.MessageCountExceedsLimit,
        ParsedServeChatRequest.parse(body, null, storage[0..]),
    );
}

test "ParsedServeChatRequest.parse injects system prompt within the configured budget" {
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    var storage: [2]engine_mod.chat_template.ChatMessage = undefined;
    const parsed = try ParsedServeChatRequest.parse(body, "system", storage[0..]);

    try std.testing.expectEqual(@as(usize, 2), parsed.messages.len);
    try std.testing.expectEqual(engine_mod.chat_template.ChatRole.system, parsed.messages[0].role);
    try std.testing.expectEqualStrings("system", parsed.messages[0].content);
    try std.testing.expectEqual(engine_mod.chat_template.ChatRole.user, parsed.messages[1].role);
}

test "parseRequestParams: sampling overrides are parsed" {
    const params = parseRequestParams(
        "{\"temperature\":0.7,\"top_k\":128,\"top_p\":0.95,\"seed\":1234}",
    );
    try std.testing.expect(params.temperature != null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), params.temperature.?, 1e-6);
    try std.testing.expectEqual(@as(?i32, 128), params.top_k);
    try std.testing.expect(params.top_p != null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), params.top_p.?, 1e-6);
    try std.testing.expectEqual(@as(?u32, 1234), params.seed);
}

test "parseRequestParams: legacy auto_grammar alias is honored" {
    const params = parseRequestParams("{\"auto_grammar\":false}");
    try std.testing.expect(!params.auto_formal_intent);
}

test "parseRequestParams: empty grammar disables auto formal intent" {
    const params = parseRequestParams("{\"grammar\":\"\"}");
    try std.testing.expect(params.grammar == null);
    try std.testing.expect(!params.auto_formal_intent);
}

test "parseRequestParams: empty grammar wins over auto_formal_intent true" {
    const params = parseRequestParams("{\"auto_formal_intent\":true,\"grammar\":\"\"}");
    try std.testing.expect(params.grammar == null);
    try std.testing.expect(!params.auto_formal_intent);
}

test "ResolvedSamplerRecipe: zero effective temperature resolves to greedy" {
    const config: ServeConfig = .{
        .model_path = "",
        .temperature = 0,
        .top_k = 40,
        .top_p = 0.9,
        .seed = 42,
    };
    const recipe = ResolvedSamplerRecipe.resolve(.{}, &config);

    switch (recipe.strategy) {
        .greedy => {},
        .stochastic => return error.TestUnexpectedResult,
    }
}

test "ResolvedSamplerRecipe: positive temperature inherits stochastic defaults" {
    const config: ServeConfig = .{
        .model_path = "",
        .temperature = 0,
        .top_k = 40,
        .top_p = 0.9,
        .seed = 42,
    };
    const recipe = ResolvedSamplerRecipe.resolve(.{ .temperature = 0.7 }, &config);

    switch (recipe.strategy) {
        .greedy => return error.TestUnexpectedResult,
        .stochastic => |stochastic| {
            try std.testing.expectApproxEqAbs(@as(f32, 0.7), stochastic.temperature, 1e-6);
            try std.testing.expectEqual(@as(i32, 40), stochastic.top_k);
            try std.testing.expectApproxEqAbs(@as(f32, 0.9), stochastic.top_p, 1e-6);
            try std.testing.expectEqual(@as(u32, 42), stochastic.seed);
        },
    }
}

test "ResolvedSamplerRecipe: request overrides clamp before stochastic install" {
    const config: ServeConfig = .{
        .model_path = "",
        .temperature = 0.3,
        .top_k = 40,
        .top_p = 0.9,
        .seed = 42,
    };
    const recipe = ResolvedSamplerRecipe.resolve(
        .{
            .temperature = 0.8,
            .top_k = 0,
            .top_p = 1.7,
            .seed = 7,
        },
        &config,
    );

    switch (recipe.strategy) {
        .greedy => return error.TestUnexpectedResult,
        .stochastic => |stochastic| {
            try std.testing.expectApproxEqAbs(@as(f32, 0.8), stochastic.temperature, 1e-6);
            try std.testing.expectEqual(@as(i32, 1), stochastic.top_k);
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), stochastic.top_p, 1e-6);
            try std.testing.expectEqual(@as(u32, 7), stochastic.seed);
        },
    }
}
