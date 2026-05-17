// zigllm — Unified LLM runtime with speculative decoding, HTTP server, and chat.
//
// Usage:
//   zigllm [options] "prompt"             Generate text (default mode)
//   zigllm --interactive [options]        Multi-turn interactive chat
//   zigllm serve [--port PORT] [options]  HTTP server (/v1/chat/completions)
//   zigllm backends                       Show backend-route status
//   zigllm --draft PATH "prompt"          Speculative decoding
//
// Build:
//   zig build -Dbackend=ggml             Full mainline (default)
//   zig build -Dbackend=mlx              Live one-shot MLX lane
//   zig build -Dbackend=algebra          Live prompt/trace/self-test lane
//   zig build -Dbackend=iree             Metadata-only/offline scaffold
//
// Each backend build produces a self-contained binary focused on one route.

const std = @import("std");
pub const build_config = @import("config");
const backend_routes = @import("backend_routes.zig");
const allocator_policy = @import("allocator_policy.zig");
// `engine` is only wired on builds that ship the full runtime module graph
// (ggml + algebra today). MLX / IREE binaries don't need engine_mod because
// they never reach dispatchFullRuntime — their dispatchX bodies use the
// thin backend_mlx_fused / iree_backend shims. Gate the named @import so
// those builds don't fail with "no module named 'engine'".
//
// For builds without the named module, expose a tiny `engine_mod_shim` that
// has just enough of the surface (FlashAttentionMode) for Config to remain
// type-safe. None of the mlx/iree code paths actually dispatch through
// engine_mod.FlashAttentionMode at runtime.
const has_engine_mod = (build_config.backend == .ggml) or (build_config.backend == .algebra);
const engine_mod_shim = struct {
    pub const FlashAttentionMode = enum {
        auto,
        on,
        off,
        pub fn label(self: @This()) []const u8 {
            return switch (self) {
                .auto => "auto",
                .on => "on",
                .off => "off",
            };
        }
        pub fn parse(s: []const u8) ?@This() {
            if (std.mem.eql(u8, s, "auto")) return .auto;
            if (std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "true")) return .on;
            if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false")) return .off;
            return null;
        }
    };
};
const engine_mod = if (has_engine_mod) @import("engine") else engine_mod_shim;
const gpu_layer_policy = @import("runtime/gpu_layer_policy.zig");
const scheduler_budget = @import("runtime/scheduler_budget.zig");

// Backend dispatch: at comptime, select which modules to use
const is_ggml = build_config.backend == .ggml;
const is_iree = build_config.backend == .iree;

// GGML mode uses the exp 31 Engine layer with full features
// MLX mode uses the simpler backend_mlx.zig (no speculative, no serve)
// IREE mode uses compiled .vmfb models via IREE HAL runtime
const is_algebra = build_config.backend == .algebra;
const MlxBackend = if (!is_ggml and !is_iree and !is_algebra) @import("backend_mlx_fused.zig") else void;
// Route un-taken branch through a tiny stub to keep the module graph
// clean. Zig 0.15.2 still resolves module graph for both `if` branches
// even when one evaluates to `void`, so importing backend_algebra.zig
// here under is_ggml pulls its transitive relative imports into the
// wrong module. The stub avoids that. (AA档, 2026-04-18.)
// Zig 0.15.2 resolves BOTH branches of a comptime `if` when @import is
// involved, so a naive if-else would still pull in backend_algebra.zig
// under ggml and trip the module graph (generate.zig in two modules).
// Workaround: keep the top-level graph on the stub path; the real
// backend is imported only inside the algebra-only dispatch branch.
// AA档, 2026-04-18.
// Relative (not named) import — matches serve_request_spine.zig's relative
// @import("backend/iree/backend.zig"). Registering iree_backend as a named
// module triggers Zig 0.15.2's one-file-one-module rule when serve_request_spine
// is pulled into root via the analyzed-but-unreachable serve.zig branch.
const IreeBackend = if (is_iree) @import("backend/iree/backend.zig") else void;

// GGML mode modules. Two-axis gating:
//   axis 1 — backend (is_ggml):   mode only works with the ggml backend
//   axis 2 — feature flag:        toggles inclusion at compile time
//
// `@import` is comptime; branches that evaluate to `void` are never
// compiled, so `zigllm-embed` (feature_llm=false) truly doesn't pull in
// chat/generate/agent/spec code.
const feat_llm = build_config.feature_llm;
const feat_rag = build_config.feature_rag;
const feat_agent = build_config.feature_agent;
const feat_spec = build_config.feature_spec;

// has_mode_runtime: backends that wire the full ggml-like runtime module graph
// (engine + scheduler + spec + executor + retrieval + arrow-chain + ...) on
// their main_mod. Today: ggml + algebra. See buildAlgebra in build.zig.
// Speculative + eagle remain ggml-only because they reach into llama-specific
// batch/draft APIs not currently wrapped by engine_mod.
const has_mode_runtime = is_ggml or is_algebra;

const generate = if (has_mode_runtime and feat_llm) @import("modes/generate.zig") else void;
const speculative = if (is_ggml and feat_spec) @import("modes/speculative.zig") else void;
const eagle = if (is_ggml and feat_spec) @import("modes/eagle.zig") else void;
const serve = if (has_mode_runtime and feat_llm) @import("modes/serve.zig") else void;
const request_token_budget = if (has_mode_runtime and feat_llm) @import("runtime/request_token_budget.zig") else void;
const chat = if (has_mode_runtime and feat_llm) @import("modes/chat.zig") else void;
// embed CLI is the tiny one-shot CLI (dumps a vector for a text). It's
// useful in both scenarios (rag users debugging their model; llm users
// sanity-checking a model) so either feature being on pulls it in.
const embed_mode = if (has_mode_runtime and (feat_llm or feat_rag)) @import("modes/embed.zig") else void;
const serve_embed_mode = if (has_mode_runtime and feat_rag) @import("modes/serve_embed.zig") else void;
const rag_mode = if (has_mode_runtime and feat_rag) @import("modes/rag.zig") else void;
const infill_mode = if (has_mode_runtime and feat_llm) @import("modes/infill.zig") else void;
const agent = if (has_mode_runtime and feat_agent) @import("modes/agent.zig") else void;

/// Sampling / generation config (shared across modes)
pub const Config = struct {
    model_path: ?[*:0]const u8 = null,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 256,
    seed: u32 = 42,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    n_ctx: u32 = 4096,
    /// Explicit GPU layer count. `-1` means all layers. When set, this wins
    /// over `--auto-fit`.
    gpu_layers_override: ?i32 = null,
    // Speculative decoding
    draft_path: ?[*:0]const u8 = null,
    draft_max: u32 = 8,
    // EAGLE speculative decoding
    eagle_path: ?[*:0]const u8 = null,
    // Server
    port: u16 = 8080,
    /// Explicit bind address/IP literal. Hostnames are not supported here.
    /// When set, overrides --bind-all.
    bind_host: ?[]const u8 = null,
    /// Bind HTTP server to 0.0.0.0 instead of 127.0.0.1. Localhost remains
    /// the default safer choice; use --bind-all explicitly when the process
    /// should accept LAN / external traffic.
    bind_all: bool = false,
    /// Kernel accept backlog when zigllm owns the socket directly.
    listen_backlog: u31 = 128,
    /// Inherited listening socket (for systemd/launchd socket activation).
    /// When set, listener bind/backlog flags become supervisor-owned.
    listen_fd: ?std.posix.fd_t = null,
    /// Explicit SO_REUSEADDR policy for direct-bind mode. Default keeps
    /// restart behaviour friendly; inherited listeners keep supervisor-owned
    /// socket options.
    reuse_address: bool = true,
    /// Explicit SO_REUSEPORT policy for direct-bind mode.
    reuse_port: bool = false,
    /// Graceful drain window after SIGINT/SIGTERM before active requests
    /// are terminated.
    graceful_shutdown_timeout_ms: u32 = 30_000,
    // LoRA adapter
    lora_path: ?[*:0]const u8 = null,
    lora_scale: f32 = 1.0,
    // Grammar constrained sampling (BNF)
    grammar: ?[*:0]const u8 = null,
    // System prompt
    system_prompt: ?[]const u8 = null,
    // Modes
    interactive: bool = false,
    serve_mode: bool = false,
    /// Embedding/RAG HTTP server. Sibling of serve_mode — one per process,
    /// one model. Exposes /v1/embeddings and /v1/rag/*.
    serve_embed_mode: bool = false,
    rag_root: []const u8 = "./zigllm_rag",
    raw_mode: bool = false, // skip chat template
    // Agent mode
    agent_mode: bool = false,
    tools_path: ?[]const u8 = null,
    // Prefix caching (serve mode: share system prompt KV across requests)
    prefix_cache: bool = false,
    prefix_cache_root: []const u8 = "/tmp/zigllm_tmpl_cache",
    max_template_tokens: u32 = 2048,
    /// Serve-mode chat-template render scratch. Null means "use the serve
    /// default template-render contract".
    max_template_render_bytes: ?usize = null,
    /// Smallest prompt length worth auto-registering into the serve runtime
    /// prefix cache. Null means "use the serve default threshold".
    min_prefix_register_tokens: ?u32 = null,
    /// Per-session history ceiling in serve mode. Null means "follow n_ctx".
    session_capacity_tokens: ?u32 = null,
    /// Per-request total-token ceiling in serve mode. Null means "follow the
    /// resolved session capacity".
    request_total_limit_tokens: ?u32 = null,
    /// HTTP body ceiling for serve / serve-embed. Null means "use the mode's
    /// default ingress contract".
    max_http_body_bytes: ?usize = null,
    /// Chat message-count ceiling for serve mode. Null means "use the mode's
    /// default ingress contract".
    max_request_messages: ?usize = null,
    // Serve-time admission policy. "none" (default) preserves legacy
    // MAX_CONCURRENT=4 behaviour; "page-budget" enables PagedAdmission.
    admission_policy_page_budget: bool = false,
    /// Extra request-budget headroom beyond max_concurrent when
    /// `--admission-policy page-budget` is active. Null means "use the
    /// serve-mode default contract".
    page_budget_headroom_requests: ?u32 = null,
    /// KV compaction trigger expressed as fragmentation ratio. Null means
    /// "use the mode's default runtime housekeeping contract".
    kv_defrag_trigger_ratio: ?f32 = null,
    /// Serve-mode prompt residency slice size. Null means "use the serve
    /// scheduler default fairness contract".
    prefill_chunk_tokens: ?u32 = null,
    // Runtime effective cap on concurrent streams (F档, 2026-04-17).
    // Defaults to 4 for legacy behaviour; clamped to the comptime
    // MAX_CONCURRENT=16 ceiling in serve.zig. `--max-concurrent N`.
    max_concurrent: u32 = 4,
    // Decode-overhead observability toggles (2026-04-19). `null` lets the
    // ServeConfig defaults apply; any explicit value forces that value.
    // Used by the decode-overhead physical bench to isolate per-layer
    // cost without rebuilding.
    use_arrow_pipeline_override: ?bool = null,
    use_chat_lifecycle_override: ?bool = null,
    use_grammar_cache_override: ?bool = null,
    evidence_enabled_override: ?bool = null,
    // Wave mfa-rmsnorm-wiring: install the envelope-gated MFA RMSNorm
    // substitute on engine cb_eval. Default off — see
    // docs/mfa_rmsnorm_wiring_research_2026_04_19.md for the rationale.
    use_mfa_rmsnorm_override: ?bool = null,
    mfa_rmsnorm_max_abs_input_override: ?f32 = null,
    // Multi-model aliases (AA档, 2026-04-17). Each `--model-alias NAME`
    // registers an additional id for /v1/models + validates client
    // "model" fields. All route to the same primary engine today; full
    // multi-engine is future work.
    model_aliases_buf: [16][]const u8 = undefined,
    model_aliases_len: u8 = 0,
    // KV cache spill to disk
    spill_dir: ?[*:0]const u8 = null,
    // State save/load
    save_state: ?[*:0]const u8 = null,
    load_state: ?[*:0]const u8 = null,
    // Warmup (pre-load all weights to GPU)
    warmup: bool = false,
    // Auto GPU fit (auto-configure n_ctx and n_gpu_layers)
    auto_fit: bool = false,
    // Embedding extraction mode
    embed: bool = false,
    // Infill (fill-in-middle) mode
    infill: bool = false,
    prefix_text: ?[]const u8 = null,
    suffix_text: ?[]const u8 = null,
    // Algebra backend Phase 1: per-token dispatch trace.
    trace: bool = false,
    // CopySpec — session-persistent PLD context file. Multi-turn runs
    // sharing the same path accumulate n-gram history across turns.
    pld_session: ?[]const u8 = null,
    // Algebra backend self-test (standalone kernel bench, no chat).
    // Values: "mfa_gemm" (MFA fp16 GEMM through vtable).
    self_test: ?[]const u8 = null,
    self_test_m: u32 = 2048,
    self_test_n: u32 = 2048,
    self_test_k: u32 = 2048,
    self_test_iters: u32 = 20,
};

const DEFAULT_MODEL = build_config.models_root ++ "/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";

fn printHelp(f: std.fs.File) void {
    _ = f.write(
        "Usage: zigllm [options] \"prompt text\"\n" ++
            "       zigllm --interactive [options]\n" ++
            "       zigllm serve [--port PORT] [options]\n" ++
            "       zigllm backends\n" ++
            "       zigllm serve-embed --model EMBED.gguf [--port P] [--rag-root DIR]\n" ++
            "       zigllm rag ingest -c NAME -m EMBED.gguf -f FILE [--chunk-bytes N]\n" ++
            "       zigllm rag search -c NAME -m EMBED.gguf -q QUERY [-k N]\n" ++
            "                         [--mode dense|hybrid] [--explain]\n" ++
            "                         [--format text|tsv|json]  (tsv/json = fzf/jq-friendly)\n" ++
            "       zigllm rag tui    -c NAME -m EMBED.gguf       (ripgrep-speed interactive)\n" ++
            "       zigllm rag stats  -c NAME\n" ++
            "       zigllm rag delete -c NAME --doc-id ID\n" ++
            "       zigllm agent --tools tools.json [options] \"prompt\"\n" ++
            "       zigllm --embed \"text\"             Extract embeddings (CLI one-shot)\n" ++
            "       zigllm --infill --prefix \"...\" --suffix \"...\"\n" ++
            "\n" ++
            "Backend routes:\n" ++
            "       zig build -Dbackend=ggml      Full mainline (chat/serve/agent/spec)\n" ++
            "       zig build -Dbackend=mlx       Live one-shot prompt lane\n" ++
            "       zig build -Dbackend=algebra   Live prompt + trace/self-test lane\n" ++
            "       zig build -Dbackend=iree      Metadata-only/offline scaffold\n" ++
            "\n" ++
            "Scenario-specific binaries (compile-time feature flags):\n" ++
            "       zigllm-embed   (rag + embedding only; no chat/agent/spec)\n" ++
            "       zigllm-chat    (chat + agent + spec; no rag)\n" ++
            "       zigllm         (full; all features)\n" ++
            "\n" ++
            "Options:\n" ++
            "  --model PATH       Model file (GGUF for ggml, safetensors dir for mlx)\n" ++
            "  --temperature T    Sampling temperature (0 = greedy). Default: 0\n" ++
            "  --top-k K          Top-k filtering. Default: 40\n" ++
            "  --top-p P          Top-p (nucleus) filtering. Default: 0.9\n" ++
            "  --max-tokens N     Maximum tokens to generate. Default: 256\n" ++
            "  --seed S           Random seed. Default: 42\n" ++
            "  --flash-attn MODE  Flash attention policy: auto|on|off. Default: auto\n" ++
            "  --n-ctx N          Context size. Default: 4096\n" ++
            "  --gpu-layers N     Explicit GPU layer count (-1 = all layers). Overrides --auto-fit\n" ++
            "  --raw              Skip chat template (raw prompt mode)\n" ++
            "  --draft PATH       Draft model for speculative decoding\n" ++
            "  --eagle PATH       EAGLE head (safetensors) for EAGLE speculative decoding\n" ++
            "  --draft-max N      Max draft tokens per cycle. Default: 8\n" ++
            "  --lora PATH        LoRA adapter file\n" ++
            "  --lora-scale F     LoRA scale (default: 1.0)\n" ++
            "  --grammar GRAMMAR  BNF grammar for constrained sampling\n" ++
            "  --system PROMPT    System prompt (prepended to conversation)\n" ++
            "  --interactive      Multi-turn interactive chat\n" ++
            "  --port PORT        HTTP server port (with 'serve' / 'serve-embed'). Default: 8080\n" ++
            "  --bind ADDR        Bind HTTP server to an IP literal (overrides --bind-all; direct-bind only)\n" ++
            "  --bind-all         Bind HTTP server to 0.0.0.0 instead of 127.0.0.1 (ignored if --bind is set)\n" ++
            "  --listen-backlog N Kernel listen backlog for direct-bind serve modes. Default: 128\n" ++
            "  --listen-fd FD     Inherited listening socket fd (socket activation; supervisor owns bind/backlog)\n" ++
            "  --reuse-address    Enable SO_REUSEADDR for direct-bind listeners (default)\n" ++
            "  --no-reuse-address Disable SO_REUSEADDR for direct-bind listeners\n" ++
            "  --reuse-port       Enable SO_REUSEPORT for direct-bind listeners only\n" ++
            "  --graceful-timeout-ms N   Drain window after SIGINT/SIGTERM before forced close. Default: 30000\n" ++
            "  --tools PATH       Tool definitions JSON for agent mode\n" ++
            "  --prefix-cache     Enable prefix caching in serve mode (share system prompt KV)\n" ++
            "  --prefix-cache-root PATH   Directory for prefix cache files (default /tmp/zigllm_tmpl_cache)\n" ++
            "  --max-template-tokens N    Max tokens stored per prefix template (default 2048)\n" ++
            "  --max-template-render-bytes N   Serve-mode chat-template render scratch budget in bytes (default 32768)\n" ++
            "  --min-prefix-register-tokens N  Smallest prompt length eligible for runtime prefix auto-registration (default 64)\n" ++
            "  --session-capacity-tokens N   Serve-mode per-session history ceiling (default: n_ctx)\n" ++
            "  --request-total-limit-tokens N   Serve-mode prompt+completion ceiling (default: session capacity)\n" ++
            "  --max-http-body-bytes N   HTTP request body ceiling (serve default 65536; serve-embed default 4194304)\n" ++
            "  --max-request-messages N  Serve-mode chat message ceiling (default 64, hard cap 64)\n" ++
            "  --admission-policy <none|page-budget>   Serve admission policy (default none; page-budget uses Resource Algebra page pool)\n" ++
            "  --page-budget-headroom-requests N   Extra request/page headroom beyond max-concurrent when page-budget admission is active (default 2)\n" ++
            std.fmt.comptimePrint(
                "  --kv-defrag-trigger-ratio F   Trigger KV auto-defrag when fragmentation ratio exceeds F (serve/chat/agent default {d})\n",
                .{scheduler_budget.serve_kv_defrag_trigger_ratio_default},
            ) ++
            std.fmt.comptimePrint(
                "  --prefill-chunk-tokens N   Serve-mode prompt residency slice per scheduler step (default {d})\n",
                .{scheduler_budget.serve_prefill_chunk_default_tokens},
            ) ++
            "  --max-concurrent N Effective cap on concurrent streams in serve mode (default 4, max 16)\n" ++
            "  --spill-dir PATH   KV cache spill directory (for long context overflow)\n" ++
            "  --save-state PATH  Save session state to file after generation\n" ++
            "  --load-state PATH  Load session state from file before generation\n" ++
            "  --warmup           Pre-load all model weights to GPU on startup\n" ++
            "  --auto-fit         Auto-fit n_ctx and GPU layer placement for ggml load paths\n" ++
            "  --embed            Extract embedding vector from input text\n" ++
            "  --infill            Fill-in-middle mode (use with --prefix and --suffix)\n" ++
            "  --prefix TEXT      Prefix text for infill mode\n" ++
            "  --suffix TEXT      Suffix text for infill mode\n" ++
            "  -h, --help         Show this help\n" ++
            "\n" ++
            "Examples:\n" ++
            "  zigllm \"What is 2+2?\"\n" ++
            "  zigllm --model /path/to/7B.gguf \"Explain quantum computing\"\n" ++
            "  zigllm --draft /path/to/0.5B.gguf --model /path/to/7B.gguf \"def fib(n):\"\n" ++
            "  zigllm --interactive --model /path/to/model.gguf\n" ++
            "  zigllm serve --port 8090 --model /path/to/model.gguf\n" ++
            "  zigllm serve --bind-all --port 8090 --model /path/to/model.gguf\n" ++
            "  zigllm serve --listen-fd 3 --model /path/to/model.gguf\n" ++
            "  zigllm backends\n" ++
            "  zigllm serve --bind 127.0.0.1 --prefix-cache-root ./cache/prefix --model model.gguf\n" ++
            "  zigllm serve --session-capacity-tokens 8192 --request-total-limit-tokens 4096 --model model.gguf\n" ++
            "  zigllm serve-embed --bind-all --port 8091 --model embed.gguf\n" ++
            "  zigllm agent --tools tools.json --model model.gguf \"What is today's date?\"\n" ++
            "  zigllm serve --prefix-cache --system \"You are helpful\" --model model.gguf\n" ++
            "  zigllm --embed --model /path/to/model.gguf \"Hello world\"\n" ++
            "  zigllm --infill --prefix \"def fib(\" --suffix \"):\" --model model.gguf\n" ++
            "  zigllm --save-state /tmp/session.bin \"Tell me a story\"\n" ++
            "  zigllm --load-state /tmp/session.bin \"Continue the story\"\n",
    ) catch {};
}

pub fn main() !void {
    const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    var args_iter = std.process.args();
    _ = args_iter.next(); // skip argv[0]

    var arg_strs: [64][]const u8 = undefined;
    var arg_count: usize = 0;
    while (args_iter.next()) |arg| {
        if (arg_count >= 64) break;
        arg_strs[arg_count] = arg;
        arg_count += 1;
    }

    if (arg_count == 0) {
        printHelp(stdout_file);
        return;
    }

    if (std.mem.eql(u8, arg_strs[0], "backends")) {
        try backend_routes.writeOverview(stdout_file.deprecatedWriter());
        return;
    }

    // Subcommand fast-path: `zigllm rag <ingest|search|stats|delete|tui> ...`
    // Delegates all remaining argv to the rag module's own arg parser.
    if (std.mem.eql(u8, arg_strs[0], "rag")) {
        if (!(has_mode_runtime and feat_rag)) {
            _ = stdout_file.write("ERROR: rag subcommand not compiled in. Rebuild with -Dfeature-rag=true.\n") catch 0;
            return;
        }
        var debug_alloc = std.heap.DebugAllocator(.{}){};
        defer _ = debug_alloc.deinit();
        const a = debug_alloc.allocator();
        rag_mode.run(a, arg_strs[1..arg_count]) catch |e| {
            var ebuf: [256]u8 = undefined;
            const es = std.fmt.bufPrint(&ebuf, "ERROR: rag subcommand failed: {s}\n", .{@errorName(e)}) catch "ERROR: rag failed\n";
            _ = stdout_file.write(es) catch 0;
            return;
        };
        return;
    }

    var config = Config{};
    var prompt: ?[]const u8 = null;

    var i: usize = 0;
    while (i < arg_count) : (i += 1) {
        const arg = arg_strs[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            printHelp(stdout_file);
            return;
        } else if (std.mem.eql(u8, arg, "serve")) {
            config.serve_mode = true;
        } else if (std.mem.eql(u8, arg, "serve-embed")) {
            config.serve_embed_mode = true;
        } else if (std.mem.eql(u8, arg, "--rag-root")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --rag-root requires a path\n") catch 0;
                return;
            }
            config.rag_root = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "agent")) {
            config.agent_mode = true;
        } else if (std.mem.eql(u8, arg, "--tools")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --tools requires a path\n") catch 0;
                return;
            }
            config.tools_path = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--interactive") or std.mem.eql(u8, arg, "-i")) {
            config.interactive = true;
        } else if (std.mem.eql(u8, arg, "--raw")) {
            config.raw_mode = true;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --model requires a path\n") catch 0;
                return;
            }
            config.model_path = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--draft")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --draft requires a path\n") catch 0;
                return;
            }
            config.draft_path = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--temperature")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --temperature requires a value\n") catch 0;
                return;
            }
            config.temperature = std.fmt.parseFloat(f32, arg_strs[i]) catch {
                _ = stdout_file.write("ERROR: invalid temperature\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --top-k requires a value\n") catch 0;
                return;
            }
            config.top_k = std.fmt.parseInt(i32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid top-k\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --top-p requires a value\n") catch 0;
                return;
            }
            config.top_p = std.fmt.parseFloat(f32, arg_strs[i]) catch {
                _ = stdout_file.write("ERROR: invalid top-p\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--max-tokens")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --max-tokens requires a value\n") catch 0;
                return;
            }
            config.max_tokens = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid max-tokens\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --seed requires a value\n") catch 0;
                return;
            }
            config.seed = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid seed\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--flash-attn")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --flash-attn requires auto|on|off (legacy: true|false)\n") catch 0;
                return;
            }
            config.flash_attn = engine_mod.FlashAttentionMode.parse(arg_strs[i]) orelse {
                _ = stdout_file.write("ERROR: --flash-attn must be one of: auto, on, off\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--n-ctx")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --n-ctx requires a value\n") catch 0;
                return;
            }
            config.n_ctx = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid n-ctx\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--gpu-layers")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --gpu-layers requires -1 or an integer >= 0\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(i32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --gpu-layers must be -1 or an integer >= 0\n") catch 0;
                return;
            };
            if (parsed < -1) {
                _ = stdout_file.write("ERROR: --gpu-layers must be -1 or an integer >= 0\n") catch 0;
                return;
            }
            config.gpu_layers_override = parsed;
        } else if (std.mem.eql(u8, arg, "--eagle")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --eagle requires a path\n") catch 0;
                return;
            }
            config.eagle_path = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--draft-max")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --draft-max requires a value\n") catch 0;
                return;
            }
            config.draft_max = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid draft-max\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --port requires a value\n") catch 0;
                return;
            }
            config.port = std.fmt.parseInt(u16, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid port\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--bind")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --bind requires an IP literal (e.g. 127.0.0.1, 0.0.0.0, or [::1])\n") catch 0;
                return;
            }
            config.bind_host = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--bind-all")) {
            config.bind_all = true;
        } else if (std.mem.eql(u8, arg, "--listen-backlog")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --listen-backlog requires an integer > 0\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --listen-backlog must be an integer > 0\n") catch 0;
                return;
            };
            if (parsed == 0 or parsed > std.math.maxInt(u31)) {
                _ = stdout_file.write("ERROR: --listen-backlog must be in 1..2147483647\n") catch 0;
                return;
            }
            config.listen_backlog = @intCast(parsed);
        } else if (std.mem.eql(u8, arg, "--listen-fd")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --listen-fd requires a file descriptor integer\n") catch 0;
                return;
            }
            config.listen_fd = std.fmt.parseInt(std.posix.fd_t, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --listen-fd must be a file descriptor integer\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--reuse-address")) {
            config.reuse_address = true;
        } else if (std.mem.eql(u8, arg, "--no-reuse-address")) {
            config.reuse_address = false;
        } else if (std.mem.eql(u8, arg, "--reuse-port")) {
            config.reuse_port = true;
        } else if (std.mem.eql(u8, arg, "--graceful-timeout-ms")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --graceful-timeout-ms requires an integer\n") catch 0;
                return;
            }
            config.graceful_shutdown_timeout_ms = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --graceful-timeout-ms must be an integer\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--lora")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --lora requires a path\n") catch 0;
                return;
            }
            config.lora_path = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--lora-scale")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --lora-scale requires a value\n") catch 0;
                return;
            }
            config.lora_scale = std.fmt.parseFloat(f32, arg_strs[i]) catch {
                _ = stdout_file.write("ERROR: invalid lora-scale\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--grammar")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --grammar requires BNF string\n") catch 0;
                return;
            }
            config.grammar = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--system")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --system requires a prompt string\n") catch 0;
                return;
            }
            config.system_prompt = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--prefix-cache")) {
            config.prefix_cache = true;
        } else if (std.mem.eql(u8, arg, "--prefix-cache-root")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --prefix-cache-root requires a path\n") catch 0;
                return;
            }
            config.prefix_cache_root = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--max-template-tokens")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --max-template-tokens requires a value\n") catch 0;
                return;
            }
            config.max_template_tokens = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid max-template-tokens\n") catch 0;
                return;
            };
            if (config.max_template_tokens == 0) {
                _ = stdout_file.write("ERROR: --max-template-tokens must be > 0\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--max-template-render-bytes")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --max-template-render-bytes requires a value\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(usize, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --max-template-render-bytes\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --max-template-render-bytes must be > 0\n") catch 0;
                return;
            }
            config.max_template_render_bytes = parsed;
        } else if (std.mem.eql(u8, arg, "--min-prefix-register-tokens")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --min-prefix-register-tokens requires a value\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --min-prefix-register-tokens\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --min-prefix-register-tokens must be > 0\n") catch 0;
                return;
            }
            config.min_prefix_register_tokens = parsed;
        } else if (std.mem.eql(u8, arg, "--session-capacity-tokens")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --session-capacity-tokens requires a value\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --session-capacity-tokens\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --session-capacity-tokens must be > 0\n") catch 0;
                return;
            }
            config.session_capacity_tokens = parsed;
        } else if (std.mem.eql(u8, arg, "--request-total-limit-tokens")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --request-total-limit-tokens requires a value\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --request-total-limit-tokens\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --request-total-limit-tokens must be > 0\n") catch 0;
                return;
            }
            config.request_total_limit_tokens = parsed;
        } else if (std.mem.eql(u8, arg, "--max-http-body-bytes")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --max-http-body-bytes requires a value\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(usize, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --max-http-body-bytes\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --max-http-body-bytes must be > 0\n") catch 0;
                return;
            }
            config.max_http_body_bytes = parsed;
        } else if (std.mem.eql(u8, arg, "--max-request-messages")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --max-request-messages requires a value\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(usize, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --max-request-messages\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --max-request-messages must be > 0\n") catch 0;
                return;
            }
            config.max_request_messages = parsed;
        } else if (std.mem.eql(u8, arg, "--admission-policy")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --admission-policy requires a value (none|page-budget)\n") catch 0;
                return;
            }
            const v = arg_strs[i];
            if (std.mem.eql(u8, v, "none")) {
                config.admission_policy_page_budget = false;
            } else if (std.mem.eql(u8, v, "page-budget")) {
                config.admission_policy_page_budget = true;
            } else {
                _ = stdout_file.write("ERROR: --admission-policy must be one of: none, page-budget\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--page-budget-headroom-requests")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --page-budget-headroom-requests requires an integer >= 0\n") catch 0;
                return;
            }
            config.page_budget_headroom_requests = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --page-budget-headroom-requests must be an integer >= 0\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--kv-defrag-trigger-ratio")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --kv-defrag-trigger-ratio requires a finite value in (0, 1]\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseFloat(f32, arg_strs[i]) catch {
                _ = stdout_file.write("ERROR: --kv-defrag-trigger-ratio must be a finite value in (0, 1]\n") catch 0;
                return;
            };
            if (!std.math.isFinite(parsed) or parsed <= 0 or parsed > 1) {
                _ = stdout_file.write("ERROR: --kv-defrag-trigger-ratio must be a finite value in (0, 1]\n") catch 0;
                return;
            }
            config.kv_defrag_trigger_ratio = parsed;
        } else if (std.mem.eql(u8, arg, "--prefill-chunk-tokens")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --prefill-chunk-tokens requires an integer > 0\n") catch 0;
                return;
            }
            const parsed = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --prefill-chunk-tokens must be an integer > 0\n") catch 0;
                return;
            };
            if (parsed == 0) {
                _ = stdout_file.write("ERROR: --prefill-chunk-tokens must be > 0\n") catch 0;
                return;
            }
            config.prefill_chunk_tokens = parsed;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --max-concurrent requires an integer\n") catch 0;
                return;
            }
            config.max_concurrent = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: --max-concurrent must be an integer\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--use-arrow-pipeline")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --use-arrow-pipeline requires true|false\n") catch 0;
                return;
            }
            if (std.mem.eql(u8, arg_strs[i], "true")) {
                config.use_arrow_pipeline_override = true;
            } else if (std.mem.eql(u8, arg_strs[i], "false")) {
                config.use_arrow_pipeline_override = false;
            } else {
                _ = stdout_file.write("ERROR: --use-arrow-pipeline must be true|false\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--use-chat-lifecycle")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --use-chat-lifecycle requires true|false\n") catch 0;
                return;
            }
            if (std.mem.eql(u8, arg_strs[i], "true")) {
                config.use_chat_lifecycle_override = true;
            } else if (std.mem.eql(u8, arg_strs[i], "false")) {
                config.use_chat_lifecycle_override = false;
            } else {
                _ = stdout_file.write("ERROR: --use-chat-lifecycle must be true|false\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--use-grammar-cache")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --use-grammar-cache requires true|false\n") catch 0;
                return;
            }
            if (std.mem.eql(u8, arg_strs[i], "true")) {
                config.use_grammar_cache_override = true;
            } else if (std.mem.eql(u8, arg_strs[i], "false")) {
                config.use_grammar_cache_override = false;
            } else {
                _ = stdout_file.write("ERROR: --use-grammar-cache must be true|false\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--evidence-enabled")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --evidence-enabled requires true|false\n") catch 0;
                return;
            }
            if (std.mem.eql(u8, arg_strs[i], "true")) {
                config.evidence_enabled_override = true;
            } else if (std.mem.eql(u8, arg_strs[i], "false")) {
                config.evidence_enabled_override = false;
            } else {
                _ = stdout_file.write("ERROR: --evidence-enabled must be true|false\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--use-mfa-rmsnorm")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --use-mfa-rmsnorm requires true|false\n") catch 0;
                return;
            }
            if (std.mem.eql(u8, arg_strs[i], "true")) {
                config.use_mfa_rmsnorm_override = true;
            } else if (std.mem.eql(u8, arg_strs[i], "false")) {
                config.use_mfa_rmsnorm_override = false;
            } else {
                _ = stdout_file.write("ERROR: --use-mfa-rmsnorm must be true|false\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--mfa-rmsnorm-max-abs-input")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --mfa-rmsnorm-max-abs-input requires a float\n") catch 0;
                return;
            }
            if (std.fmt.parseFloat(f32, arg_strs[i])) |v| {
                config.mfa_rmsnorm_max_abs_input_override = v;
            } else |_| {
                _ = stdout_file.write("ERROR: --mfa-rmsnorm-max-abs-input must be a finite float\n") catch 0;
                return;
            }
        } else if (std.mem.eql(u8, arg, "--model-alias")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --model-alias requires a name\n") catch 0;
                return;
            }
            if (config.model_aliases_len >= config.model_aliases_buf.len) {
                _ = stdout_file.write("ERROR: too many --model-alias entries (max 16)\n") catch 0;
                return;
            }
            config.model_aliases_buf[config.model_aliases_len] = arg_strs[i];
            config.model_aliases_len += 1;
        } else if (std.mem.eql(u8, arg, "--spill-dir")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --spill-dir requires a path\n") catch 0;
                return;
            }
            config.spill_dir = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--save-state")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --save-state requires a path\n") catch 0;
                return;
            }
            config.save_state = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--load-state")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --load-state requires a path\n") catch 0;
                return;
            }
            config.load_state = @ptrCast(arg_strs[i].ptr);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            config.warmup = true;
        } else if (std.mem.eql(u8, arg, "--auto-fit")) {
            config.auto_fit = true;
        } else if (std.mem.eql(u8, arg, "--embed")) {
            config.embed = true;
        } else if (std.mem.eql(u8, arg, "--infill")) {
            config.infill = true;
        } else if (std.mem.eql(u8, arg, "--prefix")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --prefix requires text\n") catch 0;
                return;
            }
            config.prefix_text = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--suffix")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --suffix requires text\n") catch 0;
                return;
            }
            config.suffix_text = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--trace")) {
            config.trace = true;
        } else if (std.mem.eql(u8, arg, "--pld-session")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --pld-session requires a path\n") catch 0;
                return;
            }
            config.pld_session = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--self-test")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --self-test requires a name (e.g. mfa_gemm)\n") catch 0;
                return;
            }
            config.self_test = arg_strs[i];
        } else if (std.mem.eql(u8, arg, "--self-test-m")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --self-test-m requires a value\n") catch 0;
                return;
            }
            config.self_test_m = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --self-test-m\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--self-test-n")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --self-test-n requires a value\n") catch 0;
                return;
            }
            config.self_test_n = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --self-test-n\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--self-test-k")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --self-test-k requires a value\n") catch 0;
                return;
            }
            config.self_test_k = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --self-test-k\n") catch 0;
                return;
            };
        } else if (std.mem.eql(u8, arg, "--self-test-iters")) {
            i += 1;
            if (i >= arg_count) {
                _ = stdout_file.write("ERROR: --self-test-iters requires a value\n") catch 0;
                return;
            }
            config.self_test_iters = std.fmt.parseInt(u32, arg_strs[i], 10) catch {
                _ = stdout_file.write("ERROR: invalid --self-test-iters\n") catch 0;
                return;
            };
        } else if (std.mem.startsWith(u8, arg, "-")) {
            _ = stdout_file.write("ERROR: unknown option: ") catch 0;
            _ = stdout_file.write(arg) catch 0;
            _ = stdout_file.write("\n") catch 0;
            return;
        } else {
            prompt = arg;
        }
    }

    const mode = selectedRequestMode(config);
    const compiled_backend = backend_routes.compiledBackend();
    if (!backend_routes.supportsMode(compiled_backend, mode)) {
        try backend_routes.writeUnsupportedMode(stdout_file.deprecatedWriter(), compiled_backend, mode);
        return;
    }

    // Dispatch
    if (is_ggml) {
        return dispatchFullRuntime(config, prompt);
    } else if (is_iree) {
        return dispatchIree(config, prompt, stdout_file);
    } else if (is_algebra) {
        return dispatchAlgebra(config, prompt, stdout_file);
    } else {
        return dispatchMlx(config, prompt, stdout_file);
    }
}

fn selectedRequestMode(config: Config) backend_routes.RequestMode {
    if (config.self_test != null) return .self_test;
    if (config.agent_mode) return .agent;
    if (config.serve_mode) return .serve;
    if (config.serve_embed_mode) return .serve_embed;
    if (config.embed) return .embed;
    if (config.infill) return .infill;
    if (config.interactive) return .interactive;
    if (config.draft_path != null or config.eagle_path != null) return .speculative;
    return .generate;
}

/// Shared dispatcher for any backend that wires the full ggml-like runtime
/// module graph on main_mod (i.e. `has_mode_runtime == true` above). Selects
/// allocator tier then delegates to dispatchFullRuntimeWithAllocator, which
/// is the original dispatchGgmlWithAllocator body — unchanged, now reused
/// by the algebra backend's serve/chat/agent/etc lanes.
fn dispatchFullRuntime(config: Config, prompt: ?[]const u8) !void {
    const mode = selectedRequestMode(config);
    const tier = allocator_policy.rootAllocatorTierForMode(mode);

    switch (tier) {
        .debug_diagnostic => {
            var debug_alloc = std.heap.DebugAllocator(.{}){};
            defer _ = debug_alloc.deinit();
            return dispatchFullRuntimeWithAllocator(debug_alloc.allocator(), config, prompt);
        },
        .service_root => {
            std.debug.print(
                "[alloc] {s} root allocator = {s}; request-local allocator remains a follow-up seam and hot path stays alloc-free\n",
                .{ backend_routes.modeName(mode), allocator_policy.tierName(tier) },
            );
            return dispatchFullRuntimeWithAllocator(allocator_policy.serviceRootAllocator(), config, prompt);
        },
    }
}

fn dispatchFullRuntimeWithAllocator(alloc: std.mem.Allocator, config: Config, prompt: ?[]const u8) !void {
    const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Resolve model path: explicit flag, or default
    const model_path_z: [:0]const u8 = if (config.model_path) |p|
        std.mem.sliceTo(p, 0)
    else
        DEFAULT_MODEL;

    if (config.agent_mode) {
        const user_prompt = prompt orelse {
            _ = stdout_file.write("ERROR: agent mode requires a prompt\n") catch 0;
            return;
        };
        const tools_path = config.tools_path orelse {
            _ = stdout_file.write("ERROR: agent mode requires --tools path\n") catch 0;
            return;
        };
        if (comptime !feat_agent) {
            _ = stdout_file.write("ERROR: agent mode compiled out (-Dfeature-agent=false)\n") catch 0;
            return;
        }
        try agent.run(alloc, user_prompt, .{
            .model_path = model_path_z,
            .tools_path = tools_path,
            .temperature = config.temperature,
            .top_k = config.top_k,
            .top_p = config.top_p,
            .max_tokens = config.max_tokens,
            .seed = config.seed,
            .n_ctx = config.n_ctx,
            .auto_fit = config.auto_fit,
            .gpu_layers_override = config.gpu_layers_override,
            .flash_attn = config.flash_attn,
            .system_prompt = config.system_prompt,
            .kv_defrag_trigger_ratio = config.kv_defrag_trigger_ratio,
        });
    } else if (config.serve_mode) {
        if (comptime !feat_llm) {
            _ = stdout_file.write("ERROR: serve mode compiled out (-Dfeature-llm=false)\n") catch 0;
            return;
        }
        const gpu_placement_request = gpu_layer_policy.GpuPlacementRequest.fromLegacyFlags(
            config.n_ctx,
            config.auto_fit,
            config.gpu_layers_override,
        );
        const serve_token_capacity = if (gpu_placement_request.usesAutoFit())
            null
        else
            request_token_budget.ServeTokenCapacity.resolve(
                config.n_ctx,
                config.session_capacity_tokens,
                config.request_total_limit_tokens,
            ) catch |e| switch (e) {
                error.SessionCapacityExceedsEngineContext => {
                    _ = stdout_file.write("ERROR: --session-capacity-tokens must be <= --n-ctx in serve mode.\n") catch 0;
                    return;
                },
                error.RequestTotalLimitExceedsSessionCapacity => {
                    _ = stdout_file.write("ERROR: --request-total-limit-tokens must be <= the resolved session capacity in serve mode.\n") catch 0;
                    return;
                },
            };
        serve.run(alloc, .{
            .model_path = model_path_z,
            .port = config.port,
            .bind_host = config.bind_host,
            .bind_all = config.bind_all,
            .listen_backlog = config.listen_backlog,
            .listen_fd = config.listen_fd,
            .reuse_address = config.reuse_address,
            .reuse_port = config.reuse_port,
            .graceful_shutdown_timeout_ms = config.graceful_shutdown_timeout_ms,
            .n_ctx = config.n_ctx,
            .auto_fit = config.auto_fit,
            .gpu_layers_override = config.gpu_layers_override,
            .temperature = config.temperature,
            .top_k = config.top_k,
            .top_p = config.top_p,
            .seed = config.seed,
            .flash_attn = config.flash_attn,
            .system_prompt = config.system_prompt,
            .prefix_cache = config.prefix_cache,
            .prefix_cache_root = config.prefix_cache_root,
            .max_template_tokens = config.max_template_tokens,
            .max_template_render_bytes = config.max_template_render_bytes,
            .min_prefix_register_tokens = config.min_prefix_register_tokens,
            .session_capacity_tokens = if (serve_token_capacity) |tc| tc.session_capacity_tokens else config.session_capacity_tokens,
            .request_total_limit_tokens = if (serve_token_capacity) |tc| tc.request_total_limit_tokens else config.request_total_limit_tokens,
            .max_http_body_bytes = config.max_http_body_bytes,
            .max_request_messages = config.max_request_messages,
            .warmup = config.warmup,
            .lora_path = config.lora_path,
            .lora_scale = config.lora_scale,
            .admission_policy = if (config.admission_policy_page_budget) .page_budget else .none,
            .page_budget_headroom_requests = config.page_budget_headroom_requests,
            .kv_defrag_trigger_ratio = config.kv_defrag_trigger_ratio,
            .prefill_chunk_tokens = config.prefill_chunk_tokens,
            .max_concurrent = config.max_concurrent,
            .model_aliases = config.model_aliases_buf[0..config.model_aliases_len],
            .use_arrow_pipeline = config.use_arrow_pipeline_override orelse true,
            .evidence_enabled = config.evidence_enabled_override orelse true,
            .use_chat_lifecycle = config.use_chat_lifecycle_override orelse true,
            .use_grammar_cache = config.use_grammar_cache_override orelse true,
            .use_mfa_rmsnorm = config.use_mfa_rmsnorm_override orelse false,
            .mfa_rmsnorm_max_abs_input = config.mfa_rmsnorm_max_abs_input_override,
        }) catch |e| switch (e) {
            error.InvalidIPAddressFormat => {
                _ = stdout_file.write("ERROR: --bind must be an IP literal, not a hostname. Use e.g. 127.0.0.1, 0.0.0.0, or [::1].\n") catch 0;
                return;
            },
            error.SessionCapacityExceedsEngineContext => {
                _ = stdout_file.write("ERROR: --session-capacity-tokens must be <= --n-ctx in serve mode.\n") catch 0;
                return;
            },
            error.RequestTotalLimitExceedsSessionCapacity => {
                _ = stdout_file.write("ERROR: --request-total-limit-tokens must be <= the resolved session capacity in serve mode.\n") catch 0;
                return;
            },
            error.ChatHttpBodyLimitMustBePositive => {
                _ = stdout_file.write("ERROR: --max-http-body-bytes must be > 0 in serve mode.\n") catch 0;
                return;
            },
            error.ChatHttpBodyLimitExceedsHardCap => {
                _ = stdout_file.write("ERROR: --max-http-body-bytes exceeds the serve-mode hard cap (65536).\n") catch 0;
                return;
            },
            error.ChatMessageLimitMustBePositive => {
                _ = stdout_file.write("ERROR: --max-request-messages must be > 0 in serve mode.\n") catch 0;
                return;
            },
            error.ChatMessageLimitExceedsHardCap => {
                _ = stdout_file.write("ERROR: --max-request-messages exceeds the serve-mode hard cap (64).\n") catch 0;
                return;
            },
            error.TemplateScratchBytesMustBePositive => {
                _ = stdout_file.write("ERROR: --max-template-render-bytes must be > 0 in serve mode.\n") catch 0;
                return;
            },
            error.PrefixCacheTokensPerTemplateMustBePositive => {
                _ = stdout_file.write("ERROR: --max-template-tokens must be > 0 in serve mode.\n") catch 0;
                return;
            },
            error.PrefixRegisterThresholdMustBePositive => {
                _ = stdout_file.write("ERROR: --min-prefix-register-tokens must be > 0 in serve mode.\n") catch 0;
                return;
            },
            error.PrefillChunkTokensMustBePositive => {
                _ = stdout_file.write("ERROR: --prefill-chunk-tokens must be > 0 in serve mode.\n") catch 0;
                return;
            },
            error.PrefillChunkTokensExceedsSessionCapacity => {
                _ = stdout_file.write("ERROR: --prefill-chunk-tokens must be <= the resolved session capacity in serve mode.\n") catch 0;
                return;
            },
            error.KvDefragTriggerRatioMustBeFinite,
            error.KvDefragTriggerRatioMustBePositive,
            error.KvDefragTriggerRatioExceedsOne,
            => {
                _ = stdout_file.write("ERROR: --kv-defrag-trigger-ratio must be a finite value in (0, 1].\n") catch 0;
                return;
            },
            else => return e,
        };
    } else if (config.serve_embed_mode) {
        if (comptime !feat_rag) {
            _ = stdout_file.write("ERROR: serve-embed compiled out (-Dfeature-rag=false)\n") catch 0;
            return;
        }
        serve_embed_mode.run(alloc, .{
            .model_path = model_path_z,
            .port = config.port,
            .bind_host = config.bind_host,
            .bind_all = config.bind_all,
            .listen_backlog = config.listen_backlog,
            .listen_fd = config.listen_fd,
            .reuse_address = config.reuse_address,
            .reuse_port = config.reuse_port,
            .graceful_shutdown_timeout_ms = config.graceful_shutdown_timeout_ms,
            .n_ctx = config.n_ctx,
            .auto_fit = config.auto_fit,
            .gpu_layers_override = config.gpu_layers_override,
            .flash_attn = config.flash_attn,
            .max_http_body_bytes = config.max_http_body_bytes,
            .rag_root = config.rag_root,
        }) catch |e| switch (e) {
            error.InvalidIPAddressFormat => {
                _ = stdout_file.write("ERROR: --bind must be an IP literal, not a hostname. Use e.g. 127.0.0.1, 0.0.0.0, or [::1].\n") catch 0;
                return;
            },
            error.EmbedHttpBodyLimitMustBePositive => {
                _ = stdout_file.write("ERROR: --max-http-body-bytes must be > 0 in serve-embed mode.\n") catch 0;
                return;
            },
            error.EmbedHttpBodyLimitExceedsHardCap => {
                _ = stdout_file.write("ERROR: --max-http-body-bytes exceeds the serve-embed hard cap (4194304).\n") catch 0;
                return;
            },
            else => return e,
        };
    } else if (config.embed) {
        if (comptime !(feat_llm or feat_rag)) {
            _ = stdout_file.write("ERROR: --embed compiled out (both feature-llm and feature-rag disabled)\n") catch 0;
            return;
        }
        // Embedding extraction mode
        const user_prompt = prompt orelse {
            _ = stdout_file.write("ERROR: --embed requires input text\n") catch 0;
            return;
        };
        try embed_mode.run(alloc, user_prompt, .{
            .model_path = model_path_z,
            .n_ctx = config.n_ctx,
            .auto_fit = config.auto_fit,
            .gpu_layers_override = config.gpu_layers_override,
            .flash_attn = config.flash_attn,
        });
    } else if (config.infill) {
        // Fill-in-middle mode
        const prefix_text = config.prefix_text orelse {
            _ = stdout_file.write("ERROR: --infill requires --prefix text\n") catch 0;
            return;
        };
        const suffix_text = config.suffix_text orelse {
            _ = stdout_file.write("ERROR: --infill requires --suffix text\n") catch 0;
            return;
        };
        if (comptime !feat_llm) {
            _ = stdout_file.write("ERROR: --infill compiled out (-Dfeature-llm=false)\n") catch 0;
            return;
        }
        try infill_mode.run(alloc, prefix_text, suffix_text, .{
            .model_path = model_path_z,
            .temperature = config.temperature,
            .max_tokens = config.max_tokens,
            .seed = config.seed,
            .n_ctx = config.n_ctx,
            .auto_fit = config.auto_fit,
            .gpu_layers_override = config.gpu_layers_override,
            .flash_attn = config.flash_attn,
        });
    } else if (config.interactive) {
        if (comptime !feat_llm) {
            _ = stdout_file.write("ERROR: --interactive compiled out (-Dfeature-llm=false)\n") catch 0;
            return;
        }
        try chat.run(alloc, .{
            .model_path = model_path_z,
            .temperature = config.temperature,
            .top_k = config.top_k,
            .top_p = config.top_p,
            .max_tokens = config.max_tokens,
            .seed = config.seed,
            .n_ctx = config.n_ctx,
            .auto_fit = config.auto_fit,
            .gpu_layers_override = config.gpu_layers_override,
            .flash_attn = config.flash_attn,
            .system_prompt = config.system_prompt,
            .kv_defrag_trigger_ratio = config.kv_defrag_trigger_ratio,
        });
    } else if (config.draft_path != null and config.eagle_path != null) {
        if (comptime is_ggml and feat_spec) {
            // Cascaded speculative decoding: PLD -> EAGLE -> Classical draft -> Plain
            const user_prompt = prompt orelse {
                _ = stdout_file.write("ERROR: speculative mode requires a prompt\n") catch 0;
                return;
            };
            const draft_z: [:0]const u8 = std.mem.sliceTo(config.draft_path.?, 0);
            const eagle_z: [:0]const u8 = std.mem.sliceTo(config.eagle_path.?, 0);
            try speculative.run(alloc, user_prompt, .{
                .target_path = model_path_z,
                .draft_path = draft_z,
                .eagle_path = eagle_z,
                .temperature = config.temperature,
                .max_tokens = config.max_tokens,
                .draft_max = config.draft_max,
                .n_ctx = config.n_ctx,
                .auto_fit = config.auto_fit,
                .gpu_layers_override = config.gpu_layers_override,
                .flash_attn = config.flash_attn,
                .chat_mode = !config.raw_mode,
                .system_prompt = config.system_prompt,
                .grammar = config.grammar,
                .pld_session = config.pld_session,
            });
        } else {
            _ = stdout_file.write(if (comptime is_ggml)
                "ERROR: speculative decoding compiled out (-Dfeature-spec=false)\n"
            else
                "ERROR: speculative decoding only available on -Dbackend=ggml today.\n") catch 0;
            return;
        }
    } else if (config.eagle_path != null) {
        if (comptime is_ggml and feat_spec) {
            // EAGLE-only speculative decoding
            const user_prompt = prompt orelse {
                _ = stdout_file.write("ERROR: eagle mode requires a prompt\n") catch 0;
                return;
            };
            const eagle_z: [:0]const u8 = std.mem.sliceTo(config.eagle_path.?, 0);
            try eagle.run(alloc, user_prompt, .{
                .target_path = model_path_z,
                .eagle_path = eagle_z,
                .temperature = config.temperature,
                .max_tokens = config.max_tokens,
                .draft_max = config.draft_max,
                .n_ctx = config.n_ctx,
                .auto_fit = config.auto_fit,
                .gpu_layers_override = config.gpu_layers_override,
                .flash_attn = config.flash_attn,
                .chat_mode = !config.raw_mode,
                .system_prompt = config.system_prompt,
            });
        } else {
            _ = stdout_file.write(if (comptime is_ggml)
                "ERROR: EAGLE decoding compiled out (-Dfeature-spec=false)\n"
            else
                "ERROR: EAGLE speculative decoding only available on -Dbackend=ggml today.\n") catch 0;
            return;
        }
    } else if (config.draft_path != null) {
        if (comptime is_ggml and feat_spec) {
            // Classical speculative decoding (no EAGLE)
            const user_prompt = prompt orelse {
                _ = stdout_file.write("ERROR: speculative mode requires a prompt\n") catch 0;
                return;
            };
            const draft_z: [:0]const u8 = std.mem.sliceTo(config.draft_path.?, 0);
            try speculative.run(alloc, user_prompt, .{
                .target_path = model_path_z,
                .draft_path = draft_z,
                .temperature = config.temperature,
                .max_tokens = config.max_tokens,
                .draft_max = config.draft_max,
                .n_ctx = config.n_ctx,
                .auto_fit = config.auto_fit,
                .flash_attn = config.flash_attn,
                .chat_mode = !config.raw_mode,
                .system_prompt = config.system_prompt,
                .grammar = config.grammar,
                .pld_session = config.pld_session,
            });
        } else {
            _ = stdout_file.write(if (comptime is_ggml)
                "ERROR: speculative decoding compiled out (-Dfeature-spec=false)\n"
            else
                "ERROR: speculative decoding only available on -Dbackend=ggml today.\n") catch 0;
            return;
        }
    } else {
        if (comptime !feat_llm) {
            _ = stdout_file.write("ERROR: generate/chat compiled out (-Dfeature-llm=false). Try `zigllm rag` subcommands or `zigllm serve-embed`.\n") catch 0;
            return;
        }
        // Default: generate
        const user_prompt = prompt orelse {
            _ = stdout_file.write("ERROR: no prompt provided\n") catch 0;
            return;
        };
        try generate.run(alloc, user_prompt, .{
            .model_path = model_path_z,
            .temperature = config.temperature,
            .top_k = config.top_k,
            .top_p = config.top_p,
            .max_tokens = config.max_tokens,
            .seed = config.seed,
            .n_ctx = config.n_ctx,
            .flash_attn = config.flash_attn,
            .gpu_layers_override = config.gpu_layers_override,
            .chat_mode = !config.raw_mode,
            .lora_path = config.lora_path,
            .lora_scale = config.lora_scale,
            .grammar = config.grammar,
            .system_prompt = config.system_prompt,
            .warmup = config.warmup,
            .save_state = config.save_state,
            .load_state = config.load_state,
            .auto_fit = config.auto_fit,
        });
    }
}

fn dispatchIree(_: Config, prompt: ?[]const u8, stdout_file: std.fs.File) !void {
    // IREE backend: compiled .vmfb model execution
    // Currently a metadata-only route until the runtime is linked.
    const user_prompt = prompt orelse {
        _ = stdout_file.write("ERROR: no prompt provided\n") catch 0;
        return;
    };
    _ = stdout_file.write("IREE backend: ") catch 0;
    _ = stdout_file.write(user_prompt) catch 0;
    _ = stdout_file.write("\n") catch 0;

    // When IREE is linked, this will:
    //   1. Load .vmfb model via IreeBackend.init()
    //   2. Tokenize input (needs a separate tokenizer, e.g., sentencepiece)
    //   3. Run forward passes
    //   4. Sample and stream output
    _ = stdout_file.write("ERROR: IREE backend is metadata-only today; runtime execution is not yet linked.\n") catch 0;
    _ = stdout_file.write("  Run `zigllm backends` for the current route matrix.\n") catch 0;
    _ = stdout_file.write("  Build IREE runtime first, then link in build.zig.\n") catch 0;
    _ = stdout_file.write("  Model compilation: python3 tools/compile_model.py --model Qwen2.5-7B --output model.vmfb\n") catch 0;
}

fn dispatchAlgebra(config: Config, prompt: ?[]const u8, stdout_file: std.fs.File) !void {
    if (comptime is_algebra) {
        const algebra = @import("backend_algebra.zig");

        // Mode 1: --self-test microbench. Stays algebra-native (the MFA
        // kernel-vtable lane is the whole point of self-test).
        if (config.self_test) |name| {
            if (!std.mem.eql(u8, name, "mfa_gemm")) {
                _ = stdout_file.write("ERROR: algebra --self-test currently supports only `mfa_gemm`\n") catch 0;
                return;
            }
            try algebra.runSelfTestMfaGemm(
                config.self_test_m,
                config.self_test_n,
                config.self_test_k,
                config.self_test_iters,
            );
            return;
        }

        // Mode 2: full-runtime modes (serve / chat / agent / embed / infill /
        // speculative) delegate to the shared dispatchFullRuntime body.
        // These paths use engine_mod + scheduler_mod + etc. which are now
        // wired on the algebra main_mod (see buildAlgebra in build.zig).
        // See docs/algebra_endgame_research_2026_04_19.md §4.3.
        if (config.self_test == null and (config.serve_mode or config.serve_embed_mode or
            config.interactive or config.agent_mode or config.embed or config.infill))
        {
            return dispatchFullRuntime(config, prompt);
        }

        // Mode 3: explicit --trace flag triggers the algebra-native one-shot
        // lane (dispatch plan print + MFA RMSNorm probe). Preserves the
        // compiler-pipeline demo storytelling for users who want it.
        if (config.trace) {
            const user_prompt = prompt orelse {
                _ = stdout_file.write("ERROR: no prompt provided\n") catch 0;
                return;
            };

            const algebra_config = algebra.Config{
                .model_path = config.model_path,
                .temperature = config.temperature,
                .top_k = config.top_k,
                .top_p = config.top_p,
                .max_tokens = config.max_tokens,
                .seed = config.seed,
                .trace = config.trace,
            };

            var backend = try algebra.init(algebra_config);
            defer backend.deinit();
            try backend.chat(user_prompt, algebra_config);
            return;
        }

        // Mode 4 (default): plain `zigllm "prompt"` without --trace uses the
        // shared full-runtime path's generate lane, so the output matches
        // the ggml backend byte-for-byte (same llama_decode, same sampler).
        // Users who want algebra-specific plan print + probe opt in via
        // --trace (Mode 3 above).
        return dispatchFullRuntime(config, prompt);
    }

    _ = stdout_file.write("ERROR: algebra backend is not linked in this build\n") catch 0;
}

fn dispatchMlx(config: Config, prompt: ?[]const u8, stdout_file: std.fs.File) !void {
    // MLX backend: simple generate only (no speculative, no serve, no chat)
    const user_prompt = prompt orelse {
        _ = stdout_file.write("ERROR: no prompt provided\n") catch 0;
        return;
    };

    const mlx_config = MlxBackend.Config{
        .model_path = config.model_path,
        .temperature = config.temperature,
        .top_k = config.top_k,
        .top_p = config.top_p,
        .max_tokens = config.max_tokens,
        .seed = config.seed,
    };

    var backend = MlxBackend.init(mlx_config) catch {
        _ = stdout_file.write("ERROR: mlx backend init failed\n") catch 0;
        return;
    };
    defer backend.deinit();

    backend.chat(user_prompt, mlx_config) catch {
        _ = stdout_file.write("ERROR: generation failed\n") catch 0;
        return;
    };
}
