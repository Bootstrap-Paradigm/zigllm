# zigllm architecture

High-level map of the zigllm runtime. Read this first if you're new.

## One-line summary

A Zig-native LLM runtime that borrows llama.cpp's mature kernels while
adding its own scheduler, HTTP server, grammar layer, and a Phase-1
kernel-algebra compiler for Metal.

## Binaries

```
zig-out/bin/
  zigllm              # main entry: chat, serve, embed, infill, agent, ...
  zigllm-bench        # unified dispatcher for all benchmarks
  zigllm-calibrate    # CostStore seeder for the kernel algebra compiler
  algebra-selftest    # per-kernel micro-bench + model plan tool
  + ~22 standalone witness/evidence binaries for the compiler
```

Each is a single binary, no Python or Node runtime deps at serve time.

## Backends (comptime selected)

`zig build -Dbackend=<backend>`:

| backend | role | default |
|---|---|---|
| `ggml` | llama.cpp + ggml kernels (Metal/CUDA/CPU) | ✓ |
| `mlx` | MLX-C (safetensors, Apple Silicon) | |
| `algebra` | kernel-algebra vtable (Phase 1: delegates to ggml; Phase 2 adds MFA substitution) | |
| `iree` | IREE HAL runtime (cross-platform .vmfb) | |

`-Dbackend=algebra` routes every decode token through the kernel vtable
in `src/kernel_vtable.zig`. Real per-op MFA substitution is Phase 2 work
(not yet in the decode path; see `docs/ALGEBRA_BACKEND_PHASE1_STATE.md`).

## Layered structure

```
┌──────────────────────────────────────────────────┐
│  HTTP server (src/modes/serve.zig)               │
│  - /v1/chat/completions (OpenAI-compatible)      │
│  - stream=false / stream=true paths              │
│  - auto-grammar detection (12 formal modes)      │
│  - admission + backpressure (503 Retry-After)    │
│  - /metrics/* observability                      │
├──────────────────────────────────────────────────┤
│  Scheduler (src/scheduler/)                      │
│  - SessionPool (seq_id + n_past + tokens)        │
│  - BatchBuilder (decode frontier + prompt residency chunks) │
│  - Template cache (prefix reuse via seq_cp)      │
│  - Grammar cache (compile-once, clone per-req)   │
│  - PagedAdmission (opt-in resource algebra gate) │
├──────────────────────────────────────────────────┤
│  Engine (src/engine/engine.zig)                  │
│  - llama.cpp wrapper: init, tokenize, seq ops    │
│  - chat template application                     │
│  - LoRA adapter load + hot-reload                │
├──────────────────────────────────────────────────┤
│  Kernel layer                                    │
│  - ggml/llama.cpp default path                   │
│  - MFA (Draw Things) kernels via vtable          │
│  - MLX-C, IREE HAL as alternates                 │
└──────────────────────────────────────────────────┘
```

## Request flow (stream=false, no cache hit)

```
client POST /v1/chat/completions (JSON body)
   │
   ▼
serve.zig:handleChatCompletions
   │  parseRequestParams → RequestParams (grammar, max_tokens, stream, ...)
   │  parse messages → engine_mod.chat_template.ChatMessage[]
   │  detectFormalIntent → FormalIntent (json/sql/yaml/...)
   │  effective_grammar = explicit OR built-in OR null
   │
   ▼
scheduler.createSession(tokens)     [or createSessionWithPrefix if cache hit]
scheduler.makePromptResidentUntilDecodeReady(id)
   │  (adds prompt tokens to llama_batch, calls llama_decode)
   │
   ▼
getOrBuildGrammarSampler(vocab, grammar, from_wire)
   │  cache hit → clone prototype; miss → compile + cache
   │
   ▼
Main event loop (800+ lines in run())
   for each active conn:
     scheduler.runDecodeFrontierBatch → llama_decode batched
     sampler.sample → next token
     if stream=true: emitSseToken
     else: appendResponse (accumulate)
     if EOS or max_tokens: conn.cleanup()
   │
   ▼
conn.cleanup():
   stream_mode=false: build JSON body + Content-Type + usage → write
   stream_mode=true:  emit final usage SSE event + [DONE]
   destroy session, release admission slot, close stream
```

## Key data structures

- `ActiveConn` — one per concurrent client stream. Holds `stream_mode`,
  `sampler`, `response_buf[4096]`, `prompt_tokens`, `cached_tokens`.
  Bounded array `[MAX_CONCURRENT]` where `MAX_CONCURRENT=16` comptime.
  Runtime cap via `--max-concurrent N`.

- `SessionPool` (scheduler) — session metadata with slab allocator. Per
  session: seq_id (llama KV seq id), n_past, n_tokens, tokens[...],
  state (processing_prompt / generating / spilled).

- `TemplateCache` — 8-slot LRU, stores token arrays + pinned seq_id.
  Auto-registers after first request with a long prompt prefix.
  `match(tokens)` returns (template_seq, matched_prefix) for reuse
  via `llama_memory_seq_cp`.

- `grammar_cache` — 8-slot LRU, keyed by FNV-1a of (unescaped) BNF
  text. Stores `*llama_sampler` prototype. Per-request: `clone`
  the prototype (<1ms vs 200ms compile from scratch).

- `PagedAdmission` — opt-in via `--admission-policy page-budget`.
  Resource-algebra gate that rejects new requests when the paged KV
  pool is full.

## Formal modes (auto-grammar)

`FormalIntent` = `{none, json, sql, yaml, regex, markdown_table,
python, bash, html, toml, ini, csv}`.

Detection is a two-pass needle scan:
1. Primary JSON intent (`respond in JSON`, `format as JSON` etc.)
   wins over all — these are unambiguous.
2. Mode-specific needles in priority order: SQL > HTML > TOML > INI >
   CSV > YAML > REGEX > MARKDOWN > PYTHON > BASH > JSON (weak).

Built-in grammars live as Zig string literals in
`serve.zig:setupConnection`. See `docs/GRAMMAR_GUIDE.md` for trigger
phrases + adding new modes.

## Metal integration

- **ggml** — llama.cpp's Metal backend handles everything by default.
  Q4_K_M GEMV dominates decode bandwidth.
- **MFA (Draw Things)** — fp16 GEMM, FlashAttention, RMSNorm kernels
  in `src/kernels/mfa_*_bench.zig`. Registered in kernel_vtable but
  not yet dispatched by decode loop (Phase 2 work).
- **hybrid_metal.zig** — shares MTLDevice + MTLCommandQueue between
  ggml and MFA. `startHybridBatch`/`finishHybridBatch` primitives
  for single-queue hybrid dispatch (not yet live in decode).

Measured TFLOPS on M1 Max (fp16 GEMM via MFA vtable, 2048² shape):
~8.7 TFLOPS vs ggml ~7 TFLOPS. Not a decode win (bandwidth-bound),
but useful for prefill/verify batches.

## Observability

Four `/metrics/*` endpoints, pure JSON. See `docs/METRICS.md`.

- `/metrics/grammar_cache` — hit/miss/eviction counters + per-slot
  hash + last_used_ms_ago.
- `/metrics/serve_summary` — aggregate: max_concurrent, prefix_cache
  flag, admission_policy, grammar_cache summary.
- `/metrics/paged_kv_state` — Resource Algebra page pool snapshot
  (only meaningful with `--admission-policy page-budget`).
- `/metrics/batch_state` — decode batch builder state.

## Clients

Parallel client libraries; all use the same OpenAI-compat API:

- **Python** (`clients/python/`, 205 LOC, stdlib-only, 5/5 examples).
- **TypeScript** (`clients/typescript/`, 235 LOC, fetch-only, 5/5).
- **Bash** (`clients/bash/`, 171 LOC, curl+jq, 5/5).

Each has a `ZigllmClient`-ish wrapper + 5 runnable examples covering
basic/streaming/json/sql/cached-prompt.

## Regression suite

`./zig-out/bin/zigllm-bench regression` runs 12 HTTP e2e tests:

```
prefix_cache     (11× prefill reuse)     algebra_kernels  (vtable sweep)
auto_grammar     (JSON intent A/B)       audit_grammars   (all 12 modes)
grammar_cache    (cold vs warm)          formal_modes     (5 modes)
grammar_eviction (8-slot LRU)            formal_modes_ext (4 modes)
stream_false_edges                       metrics_endpoints
stress_4clients                          stress_12clients
```

~3 min wall clock. Plus optional commented-out benches for
sustained-load + leak detection (5-10 min each).

## Session + research documentation

- `PHASE_4_RESEARCH_LOG.md` — append-only research log, 25+
  explorations dating from initial audits through shipping.
- `SESSION_JOURNAL_<date>_<topic>.md` — per-session arc, stuck
  points, ideas not landed, methodology. 5+ files.
- `docs/` — user-facing reference docs (this file + API, METRICS,
  GRAMMAR_GUIDE, ALGEBRA_BACKEND_PHASE1_STATE, DEVELOPMENT).

## Source layout

```
src/
  main.zig              # CLI entry point
  modes/
    serve.zig           # HTTP server (~2000 LOC, the biggest file)
    generate.zig        # one-shot generation
    speculative.zig     # classical speculative decode
    eagle.zig           # EAGLE (broken on Q4, see research log)
    chat.zig            # interactive multi-turn
    ...
  scheduler/            # session pool + batch builder + template/grammar cache
  engine/               # llama.cpp wrapper + chat template
  kernels/              # MFA bench kernels (gemm/attn/rms_norm)
  backend_ggml.zig      # default backend entry
  backend_algebra.zig   # kernel-algebra compiler backend
  backend_mlx.zig       # MLX-C backend
  kernel_vtable.zig     # Kernel registry + OpData union
  tools/                # algebra-selftest, bench_main, and 22 witness tools
  ir/                   # compiler IR passes
  runtime/              # cost store, probe table, calibration
clients/                # python / typescript / bash
scripts/                # all bench + audit + regression scripts
docs/                   # this file and friends
```

## Build commands

```bash
zig build -Doptimize=ReleaseFast          # default (ggml backend)
zig build -Dbackend=algebra -Doptimize=ReleaseFast
zig build -Dbackend=mlx -Doptimize=ReleaseFast
zig build zigllm-bench -Doptimize=ReleaseFast  # just the bench dispatcher
```

See `docs/DEVELOPMENT.md` for development workflow.
