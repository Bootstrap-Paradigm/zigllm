# zigllm development guide

How to build, test, and add features. Read `docs/ARCHITECTURE.md` first.

## Prerequisites

- macOS / Linux (Apple Silicon tested; Metal backend assumes M-series GPU)
- Zig 0.15.2 (`brew install zig` or equivalent)
- A GGUF model in `models/gguf/`. Default:
  `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`
- For MFA kernels: deps at `vendor/` (pre-built in the repo).
- For TypeScript client: Node 18+ and tsx (auto-installed on first
  client test run).

## Build

```bash
cd experiments/zigllm
zig build -Doptimize=ReleaseFast
```

Produces `zig-out/bin/zigllm` (the main binary), `zigllm-bench`,
`zigllm-calibrate`, `algebra-selftest`, plus ~22 compiler witness
binaries.

Known pre-existing build warnings: `src/backend/iree/backend.zig`
and several `src/tools/*_witness.zig` fail to compile due to stale
IREE integration. These are NOT on the core serving hot path and do
NOT block the main `zigllm` or `zigllm-bench` artifacts from
building. Ignore unless you're on IREE work.

## Run the regression suite

```bash
./zig-out/bin/zigllm-bench regression
```

12 tests in ~3 minutes. Must be all green before any substantive
change ships.

## Run one bench

```bash
./zig-out/bin/zigllm-bench <subcommand>
```

`zigllm-bench --help` lists all. Noteworthy:
- `algebra-kernels` — sweep all vtable kernels
- `http-cache` — 11× prefix cache demo
- `http-sustained` / `http-leak` — long-running endurance
- `http-stress` — concurrent mixed workload

## Start a server for manual testing

```bash
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
  ./zig-out/bin/zigllm serve \
    --model models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    --port 8080 \
    --prefix-cache \
    --max-concurrent 8
```

Then:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"hi"}],"stream":false}'
```

## Add a new HTTP endpoint

1. Add a handler in `src/modes/serve.zig` modeled on
   `handleBatchState` or `handleGrammarCacheMetrics`.
2. Add a path-match branch in the request dispatcher (search for
   `"/metrics/batch_state"` to find the chain).
3. Document schema in `docs/METRICS.md`.

## Add a new auto-grammar mode

See `docs/GRAMMAR_GUIDE.md` step-by-step (section "Adding a new
formal mode"). Then:
4. Add a bench entry in `scripts/bench_formal_modes_ext.sh` or the
   original `scripts/bench_formal_modes.sh`.
5. Add the mode name to the regex in
   `scripts/audit_all_grammars.sh` grep pattern if you want it in
   the audit-all-12 test.

## Add a new bench script

1. Create `scripts/bench_<name>.sh` modeled on an existing one.
   Use the env:
   ```bash
   MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/
   MODEL=/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
   ```
2. Follow the health-check + chat-warm pattern from
   `scripts/audit_all_grammars.sh`.
3. Retry on 503 (admission-slot release lag — ALWAYS include).
4. Add to `src/tools/bench_main.zig`:
   - subcommand help line
   - dispatcher case
5. Optionally add to `scripts/regression_all.sh` if it's fast
   (<30s) and gates a real regression.
6. `zig build -Doptimize=ReleaseFast` to rebuild `zigllm-bench`.

## Add a new vtable kernel

1. Create `src/kernels/<name>.zig` with `pub const kernel:
   kernel_vtable.Kernel = .{ .name = ..., .op = ..., .run = ... }`.
2. Extend `kernel_vtable.OpData` with a new union variant carrying
   this kernel's per-call params.
3. Register in your entry point (backend_algebra.zig or a bench
   tool) via `registry.register(mynewmod.kernel)`.
4. Add a bench in `src/tools/mfa_selftest.zig` (the `--kernel`
   flag) for standalone measurement.
5. See `src/kernels/mfa_attention_bench.zig` as a reference impl.

## Commit hygiene

- Stage only files you touched. Avoid `git add -A` — the repo has
  many modified-but-WIP files from prior sessions that you don't
  want to sweep up.
- Verify no `.zig-cache/*` files are staged.
- `node_modules/` is in `clients/typescript/.gitignore` — do NOT
  commit it.
- Pre-commit sanity: run `zigllm-bench regression` and ensure all
  12 tests pass.

## Common gotchas

| symptom | fix |
|---|---|
| `no build.zig file found` | `cd experiments/zigllm` first |
| `MTLCreateSystemDefaultDevice returns nil` | Use `MTLCopyAllDevices()` (see `reference_metal_sandbox_gotcha` memory) |
| `parse: error parsing grammar` | GBNF gotcha — char class escapes. See `docs/GRAMMAR_GUIDE.md` |
| `llama_decode rc=-1` | Print `{seq_id, n_past, n_tokens, seq_pos_max}` at failure site first |
| Two agents editing same file | Assign disjoint line ranges or sequence their work |
| Zig build cache poisoned | `rm -rf .zig-cache/o/<specific-hash>/` |
| 503 Server busy on fast back-to-back | Retry with 1s backoff; `Retry-After: 1` header hints |

## Debugging a regression

1. `./zig-out/bin/zigllm-bench regression` — identify which test
   fails. Each failing test's log is at `/tmp/regression_<label>.log`.
2. Reproduce minimally via the standalone bench:
   `./zig-out/bin/zigllm-bench <label>`.
3. For server bugs, turn on diagnostic prints in the failing code
   path BEFORE formulating a hypothesis.
   (See `feedback_diagnose_before_fix` memory.)
4. For grammar issues, `grep "parse: error" /tmp/<server_log>`.
5. For timing issues, add a `std.debug.print` with wall clock
   deltas at key lifecycle points.

## Philosophy

- "Cheap-to-verify beats smart-to-theorize." Print state first,
  hypothesize after.
- "Stress tests find what smoke tests hide." Every feature needs a
  stress bench before declaring done.
- "Parallel agents on disjoint files." Same-file parallel edits
  cause merge hell.
- "Phase 1 is honest; Phase 2 is future work." Mark the boundary
  explicitly, don't over-promise.
- "Self-audit finishes the job." After shipping, audit: what's
  uncomfortable? Fix those before moving on.

See the `/Users/wangtz/.claude/projects/-Users-wangtz-projects-claude-research-iree/memory/`
directory for distilled feedback from prior sessions.
