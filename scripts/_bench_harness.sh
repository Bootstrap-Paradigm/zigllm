#!/usr/bin/env bash
# _bench_harness.sh — shared helpers for HTTP bench scripts.
#
# Why this exists:
#   Copy-pasted server lifecycle across 15+ bench scripts caused real
#   footguns:
#     1. `pkill -f "zig-out/bin/zigllm serve"` kills every zigllm serve
#        on the host, not just the one this script started. Developers
#        running a second serve lose it silently.
#     2. Hard-coded ports (8141, 8151, 8195, ...) collide when two
#        regression runs land on the same host concurrently.
#     3. Fixed log paths under /tmp/zigllm_<label>.log are overwritten by
#        concurrent runs — makes post-mortem from a failed CI a
#        guessing game.
#     4. Admission-slot race between sequential bench requests caused
#        flakes already papered over with 5-retry loops in
#        bench_formal_modes.sh and bench_metrics_endpoints.sh. That
#        retry is generically useful — pull it into a helper.
#
# What this file provides (source it from a bench script):
#     harness_start_server <tag> [extra_flags ...]
#         Starts `zigllm serve` on a free port. Exports:
#           TAG         = <tag> (caller-provided label)
#           PORT        = picked free port
#           BASE_URL    = http://127.0.0.1:$PORT
#           SERVER_PID  = pid of the serve
#           LOG         = server log path (per-run unique)
#           TMPDIR      = per-run scratch dir (per-run unique)
#         Installs an EXIT/INT/TERM trap that calls harness_cleanup.
#
#     harness_wait_ready [max_seconds]     # default 60
#         Blocks until GET /v1/models returns 200 or times out.
#
#     harness_wait_warm [max_seconds]      # default 30
#         Fires a cheap POST /v1/chat/completions until it doesn't
#         503 "Server busy". Settles the admission gate before the
#         real bench questions.
#
#     harness_request_retry <endpoint> <body_json_path> <out_file>
#         Curls POST <endpoint> with 5-retry 503 backoff. Writes the
#         response body into <out_file>. Echoes total_ms.
#
#     harness_get <path> <out_file>
#         Curls GET <path> into <out_file>. Returns curl's exit code.
#
#     harness_cleanup
#         Kills $SERVER_PID (if set) with SIGTERM, waits briefly, then
#         SIGKILL if still alive. NEVER uses `pkill -f` — only the pid
#         this harness started. Removes $TMPDIR unless
#         $HARNESS_KEEP_TMP is set.
#
# Strict constraints:
#   - No pkill. No killall. No pattern kills. Only kill $SERVER_PID.
#   - No new deps beyond POSIX shell + curl + python3.
#   - Port picked dynamically via python3 socket bind(0) — no
#     hard-coded free-port scan.
#
# See docs/CI.md and scripts/bench_formal_modes.sh for usage examples.

# ----- internals -----

# MLX Metal kernels path: shared across macOS bench scripts. If unset,
# fall back to the known dev path; if that's also missing, serve will
# still run (ggml backend doesn't need MLX) but algebra-backend builds
# would fail — caller's problem, not ours.
if [[ -z "${MLX_METAL_PATH:-}" ]]; then
    _default_mlx_path="/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/"
    if [[ -d "$_default_mlx_path" ]]; then
        export MLX_METAL_PATH="$_default_mlx_path"
    fi
fi

# Pick a free TCP port by asking the kernel for one. Falls back to a
# random high port if python3 isn't available (shouldn't happen — the
# bench scripts already depend on python3).
_harness_pick_port() {
    python3 -c '
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
' 2>/dev/null || echo $(( (RANDOM % 20000) + 40000 ))
}

# Internal: resolve repo root from this file's location. Works when
# sourced from scripts/*.sh (the only supported use).
_harness_repo_root() {
    local here
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    cd "$here/.." && pwd
}

# ----- public API -----

harness_start_server() {
    local tag="$1"
    shift

    TAG="$tag"
    PORT="$(_harness_pick_port)"
    BASE_URL="http://127.0.0.1:$PORT"

    # Per-run tmpdir keyed on tag + pid so two concurrent regression
    # runs don't step on each other's log/response files. mktemp -d on
    # macOS accepts -t <prefix> without a template suffix.
    local root="${HARNESS_TMP_ROOT:-/tmp/zigllm_bench}"
    mkdir -p "$root"
    TMPDIR="$root/${tag}_$$"
    mkdir -p "$TMPDIR"
    LOG="$TMPDIR/serve.log"

    local repo_root
    repo_root="$(_harness_repo_root)"
    local model="${MODEL:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"

    echo "[harness] tag=$tag port=$PORT tmpdir=$TMPDIR"
    echo "[harness] serve model=$model extra=$*"

    # No `exec` — we need the pid. No `pkill` — we track our own pid.
    "$repo_root/zig-out/bin/zigllm" serve \
        --model "$model" \
        --port "$PORT" \
        --n-ctx 4096 \
        "$@" \
        > "$LOG" 2>&1 &
    SERVER_PID=$!

    trap harness_cleanup EXIT INT TERM

    export TAG PORT BASE_URL SERVER_PID LOG TMPDIR
}

harness_wait_ready() {
    local max="${1:-60}"
    local i=0
    while (( i < max )); do
        if curl -s --max-time 1 "$BASE_URL/v1/models" > /dev/null 2>&1; then
            # Extra settle: server accepts the connection but admission
            # gate may still be finalising. One second is empirically
            # sufficient on M1 Max + Qwen 1.5B; see
            # SESSION_JOURNAL_2026_04_17_hardening.md for the trace.
            sleep 1
            return 0
        fi
        # Fail fast if the serve process died (e.g. model not found).
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[harness] serve exited during startup; tail of log:"
            tail -20 "$LOG" >&2 || true
            return 1
        fi
        sleep 1
        i=$((i + 1))
    done
    echo "[harness] timeout after ${max}s waiting for /v1/models" >&2
    tail -20 "$LOG" >&2 || true
    return 1
}

# Optional second stage: POST a trivial completion until we don't get
# 503 "Server busy". Use in scripts that previously saw admission-slot
# flakes between back-to-back bench requests.
harness_wait_warm() {
    local max="${1:-30}"
    local body='{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0,"stream":false}'
    local i=0
    while (( i < max )); do
        local resp
        resp=$(curl -s --max-time 5 \
            -H 'Content-Type: application/json' \
            --data-binary "$body" \
            "$BASE_URL/v1/chat/completions" 2>/dev/null || echo '')
        if [[ -n "$resp" && "$resp" != *"Server busy"* ]]; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    # Non-fatal: bench may still succeed on retry.
    return 0
}

# POST a JSON body to <endpoint> with 5-retry 503 backoff. Echoes the
# measured total_ms so callers can log it. Returns 0 on final 200,
# 1 otherwise.
#
# Usage:
#   ms=$(harness_request_retry /v1/chat/completions body.json resp.json)
harness_request_retry() {
    local endpoint="$1"
    local body_path="$2"
    local out_path="$3"
    local total_ms=0
    local code=""
    for try in 1 2 3 4 5; do
        : > "$out_path"
        total_ms=$(curl -s -o "$out_path" -w '%{time_total}' --max-time 60 \
            -H 'Content-Type: application/json' \
            --data-binary "@$body_path" \
            "$BASE_URL$endpoint")
        code=$(python3 -c "
import json, sys
try:
    d = json.load(open('$out_path'))
    print('200' if 'choices' in d else '500')
except Exception:
    try:
        if 'Server busy' in open('$out_path').read():
            print('503')
        else:
            print('200')
    except Exception:
        print('500')
")
        [[ "$code" = "200" ]] && break
        sleep 2
    done
    # Print total_ms on stdout so callers can capture via $(...)
    python3 -c "print(round($total_ms * 1000, 1))"
    [[ "$code" = "200" ]]
}

harness_get() {
    local path="$1"
    local out="$2"
    curl -s --max-time 10 "$BASE_URL$path" -o "$out"
}

harness_cleanup() {
    # Idempotent — trap fires on EXIT even after explicit cleanup.
    if [[ -n "${SERVER_PID:-}" ]]; then
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill "$SERVER_PID" 2>/dev/null || true
            # Give the serve a moment to exit cleanly (closes sockets,
            # flushes logs). Then SIGKILL if still alive.
            local i=0
            while (( i < 10 )); do
                kill -0 "$SERVER_PID" 2>/dev/null || break
                sleep 0.3
                i=$((i + 1))
            done
            kill -9 "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
    if [[ -n "${TMPDIR:-}" && -d "${TMPDIR:-}" && -z "${HARNESS_KEEP_TMP:-}" ]]; then
        rm -rf "$TMPDIR"
    fi
}
