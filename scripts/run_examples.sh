#!/usr/bin/env bash
# run_examples.sh — boot zigllm serve, run every examples/*/run.{py,sh,ts}
# scenario, report pass/fail per scenario.
#
# Each scenario's run script must exit 0 on success. TS scenarios require
# clients/typescript/node_modules/.bin/tsx (install via `npm install` in
# clients/typescript/ if missing).
#
# Usage:
#   scripts/run_examples.sh [model.gguf]
# or
#   zigllm-bench examples

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
cd "$(dirname "$0")/.."
PORT=8250
LOG=/tmp/zigllm_examples.log
SERVER_PID=""

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "[examples] model = $MODEL"
echo "[examples] starting zigllm serve on :$PORT (prefix-cache + n_ctx=16384)"

MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve \
        --model "$MODEL" \
        --port "$PORT" \
        --n-ctx 16384 \
        --prefix-cache \
        --max-concurrent 8 \
        > "$LOG" 2>&1 &
SERVER_PID=$!

# Wait for /v1/models, then for chat engine to be non-503
for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
for i in {1..30}; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 \
        -H 'Content-Type: application/json' \
        --data-binary '{"messages":[{"role":"user","content":"x"}],"max_tokens":1,"stream":false}' \
        "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null)
    [[ "$code" = "200" ]] && break
    sleep 1
done

export ZIGLLM_PORT="$PORT"

# Find a TypeScript runner for *.ts scenarios (best-effort — skipped if
# absent). Resolve to ABSOLUTE path because run_one() cds into the
# scenario dir before invoking the runner.
TS_RUNNER=""
if [ -x "$PWD/clients/typescript/node_modules/.bin/tsx" ]; then
    TS_RUNNER="$PWD/clients/typescript/node_modules/.bin/tsx"
elif command -v tsx >/dev/null 2>&1; then
    TS_RUNNER="$(command -v tsx)"
fi

PASS=0
FAIL=0
SKIP=0
FAILED_LIST=()

run_one() {
    local dir="$1"
    local name="$(basename "$dir")"
    local log="/tmp/zigllm_ex_${name}.log"
    echo ""
    echo "[examples] --- $name ---"
    if [[ -x "$dir/run.sh" || -f "$dir/run.sh" ]]; then
        bash "$dir/run.sh" > "$log" 2>&1
        rc=$?
    elif [[ -f "$dir/run.py" ]]; then
        python3 "$dir/run.py" > "$log" 2>&1
        rc=$?
    elif [[ -f "$dir/run.ts" ]]; then
        if [[ -z "$TS_RUNNER" ]]; then
            echo "[examples] SKIP $name (no tsx runner; cd clients/typescript && npm install)"
            SKIP=$((SKIP + 1))
            return
        fi
        (cd "$dir" && $TS_RUNNER run.ts) > "$log" 2>&1
        rc=$?
    else
        echo "[examples] SKIP $name (no run entry)"
        SKIP=$((SKIP + 1))
        return
    fi
    if [[ $rc -eq 0 ]]; then
        PASS=$((PASS + 1))
        echo "[examples] PASS $name"
        tail -3 "$log" | sed 's/^/      /'
    else
        FAIL=$((FAIL + 1))
        FAILED_LIST+=("$name (rc=$rc, log=$log)")
        echo "[examples] FAIL $name (exit $rc)"
        tail -8 "$log" | sed 's/^/      /'
    fi
}

for d in examples/*/; do
    [[ -d "$d" ]] || continue
    run_one "$d"
done

echo ""
echo "========================================"
echo "[examples] SUMMARY"
echo "========================================"
echo "  pass: $PASS"
echo "  fail: $FAIL"
echo "  skip: $SKIP"
if [[ $FAIL -gt 0 ]]; then
    echo "  failures:"
    for f in "${FAILED_LIST[@]}"; do echo "    - $f"; done
    exit 1
fi
