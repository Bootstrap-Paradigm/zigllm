#!/usr/bin/env bash
# bench_http_grammar_cache.sh — verify grammar compile cache (A2).
#
# Three requests with auto-grammar JSON intent:
#   req 1: cold grammar compile (~200ms overhead)
#   req 2: cache hit (clone only, <1ms overhead)
#   req 3: cache hit (sanity)
#
# Measured via stream=false wall time. Expected: req 2/3 faster than req 1
# by roughly the grammar compile time.
#
# Usage:
#   scripts/bench_http_grammar_cache.sh [model.gguf]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8126
SERVER_PID=""
LOG="/tmp/zigllm_grammar_cache.log"

cleanup() {
    [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "[grammar-cache] model = $MODEL"
echo "[grammar-cache] starting serve on 127.0.0.1:$PORT ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve \
        --model "$MODEL" \
        --port "$PORT" \
        --n-ctx 8192 \
        > "$LOG" 2>&1 &
SERVER_PID=$!

for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

ask() {
    local label="$1"
    local prompt="$2"
    local body
    body=$(PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 60,
    "temperature": 0,
    "stream": False,
}))
')
    echo "$body" > /tmp/grammar_body.json
    local total_ms
    total_ms=$(curl -s -o /tmp/grammar_resp.json -w '%{time_total}' --max-time 60 \
        -H 'Content-Type: application/json' \
        --data-binary "@/tmp/grammar_body.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    local ms
    ms=$(python3 -c "print(round($total_ms * 1000, 1))")
    local usage
    usage=$(python3 -c "
import json
try:
    d = json.load(open('/tmp/grammar_resp.json'))
    u = d.get('usage', {})
    print(f\"pt={u.get('prompt_tokens','?')} ct={u.get('completion_tokens','?')} cached={u.get('cached_tokens','?')}\")
except Exception as e:
    print('ERR', e)
")
    echo "[grammar-cache] $label: total ${ms} ms  $usage"
}

# SAME prompt with JSON intent three times → SAME auto-detected grammar →
# cache should hit on req 2 and 3.
PROMPT="List three fruits. Respond in JSON with a field called 'fruits' as an array."

echo ""
echo "[grammar-cache] --- req 1 (cold, compile grammar) ---"
ask "req 1 (cold)" "$PROMPT"

sleep 1
echo ""
echo "[grammar-cache] --- req 2 (warm, clone prototype) ---"
ask "req 2 (warm)" "$PROMPT"

sleep 1
echo ""
echo "[grammar-cache] --- req 3 (warm, clone prototype) ---"
ask "req 3 (warm)" "$PROMPT"

echo ""
echo "[grammar-cache] server log grep:"
grep -E "auto-grammar" "$LOG" | head -10 || true

echo ""
echo "[grammar-cache] done."
