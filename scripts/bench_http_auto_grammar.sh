#!/usr/bin/env bash
# bench_http_auto_grammar.sh — verify auto-grammar JSON detection.
#
# Starts serve, sends two requests:
#   req A: prompt includes "respond in JSON" (auto-grammar should trigger)
#   req B: plain prompt (auto-grammar should NOT trigger)
# Reports wall time and first 80 bytes of reply for each.
#
# Usage:
#   scripts/bench_http_auto_grammar.sh [model.gguf]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8124
SERVER_PID=""
LOG="/tmp/zigllm_auto_grammar.log"

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "[auto-grammar] model = $MODEL"
echo "[auto-grammar] starting serve on 127.0.0.1:$PORT ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve \
        --model "$MODEL" \
        --port "$PORT" \
        --n-ctx 32768 \
        > "$LOG" 2>&1 &
SERVER_PID=$!

for i in {1..60}; do
    if curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
        sleep 1
        break
    fi
    sleep 1
done

ask() {
    local label="$1"
    local prompt="$2"
    local body
    body=$(PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 80,
    "temperature": 0,
    "stream": False,
}))
')
    echo "$body" > /tmp/auto_grammar_body.json
    local total_ms
    total_ms=$(curl -s -o /tmp/auto_grammar_resp.json -w '%{time_total}' --max-time 60 \
        -H 'Content-Type: application/json' \
        --data-binary "@/tmp/auto_grammar_body.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    local ms
    ms=$(python3 -c "print(round($total_ms * 1000, 1))")
    # serve always streams (SSE); stitch delta.content chunks back into text.
    local content
    content=$(python3 -c "
import json
buf = []
for line in open('/tmp/auto_grammar_resp.json'):
    line = line.strip()
    if not line.startswith('data:'): continue
    payload = line[5:].strip()
    if payload == '[DONE]': break
    try:
        d = json.loads(payload)
        for ch in d.get('choices', []):
            delta = ch.get('delta', {})
            t = delta.get('content')
            if t: buf.append(t)
    except Exception:
        pass
out = ''.join(buf)
print(out[:200].replace('\n', ' \\\\n '))
")
    echo "[auto-grammar] $label: total ${ms} ms"
    echo "    reply: $content"
}

echo ""
echo "[auto-grammar] --- req A (JSON intent prompt) ---"
ask "req A (JSON intent)" "List three planets. Respond in JSON with a field called 'planets' containing an array."

sleep 1
echo ""
echo "[auto-grammar] --- req B (no JSON intent) ---"
ask "req B (no intent)" "What is the capital of France? Answer in one sentence."

echo ""
echo "[auto-grammar] server log grep:"
grep -E "auto-grammar|grammar" "$LOG" | tail -10 || true

echo ""
echo "[auto-grammar] done."
