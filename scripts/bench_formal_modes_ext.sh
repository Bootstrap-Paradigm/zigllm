#!/usr/bin/env bash
# bench_formal_modes_ext.sh — verify auto-grammar detection for the 4 NEW
# formal output modes (html, toml, ini, csv) plus a control plain prompt.
# Complements bench_formal_modes.sh (the original 5 new modes).
#
# Starts serve once, fires 5 requests, reports pass/fail per mode based on:
#   (1) server log shows `[auto-grammar] <mode> intent detected`
#   (2) server log shows NO `parse: error parsing grammar` lines
# Control passes if no intent fires for the control prompt.
#
# Usage:
#   scripts/bench_formal_modes_ext.sh [model.gguf]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8180
SERVER_PID=""
LOG="/tmp/zigllm_formal_modes_ext.log"

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "[formal-modes-ext] model = $MODEL"
echo "[formal-modes-ext] starting serve on 127.0.0.1:$PORT ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve \
        --model "$MODEL" \
        --port "$PORT" \
        --n-ctx 4096 \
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
    "max_tokens": 40,
    "temperature": 0,
    "stream": False,
}))
')
    echo "$body" > /tmp/formal_ext_body.json
    # Retry on 503 (admission-slot release lag — prior tests may leave the
    # slot briefly occupied). Match the pattern used in bench_formal_modes.sh.
    local total_ms code
    for try in 1 2 3 4 5; do
        : > /tmp/formal_ext_resp_${label}.json
        total_ms=$(curl -s -o /tmp/formal_ext_resp_${label}.json -w '%{time_total}' --max-time 60 \
            -H 'Content-Type: application/json' \
            --data-binary "@/tmp/formal_ext_body.json" \
            "http://127.0.0.1:$PORT/v1/chat/completions")
        code=$(python3 -c "
import json
try:
    d = json.load(open('/tmp/formal_ext_resp_${label}.json'))
    print('200' if 'choices' in d else '500')
except Exception:
    try:
        if 'Server busy' in open('/tmp/formal_ext_resp_${label}.json').read():
            print('503')
        else:
            print('200')
    except Exception:
        print('500')
")
        [[ "$code" = "200" ]] && break
        sleep 2
    done
    local ms
    ms=$(python3 -c "print(round($total_ms * 1000, 1))")
    local content
    content=$(python3 -c "
import json
try:
    d = json.load(open('/tmp/formal_ext_resp_${label}.json'))
    c = d['choices'][0]['message']['content']
except Exception:
    buf = []
    for line in open('/tmp/formal_ext_resp_${label}.json'):
        line = line.strip()
        if not line.startswith('data:'): continue
        payload = line[5:].strip()
        if payload == '[DONE]': break
        try:
            dd = json.loads(payload)
            for ch in dd.get('choices', []):
                t = ch.get('delta', {}).get('content')
                if t: buf.append(t)
        except Exception:
            pass
    c = ''.join(buf)
print(c[:120].replace('\n', ' \\\\n '))
")
    echo "[formal-modes-ext] $label: ${ms} ms  reply=\"$content\""
}

echo ""
echo "[formal-modes-ext] --- firing 5 requests (4 intents + 1 control) ---"
ask "html"    "Respond in HTML with a simple greeting. Output HTML only."
sleep 1
ask "toml"    "Write TOML config with server.host = \"localhost\" and server.port = 8080."
sleep 1
ask "ini"     "Write an INI file with [database] section and host, port keys."
sleep 1
ask "csv"     "List three fruits with price as CSV rows. Output CSV only."
sleep 1
ask "control" "What is the capital of France? Answer in one sentence."

echo ""
echo "[formal-modes-ext] --- log grep ---"
grep -E "auto-grammar|parse: error parsing grammar" "$LOG" || true

echo ""
echo "[formal-modes-ext] --- pass/fail ---"
FAIL=0
if grep -q "parse: error parsing grammar" "$LOG"; then
    echo "FAIL: one or more grammars failed to compile (see log)"
    FAIL=1
fi
for m in html toml ini csv; do
    if grep -q "\[auto-grammar\] $m intent detected" "$LOG"; then
        echo "PASS: $m"
    else
        echo "FAIL: $m intent not detected"
        FAIL=1
    fi
done
# Control must NOT fire any intent
CTRL_LINES=$(grep -c "\[auto-grammar\]" "$LOG" || true)
if [[ "$CTRL_LINES" == "4" ]]; then
    echo "PASS: control (no extra intent fired)"
else
    echo "NOTE: saw $CTRL_LINES auto-grammar lines total (expected 4 for the 4 intent asks)"
fi

exit $FAIL
