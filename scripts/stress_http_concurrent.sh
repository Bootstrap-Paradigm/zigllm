#!/usr/bin/env bash
# stress_http_concurrent.sh — concurrent mixed-workload stress test.
#
# Fires N parallel curl clients at a single zigllm serve, each doing a
# different workload:
#   - JSON-intent (exercise auto-grammar + grammar cache)
#   - Plain prompt (exercise plain decode)
#   - Long shared-prefix prompt (exercise template cache auto-register)
#   - Non-streaming (exercise stream=false path)
#
# Captures each client's wall time + response body integrity. Server log
# is grepped at end for error/failure patterns.
#
# Usage: scripts/stress_http_concurrent.sh [model.gguf] [N_clients]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
N="${2:-8}"
PORT=8130
SERVER_PID=""
LOG="/tmp/zigllm_stress.log"
OUTDIR="/tmp/zigllm_stress"

mkdir -p "$OUTDIR"
rm -f "$OUTDIR"/*.out "$OUTDIR"/*.body "$OUTDIR"/*.ms

cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

echo "[stress] model = $MODEL, n_clients = $N"
echo "[stress] starting serve on 127.0.0.1:$PORT (prefix-cache=on) ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve \
        --model "$MODEL" \
        --port "$PORT" \
        --prefix-cache \
        --n-ctx 131072 \
        --system "You are a helpful assistant." \
        > "$LOG" 2>&1 &
SERVER_PID=$!

for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

# Build the shared long context once (used by the shared-prefix lane)
SHARED_CTX='Context: The Apollo 11 mission launched on July 16, 1969 and landed Neil Armstrong and Buzz Aldrin on the Moon on July 20, 1969. The crew spent 21.5 hours on the lunar surface. Armstrong was the first human to set foot on the Moon. They collected 47.5 pounds of lunar material and deployed scientific instruments including a seismometer. They returned to Earth on July 24, 1969.'

# -------------------------------------------------------------------
# worker <idx> <kind>
# kind: json | plain | shared | nostream
# -------------------------------------------------------------------
worker() {
    local idx="$1"
    local kind="$2"
    local body
    case "$kind" in
        json)
            body=$(python3 -c '
import json
print(json.dumps({
    "messages": [{"role": "user",
                  "content": "List two colors. Respond in JSON with a field called \"colors\"."}],
    "max_tokens": 40, "temperature": 0, "stream": True,
}))
')
            ;;
        plain)
            body=$(python3 -c '
import json
print(json.dumps({
    "messages": [{"role": "user",
                  "content": "What is 2+2? Answer with just the number."}],
    "max_tokens": 12, "temperature": 0, "stream": True,
}))
')
            ;;
        shared)
            body=$(CTX="$SHARED_CTX" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user",
                  "content": os.environ["CTX"] + "\nQ: When did they return?"}],
    "max_tokens": 30, "temperature": 0, "stream": False,
}))
')
            ;;
        nostream)
            body=$(python3 -c '
import json
print(json.dumps({
    "messages": [{"role": "user",
                  "content": "Say hello in three words."}],
    "max_tokens": 10, "temperature": 0, "stream": False,
}))
')
            ;;
    esac
    local bf="$OUTDIR/req_${idx}_${kind}.body"
    echo "$body" > "$OUTDIR/req_${idx}_${kind}.json"
    local t0 t1
    t0=$(python3 -c 'import time; print(time.time())')
    curl -s -o "$bf" --max-time 120 \
        -H 'Content-Type: application/json' \
        --data-binary "@$OUTDIR/req_${idx}_${kind}.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions" \
        >/dev/null 2>&1
    local rc=$?
    t1=$(python3 -c 'import time; print(time.time())')
    local ms
    ms=$(python3 -c "print(round(($t1 - $t0) * 1000, 1))")
    echo "$idx $kind $rc $ms" > "$OUTDIR/req_${idx}_${kind}.out"
}

echo ""
echo "[stress] firing $N concurrent clients ..."
pids=()
for i in $(seq 1 "$N"); do
    case $((i % 4)) in
        0) kind="json" ;;
        1) kind="plain" ;;
        2) kind="shared" ;;
        3) kind="nostream" ;;
    esac
    worker "$i" "$kind" &
    pids+=($!)
done

# Wait for every worker
for pid in "${pids[@]}"; do wait "$pid"; done

echo ""
echo "[stress] per-client results (idx kind exit_code wall_ms):"
cat "$OUTDIR"/*.out | sort -n | column -t

echo ""
echo "[stress] body-integrity check:"
ok=0
busy=0
bad=0
for f in "$OUTDIR"/*.body; do
    size=$(wc -c < "$f")
    # Known backpressure response when N > MAX_CONCURRENT — expected,
    # not a bug. Real clients retry with exponential backoff.
    if [[ $size -le 16 ]] && grep -q "Server busy" "$f" 2>/dev/null; then
        busy=$((busy + 1))
        continue
    fi
    if [[ $size -eq 0 ]]; then
        echo "  EMPTY: $f"
        bad=$((bad + 1))
        continue
    fi
    # Non-streaming should be valid JSON with choices[0].message.content.
    # Streaming should be at least SSE (contain "data:" + "[DONE]").
    if head -1 "$f" | grep -q '^data: '; then
        if grep -q 'data: \[DONE\]' "$f"; then
            ok=$((ok + 1))
        else
            echo "  SSE-NODONE: $f ($size bytes)"
            bad=$((bad + 1))
        fi
    else
        if python3 -c "import json; d=json.load(open('$f')); assert d['choices'][0]['message']['content']" 2>/dev/null; then
            ok=$((ok + 1))
        else
            echo "  BADJSON: $f"
            head -c 200 "$f"; echo
            bad=$((bad + 1))
        fi
    fi
done
echo "  total: ok=$ok busy=$busy bad=$bad"

echo ""
echo "[stress] server log errors:"
grep -iE "failed|error|assert|abort|panic|crash" "$LOG" | head -20 || echo "  (none)"

echo ""
echo "[stress] server log new-stream / cleanup counts:"
newstream=$(grep -c "New stream" "$LOG" || echo 0)
echo "  New stream: $newstream"

echo ""
echo "[stress] done."
