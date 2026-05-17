#!/usr/bin/env bash
# bench_grammar_eviction.sh — verify LRU eviction in grammar cache.
#
# Fires 10 requests, each with a DIFFERENT custom grammar (distinct root
# productions → distinct BNF text hash). MAX_GRAMMAR_CACHE = 8, so after
# req 9 the oldest prototype should have been evicted and freed.
#
# Check: no crashes, all 10 responses parse, subsequent requests reusing
# evicted grammars recompile cleanly (no use-after-free from stale clones).

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8132
LOG="/tmp/zigllm_gc_evict.log"
SERVER_PID=""

cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

cd "$(dirname "$0")/.."

echo "[gc-evict] model = $MODEL"
echo "[gc-evict] starting serve on 127.0.0.1:$PORT ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve --model "$MODEL" --port "$PORT" --n-ctx 8192 > "$LOG" 2>&1 &
SERVER_PID=$!

for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

# Produce a unique grammar for each iteration. The grammar forces the
# output to be "N<tag>" where tag is a distinct literal per request, so
# the BNF string hashes differently each time.
run_with_grammar() {
    local idx="$1"
    local tag="$2"
    # Build body in Python so json escaping (incl. the required trailing
    # newline in the GBNF rule) stays intact through bash subshells.
    local body
    body=$(TAG="$tag" python3 -c '
import json, os
tag = os.environ["TAG"]
grammar = f"root ::= \"{tag}\"\n"
print(json.dumps({
    "messages": [{"role": "user", "content": "output the required literal."}],
    "max_tokens": 10,
    "temperature": 0,
    "stream": False,
    "grammar": grammar,
}))
')
    echo "$body" > /tmp/gc_body.json
    local t0 ms
    t0=$(python3 -c 'import time; print(time.time())')
    curl -s -o /tmp/gc_resp.json --max-time 30 \
        -H 'Content-Type: application/json' \
        --data-binary "@/tmp/gc_body.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions" >/dev/null 2>&1
    local t1=$(python3 -c 'import time; print(time.time())')
    ms=$(python3 -c "print(round(($t1-$t0)*1000, 1))")
    local content
    content=$(python3 -c "
import json
try:
    d = json.load(open('/tmp/gc_resp.json'))
    print(d['choices'][0]['message']['content'][:40])
except Exception as e:
    print(f'PARSE-FAIL:{e}')
")
    echo "[gc-evict] #$idx (tag=${tag}): ${ms} ms  -> $content"
}

echo ""
echo "=== 10 distinct grammars (cache=8, so req 9 evicts the oldest) ==="
for i in $(seq 1 10); do
    # Distinct literal per request
    run_with_grammar "$i" "TAG_${i}_END"
done

echo ""
echo "=== re-request grammar #1 (was evicted, should recompile) ==="
run_with_grammar 11 "TAG_1_END"

echo ""
echo "=== re-request grammar #10 (still warm) ==="
run_with_grammar 12 "TAG_10_END"

echo ""
echo "=== server log errors ==="
grep -iE "failed|error|assert|panic|abort" "$LOG" | head -10 || echo "  (none)"

echo ""
echo "[gc-evict] done."
