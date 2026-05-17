#!/usr/bin/env bash
# bench_http_prefix_cache.sh — curl pressure test for HTTP prefix cache.
#
# Starts zigllm serve with --prefix-cache, fires three requests with the
# SAME long shared prefix, reports TTFT (time-to-first-byte after connect)
# for each. Expected: req 1 cold, req 2 and 3 hit the auto-registered
# template cache and see the 10-11× prefill speedup measured in Phase 5.
#
# Before this commit, tmpl_cache only registered the --system prompt and
# never grew — so requests 2+ missed. Now serve.zig:auto-register fills
# it after each request's prefill.
#
# Usage:
#   scripts/bench_http_prefix_cache.sh [model.gguf]

set -u

MODEL="${1:-models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8123
SERVER_PID=""
LOG="/tmp/zigllm_serve.log"

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# A realistic RAG-like shared context: ~1500 chars ≈ 400 tokens of prose.
# Any two requests that include this prefix should hit the cache.
SHARED_CONTEXT='Context: Apollo 11 was the first mission to land humans on the Moon. Launched on July 16, 1969 from Kennedy Space Center aboard a Saturn V rocket, the mission consisted of three astronauts: Commander Neil Armstrong, Command Module Pilot Michael Collins, and Lunar Module Pilot Edwin "Buzz" Aldrin. After a four-day trans-lunar coast, Armstrong and Aldrin descended to the lunar surface in the Lunar Module Eagle while Collins orbited above in the Command Module Columbia. Armstrong became the first human to set foot on the Moon on July 20, 1969 at 20:17 UTC, famously declaring "That is one small step for (a) man, one giant leap for mankind". The astronauts spent approximately 21.5 hours on the lunar surface, including about 2.5 hours outside the Lunar Module. They collected 47.5 pounds of lunar material, took photographs, and deployed several scientific instruments including a seismometer and a retroreflector. The crew returned safely to Earth on July 24, 1969, splashing down in the Pacific Ocean. The mission fulfilled President John F. Kennedy'\''s 1961 goal of landing a man on the Moon before the decade was out.'

echo "[http-bench] model = $MODEL"
echo "[http-bench] starting serve on 127.0.0.1:$PORT (prefix-cache=on) ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve \
        --model "$MODEL" \
        --port "$PORT" \
        --prefix-cache \
        --n-ctx 131072 \
        --system "You are a helpful assistant answering questions about historical events." \
        > "$LOG" 2>&1 &
SERVER_PID=$!

# Wait for the server to accept. 1.5B model loads in ~200ms but warmup
# of Metal context + template cache prefill can take longer.
for i in {1..60}; do
    if curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
        sleep 1  # extra grace so the server is accept()-ing new streams
        break
    fi
    sleep 1
done

# Fire three requests, differing ONLY in the final question, same shared context.
ask() {
    local label="$1"
    local question="$2"
    # Build JSON via python, pass inputs through environment to avoid
    # shell-escaping hell with the long shared-context string.
    local body
    # stream=false lets us parse usage directly from the JSON response
    # (A1+A3, 2026-04-17). The cached_tokens field surfaces the scheduler
    # matched_prefix / template cache hit count.
    body=$(SHARED_CONTEXT="$SHARED_CONTEXT" QUESTION="$question" python3 -c '
import json, os
ctx = os.environ["SHARED_CONTEXT"]
q   = os.environ["QUESTION"]
print(json.dumps({
    "messages": [{"role": "user", "content": f"{ctx}\n\nQ: {q}"}],
    "max_tokens": 48,
    "temperature": 0,
    "stream": False,
}))
')

    # Write body to a tempfile and pass via @file to avoid shell quoting
    # of ~1500-char shared context (curl -d "$body" truncates on spaces).
    echo "$body" > /tmp/bench_body.json
    local total_ms
    total_ms=$(curl -s -o /tmp/bench_resp.json -w '%{time_total}' --max-time 60 \
        -H 'Content-Type: application/json' \
        --data-binary "@/tmp/bench_body.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    local ms
    ms=$(python3 -c "print(round($total_ms * 1000, 1))")
    local cached_tok
    cached_tok=$(python3 -c "
import json
try:
    d = json.load(open('/tmp/bench_resp.json'))
    ct = d.get('usage', {}).get('cached_tokens', 0)
    pt = d.get('usage', {}).get('prompt_tokens', 0)
    print(f'{ct}/{pt}')
except Exception as e:
    print('-')
")
    echo "[http-bench] $label: total ${ms} ms  (cached_tokens=${cached_tok})"
}

echo ""
echo "[http-bench] --- warmup (auto-register path) ---"
ask "req 1 (cold, miss)" "When did Apollo 11 launch?"

sleep 1
echo ""
echo "[http-bench] --- reuse path (should hit cache) ---"
ask "req 2 (warm, hit)"  "Who were the astronauts?"

sleep 1
ask "req 3 (warm, hit)"  "When did they return?"

echo ""
echo "[http-bench] server log tail:"
grep -E "cache|prefix|matched_prefix|new stream" "$LOG" | tail -10 || true

echo ""
echo "[http-bench] done. Server PID $SERVER_PID will be killed on exit."
