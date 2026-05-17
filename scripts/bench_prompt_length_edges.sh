#!/usr/bin/env bash
# bench_prompt_length_edges.sh — n_ctx boundary + malformed-request cases.
#
# Uses Qwen2.5-1.5B with n_ctx=2048. After every case, pings /v1/models to
# confirm the server process is still alive (no crash / OOM).
#
# Cases:
#   E1 100-token prompt               (well under ctx)                 → 200
#   E2 1900-token prompt              (near ctx)                       → 200 or truncation
#   E3 3000-token prompt              (exceeds ctx)                    → 4xx/5xx, no crash
#   E4 empty messages array           (malformed request)              → 400
#   E5 empty content string                                            → 200 or 400
#   E6 whitespace-only content                                         → 200
#
# Suite FAILS iff any case crashes the server (post-case health probe
# fails). Suite PASSES when all 6 cases receive SOME response and the
# server keeps serving.
#
# Long prompts are generated via python repeating "Lorem ipsum " N times.
# ~4 chars/token approximation (Qwen tokenizer averages ~3.5–4 chars/tok
# on Latin text; the calibration is intentional loose).
#
# Usage:
#   scripts/bench_prompt_length_edges.sh

set -u

cd "$(dirname "$0")/.."

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8210
N_CTX=2048
LOG="/tmp/zigllm_prompt_edges.log"
SERVER_PID=""

MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/
export MLX_METAL_PATH

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap cleanup EXIT INT TERM

if [[ ! -f "$MODEL" ]]; then
    echo "[edges] ERROR model not found: $MODEL"
    exit 1
fi

echo "[edges] model = $MODEL"
echo "[edges] port  = $PORT  n_ctx=$N_CTX"
echo "[edges] starting serve ..."
./zig-out/bin/zigllm serve \
    --model "$MODEL" \
    --port "$PORT" \
    --n-ctx "$N_CTX" \
    > "$LOG" 2>&1 &
SERVER_PID=$!

for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[edges] FAIL: server failed to start"
    tail -20 "$LOG"
    exit 1
fi

# gen_prompt TOKENS — prints a Lorem-ipsum string of approx TOKENS tokens
# (each "Lorem ipsum " = 12 chars ≈ 3 tokens, so N_reps = TOKENS/3).
gen_prompt() {
    local tokens="$1"
    python3 -c "
tokens = $tokens
reps = max(1, tokens // 3)
print(('Lorem ipsum ' * reps).strip())
"
}

# post BODYFILE — curl POST, prints "<http_code>|<ms>". Always retries 503
# up to 5× with 2s sleep.
post() {
    local bodyfile="$1"
    local attempt
    local out=""
    for attempt in 1 2 3 4 5; do
        out=$(curl -s -o /tmp/edges_resp.json -w '%{http_code}|%{time_total}' --max-time 60 \
            -H 'Content-Type: application/json' \
            --data-binary "@$bodyfile" \
            "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null || echo "000|0")
        local code="${out%%|*}"
        if [[ "$code" == "503" ]]; then
            sleep 2
            continue
        fi
        break
    done
    local code="${out%%|*}"
    local t="${out##*|}"
    local ms
    ms=$(python3 -c "print(round(${t:-0}*1000, 0))" 2>/dev/null || echo "?")
    echo "${code}|${ms}"
}

# make_body PROMPT
make_body() {
    local prompt="$1"
    PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 32,
    "temperature": 0,
    "stream": False,
}))
' > /tmp/edges_body.json
}

# Health probe after each case. 0 = alive, 1 = dead.
alive() {
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then return 1; fi
    curl -s --max-time 3 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 || return 1
    return 0
}

declare -a R_LABEL=()
declare -a R_CODE=()
declare -a R_MS=()
declare -a R_ALIVE=()

run_case() {
    local label="$1"
    local bodyfile="$2"
    echo ""
    echo "--- $label ---"
    local r
    r=$(post "$bodyfile")
    local code="${r%%|*}"
    local ms="${r##*|}"
    if alive; then
        local av="yes"
    else
        local av="NO"
    fi
    echo "    http=$code wall=${ms}ms alive=$av"
    R_LABEL+=("$label")
    R_CODE+=("$code")
    R_MS+=("$ms")
    R_ALIVE+=("$av")
}

# E1 — 100 tokens, well under ctx
make_body "$(gen_prompt 100)"
run_case "E1 100tok (fits)" /tmp/edges_body.json

# E2 — 1900 tokens, near ctx
make_body "$(gen_prompt 1900)"
run_case "E2 1900tok (near ctx)" /tmp/edges_body.json

# E3 — 3000 tokens, exceeds ctx
make_body "$(gen_prompt 3000)"
run_case "E3 3000tok (over ctx)" /tmp/edges_body.json

# E4 — empty messages array (malformed request)
python3 -c 'import json; print(json.dumps({"messages": [], "max_tokens": 16, "stream": False}))' > /tmp/edges_body.json
run_case "E4 empty messages" /tmp/edges_body.json

# E5 — empty content string
make_body ""
run_case "E5 empty content" /tmp/edges_body.json

# E6 — whitespace-only content
make_body "   "
run_case "E6 whitespace content" /tmp/edges_body.json

echo ""
echo "================================================"
echo "[edges] SUMMARY"
echo "================================================"
printf "  %-26s %6s %8s %7s\n" case http_code ms alive
printf "  %-26s %6s %8s %7s\n" ---- --------- -- -----
any_crash=0
any_nonresponse=0
for i in "${!R_LABEL[@]}"; do
    printf "  %-26s %6s %8s %7s\n" "${R_LABEL[$i]}" "${R_CODE[$i]}" "${R_MS[$i]}" "${R_ALIVE[$i]}"
    if [[ "${R_ALIVE[$i]}" != "yes" ]]; then
        any_crash=1
    fi
    if [[ "${R_CODE[$i]}" == "000" ]]; then
        any_nonresponse=1
    fi
done
echo ""

if [[ "$any_crash" == "1" ]]; then
    echo "[edges] OVERALL: FAIL (server crashed on one or more cases)"
    exit 1
fi
if [[ "$any_nonresponse" == "1" ]]; then
    echo "[edges] OVERALL: FAIL (a case received no HTTP response at all)"
    exit 1
fi

# Additional sanity: E1 must be 200, E4 should be 4xx.
e1_code="${R_CODE[0]}"
e4_code="${R_CODE[3]}"
if [[ "$e1_code" != "200" ]]; then
    echo "[edges] OVERALL: FAIL (E1 baseline should be 200, got $e1_code)"
    exit 1
fi
if [[ ! "$e4_code" =~ ^4 ]]; then
    echo "[edges] NOTE: E4 (empty messages) returned $e4_code — ideally 4xx. Not failing suite."
fi

echo "[edges] OVERALL: PASS"
exit 0
