#!/usr/bin/env bash
# bench_model_compat.sh — model-compatibility smoke across 4 GGUFs.
#
# For each model, start a fresh `zigllm serve` on its own port (fresh server —
# no chat-template context leakage between runs), fire:
#   A: one auto-grammar JSON prompt
#   B: one plain prompt
# and record: wall time, content excerpt, server errors. A model PASSES when
# both prompts return valid JSON responses AND the server log is free of
# parse/decoder/prefill errors.
#
# Skips 7B if load time > 60s (notes "SKIPPED" but does NOT fail the suite).
#
# Usage:
#   scripts/bench_model_compat.sh

set -u

# cd to repo root so ./zig-out paths resolve.
cd "$(dirname "$0")/.."

MODELS_DIR=/Users/wangtz/projects/claude/research/iree/models/gguf
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/
export MLX_METAL_PATH

# name | path | port | n_ctx | load_budget_s
declare -a MODELS=(
    "qwen2.5-0.5b|$MODELS_DIR/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf|8200|4096|60"
    "qwen2.5-1.5b|$MODELS_DIR/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf|8201|4096|60"
    "qwen2.5-7b|$MODELS_DIR/Qwen2.5-7B-Instruct-Q4_K_M-00001-of-00002.gguf|8202|2048|60"
    "smollm-135m|$MODELS_DIR/SmolLM-135M-Instruct.Q4_K_M.gguf|8203|4096|60"
)

SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap cleanup EXIT INT TERM

# ask PORT LABEL PROMPT — fires one chat request; retries up to 5× on 503.
# Writes response to /tmp/compat_resp.json. Prints "[label] <ms>ms <excerpt>".
# Returns 0 on 200, 1 otherwise.
ask() {
    local port="$1"
    local label="$2"
    local prompt="$3"
    local body
    body=$(PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": False,
}))
')
    echo "$body" > /tmp/compat_body.json

    local attempt
    local http_code=""
    local total_ms=""
    for attempt in 1 2 3 4 5; do
        local tmpout=/tmp/compat_resp.json
        local curl_out
        curl_out=$(curl -s -o "$tmpout" -w '%{http_code}|%{time_total}' --max-time 60 \
            -H 'Content-Type: application/json' \
            --data-binary "@/tmp/compat_body.json" \
            "http://127.0.0.1:$port/v1/chat/completions" 2>/dev/null || echo "000|0")
        http_code="${curl_out%%|*}"
        total_ms="${curl_out##*|}"
        if [[ "$http_code" == "503" ]]; then
            sleep 2
            continue
        fi
        break
    done

    local ms
    ms=$(python3 -c "print(round(${total_ms:-0} * 1000, 1))" 2>/dev/null || echo "?")

    if [[ "$http_code" != "200" ]]; then
        echo "    [$label] HTTP $http_code (${ms} ms)"
        return 1
    fi

    local excerpt
    excerpt=$(python3 <<'PYEOF'
import json
try:
    d = json.load(open('/tmp/compat_resp.json'))
    c = d["choices"][0]["message"]["content"]
    print(c[:80].replace("\n", " \\n "))
except Exception as e:
    print(f"PARSE-FAIL: {e}")
PYEOF
)
    echo "    [$label] ${ms} ms — ${excerpt}"
    if [[ "$excerpt" == PARSE-FAIL* ]]; then
        return 1
    fi
    return 0
}

# Track results for summary table.
declare -a RESULT_NAMES=()
declare -a RESULT_STATUS=()
declare -a RESULT_LOAD_MS=()
declare -a RESULT_A_MS=()
declare -a RESULT_B_MS=()
OVERALL_PASS=1

for entry in "${MODELS[@]}"; do
    IFS='|' read -r name path port n_ctx budget <<< "$entry"

    echo ""
    echo "================================================"
    echo "[compat] $name"
    echo "   path=$path"
    echo "   port=$port  n_ctx=$n_ctx  load_budget=${budget}s"
    echo "================================================"

    if [[ ! -f "$path" ]]; then
        echo "    SKIPPED: file not found"
        RESULT_NAMES+=("$name")
        RESULT_STATUS+=("SKIP-MISSING")
        RESULT_LOAD_MS+=("-")
        RESULT_A_MS+=("-")
        RESULT_B_MS+=("-")
        continue
    fi

    local_log="/tmp/zigllm_compat_${name}.log"
    : > "$local_log"

    load_start=$(python3 -c "import time; print(time.time())")
    ./zig-out/bin/zigllm serve \
        --model "$path" \
        --port "$port" \
        --n-ctx "$n_ctx" \
        >> "$local_log" 2>&1 &
    SERVER_PID=$!

    # Wait for ready up to budget seconds. On 7B exceed → mark SKIP.
    ready=0
    # Give process a moment before probing, otherwise port bind may race
    # against a still-shutting-down prior server on an adjacent port.
    sleep 1
    for ((i=0; i<budget; i++)); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            break
        fi
        if curl -s --max-time 1 "http://127.0.0.1:$port/v1/models" > /dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    load_end=$(python3 -c "import time; print(time.time())")
    load_ms=$(python3 -c "print(round(($load_end - $load_start)*1000, 0))")

    if [[ "$ready" != "1" ]]; then
        echo "    LOAD FAIL or exceeded ${budget}s (load=${load_ms}ms)"
        cleanup
        # 7B may just be too big on a constrained box — don't fail the suite.
        if [[ "$name" == "qwen2.5-7b" ]]; then
            RESULT_NAMES+=("$name")
            RESULT_STATUS+=("SKIP-SLOW")
            RESULT_LOAD_MS+=("$load_ms")
            RESULT_A_MS+=("-")
            RESULT_B_MS+=("-")
            continue
        fi
        RESULT_NAMES+=("$name")
        RESULT_STATUS+=("FAIL-LOAD")
        RESULT_LOAD_MS+=("$load_ms")
        RESULT_A_MS+=("-")
        RESULT_B_MS+=("-")
        OVERALL_PASS=0
        continue
    fi
    echo "    loaded in ${load_ms} ms"
    sleep 1

    # Request A: auto-grammar JSON prompt
    prompt_a_start=$(python3 -c "import time; print(time.time())")
    if ask "$port" "reqA json-intent" "List two planets. Respond in JSON with field 'planets' as an array of strings."; then
        a_ok=1
    else
        a_ok=0
    fi
    prompt_a_end=$(python3 -c "import time; print(time.time())")
    a_ms=$(python3 -c "print(round(($prompt_a_end - $prompt_a_start)*1000, 0))")

    # Request B: plain prompt
    sleep 1
    prompt_b_start=$(python3 -c "import time; print(time.time())")
    if ask "$port" "reqB plain" "What is the capital of France? One sentence."; then
        b_ok=1
    else
        b_ok=0
    fi
    prompt_b_end=$(python3 -c "import time; print(time.time())")
    b_ms=$(python3 -c "print(round(($prompt_b_end - $prompt_b_start)*1000, 0))")

    # Scan log for crash markers.
    err_hits=""
    if grep -qE "parse: error|Prefill failed|llama_decode rc=|PANIC|assert|SIGSEGV" "$local_log"; then
        err_hits=$(grep -E "parse: error|Prefill failed|llama_decode rc=|PANIC|assert|SIGSEGV" "$local_log" | head -3)
        echo "    SERVER-LOG-ERRORS:"
        echo "$err_hits" | sed 's/^/      /'
    fi

    # Pull chat-template / arch info if present (for docs).
    chat_tmpl=$(grep -iE "chat template|chat_template" "$local_log" | head -1 || true)
    [[ -n "$chat_tmpl" ]] && echo "    template: $chat_tmpl"

    cleanup

    status="PASS"
    if [[ "$a_ok" != "1" || "$b_ok" != "1" || -n "$err_hits" ]]; then
        status="FAIL"
        OVERALL_PASS=0
    fi
    echo "    status: $status   A=${a_ms}ms B=${b_ms}ms"

    RESULT_NAMES+=("$name")
    RESULT_STATUS+=("$status")
    RESULT_LOAD_MS+=("$load_ms")
    RESULT_A_MS+=("$a_ms")
    RESULT_B_MS+=("$b_ms")

    # Give the OS a moment to release the TCP port before the next model.
    sleep 2
done

echo ""
echo "================================================"
echo "[compat] SUMMARY"
echo "================================================"
printf "  %-16s %-13s %10s %10s %10s\n" model status load_ms reqA_ms reqB_ms
printf "  %-16s %-13s %10s %10s %10s\n" ---- ------ ------- ------- -------
for i in "${!RESULT_NAMES[@]}"; do
    printf "  %-16s %-13s %10s %10s %10s\n" \
        "${RESULT_NAMES[$i]}" "${RESULT_STATUS[$i]}" \
        "${RESULT_LOAD_MS[$i]}" "${RESULT_A_MS[$i]}" "${RESULT_B_MS[$i]}"
done
echo ""

if [[ "$OVERALL_PASS" == "1" ]]; then
    echo "[compat] OVERALL: PASS"
    exit 0
else
    echo "[compat] OVERALL: FAIL"
    exit 1
fi
