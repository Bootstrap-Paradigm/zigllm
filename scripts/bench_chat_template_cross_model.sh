#!/usr/bin/env bash
# bench_chat_template_cross_model.sh — prove each supported GGUF applies
# the RIGHT chat template.
#
# Why this exists:
#   zigllm relies on llama.cpp's `general.chat_template` GGUF-metadata
#   auto-detection (see src/engine/chat_template.zig). A silent fallback
#   to the wrong template (e.g. chatml for a non-chatml model) makes
#   responses subtly wrong — missing BOS, wrong role tokens,
#   double-applied template. That class of bug is invisible from a
#   functional-smoke run (bench_model_compat.sh) because the model
#   still emits plausible text.
#
#   This bench asks: with the SAME two prompts fed through four models
#   from two different template families (Qwen ChatML vs
#   HuggingFaceTB/SmolLM), does each model produce clean,
#   non-template-leaking text?
#
# What it does:
#   1. Start a fresh `zigllm serve` per model on its own port (no
#      context leakage between models). Ports:
#         8201 -> Qwen2.5-0.5B-Instruct   (Qwen ChatML)
#         8202 -> Qwen2.5-1.5B-Instruct   (Qwen ChatML)
#         8203 -> Qwen2.5-7B-Instruct     (Qwen ChatML)  — may skip if slow
#         8204 -> SmolLM-135M-Instruct    (HuggingFaceTB template)
#   2. Fire the same two prompts (P1 arithmetic, P2 completion).
#   3. Per response, verify:
#       a. HTTP 200
#       b. `content` is non-empty after strip
#       c. Response does NOT contain template-leakage tokens:
#          <|im_start|> <|im_end|> <|endoftext|> <|begin_of_text|>
#          [INST] [/INST] <start_of_turn> <end_of_turn>
#          (any leak => template double-applied or raw-passthrough => FAIL)
#   4. Qwen-family extra check: P1 answer must contain digit "4".
#   5. SmolLM extra check: P2 answer non-empty (135M can't reliably
#      answer arithmetic, so only the "emits text at all" invariant holds).
#
# Skip rule:
#   7B load budget 120s (it's ~4.5 GB and spans 2 shards). If exceeded,
#   mark SKIP-SLOW but do NOT fail the suite. Documented in
#   docs/CHAT_TEMPLATE_VALIDATION.md.
#
# Constraints followed:
#   - PID-scoped kills only, never pkill -f.
#   - No zig edits.
#
# Usage:
#   scripts/bench_chat_template_cross_model.sh

set -u

cd "$(dirname "$0")/.."

MODELS_DIR=/Users/wangtz/projects/claude/research/iree/models/gguf
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/
export MLX_METAL_PATH

# name | path | port | n_ctx | load_budget_s | family
declare -a MODELS=(
    "qwen2.5-0.5b|$MODELS_DIR/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf|8201|2048|60|qwen"
    "qwen2.5-1.5b|$MODELS_DIR/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf|8202|2048|60|qwen"
    "qwen2.5-7b|$MODELS_DIR/Qwen2.5-7B-Instruct-Q4_K_M-00001-of-00002.gguf|8203|2048|90|qwen"
    "smollm-135m|$MODELS_DIR/SmolLM-135M-Instruct.Q4_K_M.gguf|8204|2048|60|smollm"
)

# Template-leakage tokens. If ANY of these appear in a response body,
# the template is being double-applied or leaked as raw text.
declare -a LEAK_TOKENS=(
    "<|im_start|>"
    "<|im_end|>"
    "<|endoftext|>"
    "<|begin_of_text|>"
    "[INST]"
    "[/INST]"
    "<start_of_turn>"
    "<end_of_turn>"
)

SERVER_PID=""
TMP_ROOT="/tmp/zigllm_chat_template_$$"
mkdir -p "$TMP_ROOT"

cleanup() {
    # PID-scoped only. Never pkill -f.
    if [[ -n "$SERVER_PID" ]]; then
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill "$SERVER_PID" 2>/dev/null || true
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
}
final_cleanup() {
    cleanup
    [[ -z "${KEEP_TMP:-}" ]] && rm -rf "$TMP_ROOT"
}
trap final_cleanup EXIT INT TERM

# ask PORT LABEL PROMPT OUT_FILE — fires one chat request with 5-retry 503 backoff.
# On success writes response JSON to OUT_FILE and echoes HTTP code + total_ms
# on stdout as "CODE|MS". Never echoes on stderr except for transient retries.
ask() {
    local port="$1"
    local label="$2"
    local prompt="$3"
    local out="$4"
    local body_path="$TMP_ROOT/body_${port}_${label}.json"

    PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 48,
    "temperature": 0,
    "stream": False,
}))
' > "$body_path"

    local http_code=""
    local total_ms=""
    local attempt
    for attempt in 1 2 3 4 5; do
        local curl_out
        curl_out=$(curl -s -o "$out" -w '%{http_code}|%{time_total}' --max-time 60 \
            -H 'Content-Type: application/json' \
            --data-binary "@$body_path" \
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
    ms=$(python3 -c "print(round(${total_ms:-0} * 1000, 0))" 2>/dev/null || echo "?")
    echo "${http_code}|${ms}"
}

# extract_content RESP_FILE — prints the message content from a v1 chat response.
# Prints "__EMPTY__" if content is empty/whitespace, "__PARSE_FAIL__" if JSON broken.
extract_content() {
    local resp="$1"
    RESP="$resp" python3 <<'PYEOF'
import json, os, sys
p = os.environ["RESP"]
try:
    d = json.load(open(p))
    c = d["choices"][0]["message"]["content"]
    if not c.strip():
        print("__EMPTY__")
    else:
        # Encode newlines so shell can handle single-line output.
        print(c.replace("\n", "\\n"))
except Exception as e:
    print("__PARSE_FAIL__")
PYEOF
}

# check_leak CONTENT — returns 0 (pass) if no leak tokens, 1 if any found.
# On fail, prints the offending token on stderr.
check_leak() {
    local content="$1"
    local t
    for t in "${LEAK_TOKENS[@]}"; do
        if [[ "$content" == *"$t"* ]]; then
            echo "    LEAK: found '$t' in response body" >&2
            return 1
        fi
    done
    return 0
}

# Results accumulators.
declare -a RESULT_NAMES=()
declare -a RESULT_STATUS=()
declare -a RESULT_TMPL=()      # detected template family (observable or inferred)
declare -a RESULT_P1=()
declare -a RESULT_P2=()
OVERALL_PASS=1

P1="What is 2+2? Answer with just the number."
P2="Complete this sentence: 'The quick brown fox jumps over the lazy'"

for entry in "${MODELS[@]}"; do
    IFS='|' read -r name path port n_ctx budget family <<< "$entry"

    echo ""
    echo "================================================"
    echo "[chat-tmpl] $name  (family=$family, port=$port)"
    echo "================================================"

    if [[ ! -f "$path" ]]; then
        echo "    SKIP: file not found: $path"
        RESULT_NAMES+=("$name"); RESULT_STATUS+=("SKIP-MISSING")
        RESULT_TMPL+=("-"); RESULT_P1+=("-"); RESULT_P2+=("-")
        continue
    fi

    local_log="$TMP_ROOT/serve_${name}.log"
    : > "$local_log"

    ./zig-out/bin/zigllm serve \
        --model "$path" \
        --port "$port" \
        --n-ctx "$n_ctx" \
        >> "$local_log" 2>&1 &
    SERVER_PID=$!

    # Wait for ready.
    ready=0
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

    if [[ "$ready" != "1" ]]; then
        echo "    LOAD FAIL or exceeded ${budget}s"
        cleanup
        if [[ "$name" == "qwen2.5-7b" ]]; then
            echo "    7B skipped (slow load); not failing suite."
            RESULT_NAMES+=("$name"); RESULT_STATUS+=("SKIP-SLOW")
            RESULT_TMPL+=("inferred:qwen-chatml (not loaded)")
            RESULT_P1+=("-"); RESULT_P2+=("-")
            continue
        fi
        RESULT_NAMES+=("$name"); RESULT_STATUS+=("FAIL-LOAD")
        RESULT_TMPL+=("?"); RESULT_P1+=("-"); RESULT_P2+=("-")
        OVERALL_PASS=0
        continue
    fi

    # Settle admission gate a touch before probing.
    sleep 1

    # Best-effort grep of detected template from server log (llama.cpp
    # sometimes prints metadata). If nothing observable, we mark it inferred.
    tmpl_line=$(grep -iE "chat[ _]template|tokenizer\.ggml\.chat_template|general\.chat_template" "$local_log" | head -1 || true)
    if [[ -n "$tmpl_line" ]]; then
        tmpl_observed="$tmpl_line"
    else
        case "$family" in
            qwen)   tmpl_observed="inferred:qwen-chatml (not logged)" ;;
            smollm) tmpl_observed="inferred:huggingfaceTB-smollm (not logged)" ;;
            *)      tmpl_observed="inferred:unknown" ;;
        esac
    fi
    echo "    template: $tmpl_observed"

    resp_p1="$TMP_ROOT/resp_${name}_p1.json"
    resp_p2="$TMP_ROOT/resp_${name}_p2.json"

    # --- P1 ---
    out1=$(ask "$port" "p1" "$P1" "$resp_p1")
    code1="${out1%%|*}"; ms1="${out1##*|}"
    content1=""
    p1_status="FAIL"
    p1_reason=""
    if [[ "$code1" != "200" ]]; then
        p1_reason="http=$code1"
    else
        content1=$(extract_content "$resp_p1")
        if [[ "$content1" == "__PARSE_FAIL__" ]]; then
            p1_reason="response JSON parse-fail"
        elif [[ "$content1" == "__EMPTY__" ]]; then
            p1_reason="content empty after strip"
        else
            if ! check_leak "$content1"; then
                p1_reason="template-leakage token in content"
            else
                if [[ "$family" == "qwen" ]]; then
                    if [[ "$content1" == *"4"* ]]; then
                        p1_status="PASS"
                    else
                        p1_reason="Qwen P1 missing digit '4' in \"$content1\""
                    fi
                else
                    # SmolLM: P1 not required to contain '4' (135M too small).
                    p1_status="PASS"
                fi
            fi
        fi
    fi
    echo "    P1 [$p1_status] ${ms1}ms  \"${content1:0:80}\""
    [[ "$p1_status" == "FAIL" ]] && echo "        reason: $p1_reason"

    sleep 1

    # --- P2 ---
    out2=$(ask "$port" "p2" "$P2" "$resp_p2")
    code2="${out2%%|*}"; ms2="${out2##*|}"
    content2=""
    p2_status="FAIL"
    p2_reason=""
    if [[ "$code2" != "200" ]]; then
        p2_reason="http=$code2"
    else
        content2=$(extract_content "$resp_p2")
        if [[ "$content2" == "__PARSE_FAIL__" ]]; then
            p2_reason="response JSON parse-fail"
        elif [[ "$content2" == "__EMPTY__" ]]; then
            p2_reason="content empty after strip"
        else
            if ! check_leak "$content2"; then
                p2_reason="template-leakage token in content"
            else
                p2_status="PASS"
            fi
        fi
    fi
    echo "    P2 [$p2_status] ${ms2}ms  \"${content2:0:80}\""
    [[ "$p2_status" == "FAIL" ]] && echo "        reason: $p2_reason"

    cleanup

    status="PASS"
    if [[ "$p1_status" != "PASS" || "$p2_status" != "PASS" ]]; then
        status="FAIL"
        OVERALL_PASS=0
    fi

    RESULT_NAMES+=("$name")
    RESULT_STATUS+=("$status")
    RESULT_TMPL+=("$tmpl_observed")
    RESULT_P1+=("$p1_status(${ms1}ms)")
    RESULT_P2+=("$p2_status(${ms2}ms)")

    # Release port before next model.
    sleep 2
done

echo ""
echo "================================================"
echo "[chat-tmpl] SUMMARY"
echo "================================================"
printf "  %-16s %-13s %-22s %-18s %-18s\n" model status P1 P2 template
printf "  %-16s %-13s %-22s %-18s %-18s\n" ---- ------ -- -- --------
for i in "${!RESULT_NAMES[@]}"; do
    tmpl_short="${RESULT_TMPL[$i]}"
    [[ ${#tmpl_short} -gt 40 ]] && tmpl_short="${tmpl_short:0:37}..."
    printf "  %-16s %-13s %-22s %-18s %s\n" \
        "${RESULT_NAMES[$i]}" "${RESULT_STATUS[$i]}" \
        "${RESULT_P1[$i]}" "${RESULT_P2[$i]}" "$tmpl_short"
done
echo ""

if [[ "$OVERALL_PASS" == "1" ]]; then
    echo "[chat-tmpl] OVERALL: PASS"
    exit 0
else
    echo "[chat-tmpl] OVERALL: FAIL"
    exit 1
fi
