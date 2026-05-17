#!/usr/bin/env bash
# audit_all_grammars.sh — self-audit that every built-in auto-grammar
# actually compiles cleanly when triggered by its intent phrase.
#
# E档 agent noted a latent "parse: error parsing grammar: expecting
# newline or end" in one of the auto-grammars. This audits ALL 12
# modes in one server instance, greps the log, and FAILS if any mode
# fires but emits a parse error.

set -u
MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8185
LOG=/tmp/zigllm_audit_grammars.log
SERVER_PID=""

cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

cd "$(dirname "$0")/.."

echo "[audit] model = $MODEL"
echo "[audit] starting serve on :$PORT"
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve --model "$MODEL" --port $PORT --n-ctx 4096 > "$LOG" 2>&1 &
SERVER_PID=$!
for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

# Warm chat engine past the 503-startup window
for i in {1..30}; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 \
        -H 'Content-Type: application/json' \
        --data-binary '{"messages":[{"role":"user","content":"x"}],"max_tokens":1,"stream":false}' \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    [[ "$code" = "200" ]] && break
    sleep 1
done

# For each of 12 modes, send one intent-prompt + verify response
# AND verify the server log did not append a parse error during this
# request.
PASS=0
FAIL=0
FAIL_MODES=()

fire() {
    local mode="$1"
    local prompt="$2"
    # Snapshot the current log length; any new parse errors after this
    # point are attributable to THIS request.
    local pre_lines
    pre_lines=$(wc -l < "$LOG")
    local body
    body=$(PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages":[{"role":"user","content":os.environ["PROMPT"]}],
    "max_tokens":20,"temperature":0,"stream":False
}))
')
    # Overwrite response file so we don't show stale content on failure.
    : > /tmp/audit_resp.json
    # Retry up to 8 times on 503 (admission slot release lag, audit #5).
    local code
    for try in 1 2 3 4 5 6 7 8; do
        code=$(curl -s -o /tmp/audit_resp.json -w '%{http_code}' \
            --max-time 30 -H 'Content-Type: application/json' \
            --data-binary "$body" \
            "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null || echo "000")
        [[ "$code" = "200" ]] && break
        sleep 2
    done
    local post_lines
    post_lines=$(wc -l < "$LOG")
    # Only grep the NEW log tail for parse errors.
    local parse_err
    parse_err=$(tail -n $((post_lines - pre_lines)) "$LOG" | grep -c "parse: error parsing grammar" || true)
    # Verify grammar fired (log contains "auto-grammar ... $mode intent")
    local fired
    fired=$(tail -n $((post_lines - pre_lines)) "$LOG" | grep -c "auto-grammar.*${mode}" || true)
    local content
    content=$(python3 -c "
import json
try:
    d=json.load(open('/tmp/audit_resp.json'))
    print(d['choices'][0]['message']['content'][:80].replace(chr(10),'\\\\n'))
except Exception as e: print('PARSE_FAIL:',e)
")
    if [[ "$code" = "200" && "$parse_err" = "0" && "$fired" -gt 0 ]]; then
        PASS=$((PASS+1))
        printf "  %-20s PASS (http=%s, fired=%s, parse_err=%s) -> %s\n" "$mode" "$code" "$fired" "$parse_err" "$content"
    else
        FAIL=$((FAIL+1))
        FAIL_MODES+=("$mode")
        printf "  %-20s FAIL (http=%s, fired=%s, parse_err=%s) -> %s\n" "$mode" "$code" "$fired" "$parse_err" "$content"
    fi
}

echo ""
echo "[audit] firing one intent prompt per mode ..."
fire json            "Respond in JSON format with a field 'color' set to red."
fire sql             "Write a SQL query to select all users from the users table."
fire yaml            "Output YAML with a 'name' key equal to 'Alice'."
fire regex           "Provide a regular expression that matches a valid email address."
fire markdown_table  "Return as a markdown table with columns Name and Age."
fire python          "Write a Python function that adds two numbers."
fire bash            "Write a bash script that prints hello."
fire html            "Respond in HTML with a single paragraph saying hi."
fire toml            "Write a TOML config with a section called server."
fire ini             "Write an INI file with a section settings and a key port equal to 8080."
fire csv             "Output CSV with two rows: name,age then Alice,30."

echo ""
echo "[audit] summary:"
echo "  passed: $PASS"
echo "  failed: $FAIL"
if [[ $FAIL -gt 0 ]]; then
    echo "  failed modes: ${FAIL_MODES[*]}"
    echo ""
    echo "[audit] all parse errors in server log this run:"
    grep "parse: error parsing grammar" "$LOG" | head -20
    exit 1
fi
echo ""
echo "[audit] every mode fires + no parse errors — grammars are clean."
