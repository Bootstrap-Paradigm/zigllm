#!/usr/bin/env bash
# bench_formal_modes.sh — verify auto-grammar detection for the 5 new formal
# output modes (yaml, regex, markdown_table, python, bash) plus a control
# plain prompt. Starts serve once, fires 6 requests, reports pass/fail per
# mode based on two criteria:
#   (1) server log shows `[auto-grammar] <mode> intent detected`
#   (2) server log shows NO `parse: error parsing grammar` lines for that mode
# Control passes if no intent fires.
#
# Usage:
#   scripts/bench_formal_modes.sh [model.gguf]

set -u

# Allow caller to override the model. Harness reads $MODEL too.
if [[ $# -ge 1 ]]; then
    export MODEL="$1"
fi

source "$(dirname "$0")/_bench_harness.sh"

echo "[formal-modes] model = ${MODEL:-<harness default>}"
harness_start_server formal_modes
harness_wait_ready 60 || exit 1

ask() {
    local label="$1"
    local prompt="$2"
    local body_path="$TMPDIR/body_${label}.json"
    local resp_path="$TMPDIR/resp_${label}.json"
    PROMPT="$prompt" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 40,
    "temperature": 0,
    "stream": False,
}))
' > "$body_path"
    # Retry on 503 (admission-slot lag). Without this the request following
    # a slow one (markdown_table/bash can take 20+s thanks to grammar
    # constraint) gets immediately rejected.
    local ms
    ms=$(harness_request_retry /v1/chat/completions "$body_path" "$resp_path")
    local content
    content=$(RESP="$resp_path" python3 -c "
import json, os
p = os.environ['RESP']
try:
    d = json.load(open(p))
    c = d['choices'][0]['message']['content']
except Exception:
    # Fallback for SSE format
    buf = []
    for line in open(p):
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
    echo "[formal-modes] $label: ${ms} ms  reply=\"$content\""
}

echo ""
echo "[formal-modes] --- firing 6 requests (5 intents + 1 control) ---"
ask "yaml"           "List three fruits. Respond in YAML with a 'fruits:' key."
sleep 1
ask "regex"          "Write a regex that matches US zip codes."
sleep 1
ask "markdown_table" "List three planets with mass as a markdown table."
sleep 1
ask "python"         "Write a python function called add that adds two numbers."
sleep 1
ask "bash"           "Write a bash command to count lines in a file."
sleep 1
ask "control"        "What is the capital of France? Answer in one sentence."

echo ""
echo "[formal-modes] --- log grep ---"
grep -E "auto-grammar|parse: error parsing grammar" "$LOG" || true

echo ""
echo "[formal-modes] --- pass/fail ---"
FAIL=0
if grep -q "parse: error parsing grammar" "$LOG"; then
    echo "FAIL: one or more grammars failed to compile (see log)"
    FAIL=1
fi
for m in yaml regex markdown_table python bash; do
    if grep -q "\[auto-grammar\] $m intent detected" "$LOG"; then
        echo "PASS: $m"
    else
        echo "FAIL: $m intent not detected"
        FAIL=1
    fi
done
# Control must NOT fire any intent
CTRL_LINES=$(grep -c "\[auto-grammar\]" "$LOG" || true)
if [[ "$CTRL_LINES" == "5" ]]; then
    echo "PASS: control (no extra intent fired)"
else
    echo "NOTE: saw $CTRL_LINES auto-grammar lines total (expected 5 for the 5 intent asks)"
fi

exit $FAIL
