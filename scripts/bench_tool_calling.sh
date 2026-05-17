#!/usr/bin/env bash
# bench_tool_calling.sh — verify OpenAI-compliant tool_calls[] response
# shape. Qwen 2.5 is trained to emit <tool_call>{...}</tool_call> markers
# when prompted with a system prompt describing available tools.

set -u

# Allow caller to override the model. Harness reads $MODEL too.
if [[ $# -ge 1 ]]; then
    export MODEL="$1"
fi

cd "$(dirname "$0")/.."
source "$(dirname "$0")/_bench_harness.sh"

harness_start_server tool_calling
harness_wait_ready 60 || exit 1

# Qwen 2.5 system prompt that teaches the model to emit tool_call markers.
# This is the standard Qwen chat-template convention.
SYSTEM='You are a helpful assistant with access to tools. When you need to call a tool, output <tool_call>{"name":"tool_name","arguments":{...}}</tool_call> and nothing else. Available tools: get_weather(city: string) returns current weather.'

USER='What is the weather in Paris?'

BODY_PATH="$TMPDIR/tool_body.json"
RESP_PATH="$TMPDIR/tool_resp.json"

SYS="$SYSTEM" USR="$USER" python3 -c '
import json, os
print(json.dumps({
    "messages":[
        {"role":"system","content":os.environ["SYS"]},
        {"role":"user","content":os.environ["USR"]}
    ],
    "max_tokens": 200,
    "temperature": 0,
    "stream": False
}))
' > "$BODY_PATH"

# Fire with retry-on-503 via harness.
harness_request_retry /v1/chat/completions "$BODY_PATH" "$RESP_PATH" > /dev/null || true

echo "=== response shape ==="
RESP="$RESP_PATH" python3 <<'PYEOF'
import json, os, sys
d = json.load(open(os.environ['RESP']))
print(json.dumps(d, indent=2)[:800])

msg = d['choices'][0]['message']
fr  = d['choices'][0]['finish_reason']

errors = []
if 'tool_calls' in msg:
    # OpenAI-compliant tool_calls path
    if msg.get('content') not in (None, ''):
        errors.append(f"content should be null when tool_calls present, got {msg.get('content')!r}")
    tc = msg['tool_calls'][0]
    if tc.get('type') != 'function':
        errors.append(f"type={tc.get('type')}")
    fn = tc.get('function', {})
    if not fn.get('name'):
        errors.append(f"function.name empty")
    args = fn.get('arguments', '')
    if not isinstance(args, str):
        errors.append(f"arguments must be string (got {type(args).__name__})")
    else:
        try:
            json.loads(args)
        except Exception as e:
            errors.append(f"arguments is not valid JSON: {e} value={args[:100]}")
    if fr != 'tool_calls':
        errors.append(f"finish_reason={fr} expected tool_calls")
    if errors:
        print("FAIL:")
        for e in errors: print("  -", e)
        sys.exit(1)
    print(f"PASS: tool_calls[0].function.name={fn['name']} args={args[:80]}")
else:
    # Model didn't emit a tool_call marker. Still acceptable for this
    # bench — we can't guarantee the model does. But we fail if the
    # content INCLUDES <tool_call> string that we failed to capture.
    content = msg.get('content', '')
    if '<tool_call>' in content:
        print(f"FAIL: response content contains raw <tool_call> marker — capture path broken. content={content[:200]}")
        sys.exit(1)
    print(f"NOTE: model did not emit a tool_call (got finish_reason={fr}). content={content[:120]}")
    print("PASS: fallback path clean (no leaked markers)")
PYEOF
rc=$?

echo ""
echo "=== exit ==="
if [ $rc -eq 0 ]; then echo "[tool-calling] PASSED"; else echo "[tool-calling] FAILED"; exit 1; fi
