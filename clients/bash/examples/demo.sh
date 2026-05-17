#!/usr/bin/env bash
# Runs 5 demo scenarios against a running zigllm server and asserts each.
# Mirrors the Python/TS examples. Depends on the $ZIGLLM port already being up.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLI="$SCRIPT_DIR/../zigllm"
PORT="${ZIGLLM_PORT:-8171}"
ENDPOINT="http://127.0.0.1:$PORT"

have_jq=0; command -v jq >/dev/null 2>&1 && have_jq=1
have_py=0; command -v python3 >/dev/null 2>&1 && have_py=1

pass=0; fail=0; declare -a RESULTS

# Retry a `zigllm chat ...` call up to 6 times on transient HTTP 503 "Server busy".
# The server releases slots asynchronously; a sub-second wait is enough.
chat_retry() {
  local out rc
  for attempt in 1 2 3 4 5 6; do
    out=$("$CLI" chat --model-endpoint "$ENDPOINT" "$@" 2>&1)
    rc=$?
    if [ $rc -eq 0 ] && ! printf '%s' "$out" | grep -q '^HTTP 503:'; then
      printf '%s' "$out"
      return 0
    fi
    sleep "0.$((3 * attempt))"
  done
  printf '%s' "$out"
  return 1
}

check() {
  local name="$1" rc="$2"
  if [ "$rc" -eq 0 ]; then
    printf "  PASS  %s\n" "$name"; pass=$((pass+1)); RESULTS+=("PASS $name")
  else
    printf "  FAIL  %s\n" "$name"; fail=$((fail+1)); RESULTS+=("FAIL $name")
  fi
}

echo "================================================================"
echo "demo 01_basic: non-streaming hello"
echo "================================================================"
set +e
reply=$(chat_retry --max-tokens 32 "Say hello in exactly three words.")
rc=$?
set -e 2>/dev/null || true
echo "reply: $reply"
ok=0
[ "$rc" -eq 0 ] && [ -n "$(echo "$reply" | tr -d '[:space:]')" ] && ok=1
check "01_basic" $([ $ok -eq 1 ] && echo 0 || echo 1)

echo
echo "================================================================"
echo "demo 02_streaming: SSE deltas"
echo "================================================================"
tmp=$(mktemp)
set +e
rc=1
for attempt in 1 2 3 4 5 6; do
  "$CLI" chat --stream --model-endpoint "$ENDPOINT" --max-tokens 48 "Count from one to five." > "$tmp" 2>&1
  rc=$?
  # Detect 503 in the stream output (curl doesn't fail on 503 with -N since body is still returned)
  if [ $rc -eq 0 ] && ! grep -q '^Server busy' "$tmp"; then
    break
  fi
  sleep "0.$((3 * attempt))"
done
set -e 2>/dev/null || true
echo "streamed output:"
cat "$tmp"
txt=$(cat "$tmp" | tr -d '[:space:]')
ok=0
[ "$rc" -eq 0 ] && [ -n "$txt" ] && [ "${#txt}" -gt 3 ] && ok=1
rm -f "$tmp"
check "02_streaming" $([ $ok -eq 1 ] && echo 0 || echo 1)

echo
echo "================================================================"
echo "demo 03_json_mode: JSON auto-grammar"
echo "================================================================"
json_prompt="Give me a single JSON object describing a fruit with fields name (string), color (string), and weight_g (integer). Respond in JSON only, no prose."
set +e
reply=$(chat_retry --max-tokens 96 "$json_prompt")
rc=$?
set -e 2>/dev/null || true
echo "raw reply: $reply"
ok=0
if [ "$rc" -eq 0 ]; then
  snippet=$(echo "$reply" | sed -E 's/^```(json)?//; s/```$//' | tr -d '\r')
  snippet=$(echo "$snippet" | awk '/\{/{flag=1} flag{print} /\}/{last=NR} END{}')
  # Just try to parse whatever's between first { and last }
  inner=$(echo "$reply" | python3 -c '
import sys,re,json
t=sys.stdin.read().strip()
t=re.sub(r"^```(?:json)?\s*","",t); t=re.sub(r"\s*```$","",t)
a=t.find("{"); b=t.rfind("}")
if a<0 or b<=a: sys.exit(1)
s=t[a:b+1]
json.loads(s)
sys.stdout.write(s)')
  [ $? -eq 0 ] && [ -n "$inner" ] && ok=1
  echo "parsed: $inner"
fi
check "03_json_mode" $([ $ok -eq 1 ] && echo 0 || echo 1)

echo
echo "================================================================"
echo "demo 04_sql_mode: SQL auto-grammar"
echo "================================================================"
sql_prompt="Write a SQL query that selects the name and age columns from a table called users where age is greater than 18. Return only the SQL query, no explanation."
set +e
reply=$(chat_retry --max-tokens 96 "$sql_prompt")
rc=$?
set -e 2>/dev/null || true
echo "raw reply: $reply"
ok=0
if [ "$rc" -eq 0 ] && echo "$reply" | grep -qi 'SELECT'; then
  ok=1
fi
check "04_sql_mode" $([ $ok -eq 1 ] && echo 0 || echo 1)

echo
echo "================================================================"
echo "demo 05_cached_prompt: prefix cache hit on second call"
echo "================================================================"
long_system="You are a precise assistant. Follow every instruction exactly. When responding, be brief and direct. If the user asks a math question, answer with a single number. If the user asks for a fact, answer with one short sentence. Never apologize, never add disclaimers, never add chit-chat. You speak only English. You are deterministic under temperature zero. Your outputs are consumed by automated tests, so consistency matters more than creativity. Do not invent context that was not provided."
echo "prefix length: ${#long_system}"

# direct curl so we can read usage.cached_tokens
sys_esc=$(printf '%s' "$long_system" | python3 -c 'import json,sys; sys.stdout.write(json.dumps(sys.stdin.read()))')
call_chat() {
  local user="$1"
  local u_esc; u_esc=$(printf '%s' "$user" | python3 -c 'import json,sys; sys.stdout.write(json.dumps(sys.stdin.read()))')
  local payload="{\"messages\":[{\"role\":\"system\",\"content\":$sys_esc},{\"role\":\"user\",\"content\":$u_esc}],\"max_tokens\":16,\"temperature\":0.0,\"stream\":false}"
  local out code
  for attempt in 1 2 3 4 5 6; do
    out=$(curl -sS --max-time 120 -w '\n__HTTP__%{http_code}' -H "Content-Type: application/json" -X POST \
      -d "$payload" "$ENDPOINT/v1/chat/completions")
    code="${out##*__HTTP__}"
    out="${out%__HTTP__*}"; out="${out%$'\n'}"
    if [ "$code" = "200" ]; then printf '%s' "$out"; return 0; fi
    sleep "0.$((3 * attempt))"
  done
  printf '%s' "$out"
  return 1
}
read_usage() {
  local body="$1" field="$2"
  if [ "$have_jq" -eq 1 ]; then
    printf '%s' "$body" | jq -r ".usage.$field // 0"
  else
    printf '%s' "$body" | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print(d.get('usage',{}).get('$field',0))"
  fi
}

resp1=$(call_chat "What is 7 plus 8?")
echo "call 1 usage:"
read_usage "$resp1" prompt_tokens
read_usage "$resp1" cached_tokens
sleep 0.4
resp2=$(call_chat "What is the capital of France?")
prompt2=$(read_usage "$resp2" prompt_tokens)
cached2=$(read_usage "$resp2" cached_tokens)
echo "call 2 prompt_tokens=$prompt2 cached_tokens=$cached2"
ok=0
if [ -n "$cached2" ] && [ "$cached2" -gt 0 ] 2>/dev/null && [ "$cached2" -le "$prompt2" ] 2>/dev/null; then
  ok=1
fi
check "05_cached_prompt" $([ $ok -eq 1 ] && echo 0 || echo 1)

echo
echo "================================================================"
echo "SUMMARY"
echo "================================================================"
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo
total=$((pass+fail))
if [ "$fail" -gt 0 ]; then
  echo "RESULT: $fail/$total scenarios failed"
  exit 1
fi
echo "RESULT: $pass/$total scenarios passed"
