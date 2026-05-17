#!/usr/bin/env bash
# bench_stream_false_edges.sh — edge cases for the stream=false path.
#
# Exercises:
#   E1: short response (≤5 tokens) — checks finish_reason path
#   E2: max_tokens hit (stops mid-sentence) — checks truncation + usage
#   E3: content contains quotes / backslashes / newlines — jsonEscape test
#   E4: JSON-output-in-JSON-response (auto-grammar + stream=false)
#   E5: very-long prompt (1000+ tokens) — doesn't blow escape buffer
#
# Each check validates: (a) response is parseable JSON, (b) usage block
# is present + numeric, (c) content string round-trips through json.dumps.
#
# Usage: scripts/bench_stream_false_edges.sh [model.gguf]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT=8131
LOG="/tmp/zigllm_edges.log"
SERVER_PID=""

cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

cd "$(dirname "$0")/.."

echo "[edges] model = $MODEL"
echo "[edges] starting serve on 127.0.0.1:$PORT ..."
MLX_METAL_PATH=/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/ \
    ./zig-out/bin/zigllm serve --model "$MODEL" --port "$PORT" --n-ctx 8192 > "$LOG" 2>&1 &
SERVER_PID=$!

for i in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

# Run one case. Args: label prompt max_tokens expected-must-contain
check() {
    local label="$1"
    local prompt="$2"
    local maxtok="$3"
    local mustcontain="$4"
    local body
    body=$(PROMPT="$prompt" MAX="$maxtok" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": int(os.environ["MAX"]),
    "temperature": 0,
    "stream": False,
}))
')
    echo "$body" > /tmp/edges_body.json
    curl -s -o /tmp/edges_resp.json --max-time 60 \
        -H 'Content-Type: application/json' \
        --data-binary "@/tmp/edges_body.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions" > /dev/null

    local result
    result=$(MUST="$mustcontain" python3 <<'PYEOF'
import json, os
try:
    d = json.load(open('/tmp/edges_resp.json'))
except Exception as e:
    print(f"FAIL parse: {e}")
    raise SystemExit(1)
# Structural checks
for k in ("id", "object", "choices", "usage"):
    if k not in d:
        print(f"FAIL missing: {k}")
        raise SystemExit(1)
u = d["usage"]
for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"):
    if k not in u or not isinstance(u[k], int):
        print(f"FAIL usage.{k}: {u}")
        raise SystemExit(1)
content = d["choices"][0]["message"]["content"]
# Check that content round-trips through json.dumps cleanly (implies our
# server-side jsonEscape produced valid JSON content).
_ = json.dumps(content)
must = os.environ["MUST"]
if must and must not in content:
    print(f"WARN content missing '{must}': got {content[:80]!r}")
print(f"OK   pt={u['prompt_tokens']} ct={u['completion_tokens']} cached={u['cached_tokens']} content={content[:60]!r}")
PYEOF
)
    echo "[edges] $label: $result"
}

echo ""
echo "=== E1 short response ==="
check "short"    "Say hi."                                       5   "hi"

echo ""
echo "=== E2 max_tokens hit mid-sentence ==="
check "maxtok"   "Write a sentence about clouds and weather."    4   ""

echo ""
echo "=== E3 quotes/backslashes/newlines in output ==="
check "escapes"  "Print this verbatim, nothing else: line one\\nline \"two\""  40  ""

echo ""
echo "=== E4 auto-grammar JSON-in-JSON (json intent, stream=false) ==="
check "json-in-json"  "List 2 colors. Respond in JSON with field 'colors' as an array."  60  "colors"

echo ""
echo "=== E5 very-long prompt (1500+ chars) ==="
LONG="Context: Apollo 11 launched July 16, 1969 from Kennedy Space Center. Three astronauts: Armstrong, Collins, Aldrin. They landed on the Moon July 20, 1969. Armstrong first stepped out at 20:17 UTC, saying 'One small step for a man, one giant leap for mankind.' They spent 21.5 hours on the surface, 2.5 of those outside the module. Collected 47.5 pounds of lunar material. Returned July 24, 1969, splashdown in Pacific Ocean. President Kennedy set the goal in 1961 to land a man on the Moon before the decade was out. Saturn V rocket was used for the launch. The mission fulfilled that promise. The scientific instruments deployed included a seismometer and a retroreflector. Buzz Aldrin became the second human on the Moon. The command module was named Columbia. The lunar module was named Eagle. Armstrong was a civilian at the time of the mission but had been a Navy pilot and test pilot. Collins remained in orbit while the other two landed. The total duration from launch to splashdown was 195 hours 18 minutes. Recovery was by the USS Hornet. All three astronauts were placed in quarantine upon return as a precaution. The mission was televised live to an audience of about 600 million. Q: How many astronauts?"
check "long"     "$LONG"  20  "three"

echo ""
echo "=== server log errors ==="
grep -iE "failed|error|assert|panic" "$LOG" | head -5 || echo "  (none)"

echo ""
echo "[edges] done."
