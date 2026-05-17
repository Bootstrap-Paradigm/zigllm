#!/usr/bin/env bash
# bench_prom_endpoint.sh — smoke test for /metrics/prom (Prometheus text
# exposition format). Grafana / Prometheus scrape this directly.
#
# What it does:
#   1. Start `zigllm serve --prefix-cache` on a non-standard port.
#   2. Fire 3 JSON-intent requests (same grammar across two of them) so the
#      grammar-prototype cache is exercised → ≥1 miss, ≥1 hit.
#   3. Curl /metrics/prom.
#   4. Assert:
#        - HTTP 200
#        - Content-Type starts with `text/plain`
#        - All 8 required metric names appear
#        - At least one of grammar_cache_hits / _misses has value > 0
#        - Every non-blank line matches the Prom lexical grammar
#          `^(# (HELP|TYPE) |zigllm_)`
#
# Exit 0 on all asserts pass; exit 1 on any failure.
#
# Usage:
#   scripts/bench_prom_endpoint.sh [model.gguf]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT="${PORT:-8143}"
SERVER_PID=""
LOG="/tmp/zigllm_prom_endpoint.log"
PROM_TXT="/tmp/zigllm_metrics_prom.txt"
PROM_HDR="/tmp/zigllm_metrics_prom.hdr"

cleanup() {
    [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

if [[ ! -f "$MODEL" ]]; then
    echo "[prom-endpoint] ERROR: model not found: $MODEL"
    echo "[prom-endpoint] pass a .gguf path as arg 1"
    exit 1
fi

echo "[prom-endpoint] model = $MODEL"
echo "[prom-endpoint] port  = $PORT"
echo "[prom-endpoint] starting serve (with --prefix-cache) ..."
./zig-out/bin/zigllm serve \
    --model "$MODEL" \
    --port "$PORT" \
    --n-ctx 4096 \
    --prefix-cache \
    > "$LOG" 2>&1 &
SERVER_PID=$!

# Wait for server ready
for _ in {1..60}; do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    sleep 1
done
sleep 1

ask() {
    local label="$1"
    local prompt="$2"
    local grammar="$3"
    local body
    body=$(PROMPT="$prompt" GRAMMAR="$grammar" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 32,
    "temperature": 0,
    "stream": False,
    "grammar": os.environ["GRAMMAR"],
}))
')
    echo "$body" > /tmp/prom_bench_body.json
    local total_ms
    total_ms=$(curl -s -o /tmp/prom_bench_resp.json -w '%{time_total}' --max-time 60 \
        -H 'Content-Type: application/json' \
        --data-binary "@/tmp/prom_bench_body.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    local ms
    ms=$(python3 -c "print(round($total_ms * 1000, 1))")
    echo "[prom-endpoint] $label: ${ms} ms"
}

G1='root ::= "yes" | "no"'
P1="Answer yes or no. Is water wet?"
P2="Answer yes or no. Is the sky blue?"
P3="Answer yes or no. Is fire cold?"

echo ""
ask "warmup"                    "$P1" "$G1" || true
sleep 1
ask "req 1 (grammar G1 cold)"   "$P1" "$G1"
sleep 1
ask "req 2 (grammar G1 hit)"    "$P2" "$G1"
sleep 1
ask "req 3 (grammar G1 hit)"    "$P3" "$G1"

echo ""
echo "[prom-endpoint] --- GET /metrics/prom ---"
HTTP_CODE=$(curl -s -o "$PROM_TXT" -D "$PROM_HDR" -w '%{http_code}' \
    "http://127.0.0.1:$PORT/metrics/prom")
echo "[prom-endpoint] HTTP $HTTP_CODE"
echo "[prom-endpoint] --- headers ---"
cat "$PROM_HDR"
echo "[prom-endpoint] --- body (first 20 lines) ---"
head -20 "$PROM_TXT"

echo ""
echo "[prom-endpoint] --- assertions ---"

python3 - "$HTTP_CODE" "$PROM_HDR" "$PROM_TXT" <<'PY'
import re, sys

http_code = sys.argv[1]
hdr_path = sys.argv[2]
body_path = sys.argv[3]

fails = []

if http_code != "200":
    fails.append(f"HTTP code: got {http_code}, want 200")

with open(hdr_path) as f:
    hdr_text = f.read()
ct = None
for line in hdr_text.splitlines():
    if line.lower().startswith("content-type:"):
        ct = line.split(":", 1)[1].strip()
        break
if ct is None:
    fails.append("no Content-Type header")
elif not ct.lower().startswith("text/plain"):
    fails.append(f"Content-Type not text/plain: {ct}")

with open(body_path) as f:
    body = f.read()

required = [
    "zigllm_grammar_cache_hits",
    "zigllm_grammar_cache_misses",
    "zigllm_grammar_cache_evictions",
    "zigllm_grammar_cache_active_slots",
    "zigllm_grammar_cache_max_slots",
    "zigllm_max_concurrent",
    "zigllm_prefix_cache_enabled",
    "zigllm_admission_policy_page_budget",
]
for name in required:
    if f"# HELP {name} " not in body:
        fails.append(f"missing # HELP for {name}")
    if f"# TYPE {name} " not in body:
        fails.append(f"missing # TYPE for {name}")
    if not re.search(rf"(?m)^{re.escape(name)} \d+$", body):
        fails.append(f"missing metric line for {name}")

# At least one counter with value > 0
def val(name):
    m = re.search(rf"(?m)^{re.escape(name)} (\d+)$", body)
    return int(m.group(1)) if m else -1

hits = val("zigllm_grammar_cache_hits")
misses = val("zigllm_grammar_cache_misses")
if hits <= 0 and misses <= 0:
    fails.append(f"expected hits>0 OR misses>0, got hits={hits} misses={misses}")

# Every non-empty line must match Prom exposition lexical grammar
line_re = re.compile(r"^(# (HELP|TYPE) |zigllm_)")
for i, line in enumerate(body.splitlines()):
    if not line:
        fails.append(f"line {i}: unexpected blank line (no trailing blank allowed)")
        continue
    if not line_re.match(line):
        fails.append(f"line {i}: does not match Prom grammar: {line!r}")

# No trailing blank line: file ends with exactly one \n and last line is a metric.
if not body.endswith("\n"):
    fails.append("body must end with \\n")
elif body.endswith("\n\n"):
    fails.append("body must NOT end with blank line")

if fails:
    print("[prom-endpoint] FAILED:")
    for f in fails:
        print(f"  - {f}")
    sys.exit(1)
else:
    print("[prom-endpoint] PASSED")
    print(f"  hits={hits} misses={misses} "
          f"active={val('zigllm_grammar_cache_active_slots')} "
          f"prefix={val('zigllm_prefix_cache_enabled')} "
          f"page_budget={val('zigllm_admission_policy_page_budget')}")
PY

rc=$?
if [[ $rc -eq 0 ]]; then
    echo "[prom-endpoint] PASSED"
else
    echo "[prom-endpoint] FAILED"
fi
exit $rc
