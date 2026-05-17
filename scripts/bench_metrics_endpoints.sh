#!/usr/bin/env bash
# bench_metrics_endpoints.sh — smoke test for /metrics/grammar_cache and
# /metrics/serve_summary.
#
# What it does:
#   1. Start `zigllm serve --prefix-cache` on a free port.
#   2. Fire 3 chat/completions requests with DIFFERENT JSON-intent prompts
#      where at least two share a grammar (auto-grammar JSON intent). That
#      guarantees >=1 miss + >=1 hit on the grammar cache.
#   3. Curl /metrics/grammar_cache and /metrics/serve_summary.
#   4. Parse both bodies with python3 and assert required fields are present
#      and of the correct type (numbers for counters, bool for prefix flag,
#      string for admission policy).
#
# Exit 0 on all asserts pass; exit 1 on any failure.
#
# Usage:
#   scripts/bench_metrics_endpoints.sh [model.gguf]

set -u

# Allow caller to override the model. Harness reads $MODEL too.
if [[ $# -ge 1 ]]; then
    export MODEL="$1"
fi

source "$(dirname "$0")/_bench_harness.sh"

if [[ -n "${MODEL:-}" && ! -f "$MODEL" ]]; then
    echo "[metrics-endpoints] ERROR: model not found: $MODEL"
    echo "[metrics-endpoints] pass a .gguf path as arg 1"
    exit 1
fi

echo "[metrics-endpoints] model = ${MODEL:-<harness default>}"
harness_start_server metrics_endpoints --prefix-cache
harness_wait_ready 60 || exit 1

GRAMMAR_JSON="$TMPDIR/grammar_cache.json"
SUMMARY_JSON="$TMPDIR/serve_summary.json"

ask() {
    local label="$1"
    local prompt="$2"
    local grammar="$3"
    local body_path="$TMPDIR/body.json"
    local resp_path="$TMPDIR/resp.json"
    PROMPT="$prompt" GRAMMAR="$grammar" python3 -c '
import json, os
print(json.dumps({
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "max_tokens": 32,
    "temperature": 0,
    "stream": False,
    "grammar": os.environ["GRAMMAR"],
}))
' > "$body_path"
    local ms
    ms=$(harness_request_retry /v1/chat/completions "$body_path" "$resp_path")
    echo "[metrics-endpoints] $label: ${ms} ms"
}

# 3 requests with EXPLICIT user-supplied grammars so getOrBuildGrammarSampler
# is exercised deterministically (independent of auto-grammar detection). Two
# identical grammars + one different -> 1 miss, 1 hit, 1 more miss (or 2
# misses if the server's grammar-prototype cache already holds G1 from a
# prior bench: the counters are monotonic since process start, so we assert
# ">=1 hit, >=1 miss" which holds either way).
G1='root ::= "yes" | "no"'
G2='root ::= [a-z]+'
P1="Answer yes or no. Is water wet?"
P2="Answer yes or no. Is the sky blue?"
P3="Write one lowercase word."

echo ""
# Warm-up request (some servers silently drop the first post-boot connection
# if it races with initialization). Not counted toward the "3 real requests".
ask "warmup"                    "$P1" "$G1" || true
sleep 1
ask "req 1 (grammar G1 cold/warm)" "$P1" "$G1"
sleep 1
ask "req 2 (grammar G1 hit)"    "$P2" "$G1"
sleep 1
ask "req 3 (grammar G2 cold)"   "$P3" "$G2"

echo ""
echo "[metrics-endpoints] --- GET /metrics/grammar_cache ---"
harness_get /metrics/grammar_cache "$GRAMMAR_JSON"
cat "$GRAMMAR_JSON" | python3 -m json.tool || { echo "[metrics-endpoints] FAIL: grammar_cache JSON invalid"; exit 1; }

echo ""
echo "[metrics-endpoints] --- GET /metrics/serve_summary ---"
harness_get /metrics/serve_summary "$SUMMARY_JSON"
cat "$SUMMARY_JSON" | python3 -m json.tool || { echo "[metrics-endpoints] FAIL: serve_summary JSON invalid"; exit 1; }

echo ""
echo "[metrics-endpoints] --- assertions ---"

python3 - "$GRAMMAR_JSON" "$SUMMARY_JSON" <<'PY'
import json, sys

gc_path, ss_path = sys.argv[1], sys.argv[2]
gc = json.load(open(gc_path))
ss = json.load(open(ss_path))

fails = []

# /metrics/grammar_cache schema
for k in ("max_slots", "active_slots", "total_hits", "total_misses", "total_evictions"):
    if k not in gc:
        fails.append(f"grammar_cache missing field: {k}")
    elif not isinstance(gc[k], int):
        fails.append(f"grammar_cache.{k} not int: {type(gc[k]).__name__}")
if "entries" not in gc or not isinstance(gc["entries"], list):
    fails.append("grammar_cache.entries not list")
else:
    for i, e in enumerate(gc["entries"]):
        for k in ("slot", "hash", "last_used_ms_ago"):
            if k not in e:
                fails.append(f"grammar_cache.entries[{i}] missing {k}")
        if "hash" in e and not (isinstance(e["hash"], str) and e["hash"].startswith("0x")):
            fails.append(f"grammar_cache.entries[{i}].hash not hex string: {e.get('hash')}")
        if "slot" in e and not isinstance(e["slot"], int):
            fails.append(f"grammar_cache.entries[{i}].slot not int")
        if "last_used_ms_ago" in e and not isinstance(e["last_used_ms_ago"], int):
            fails.append(f"grammar_cache.entries[{i}].last_used_ms_ago not int")

# After 3 JSON-intent requests we expect:
#   - at least one miss (cold grammar compile)
#   - at least one hit (P2 == P1)
if gc.get("total_misses", 0) < 1:
    fails.append(f"expected >=1 miss, got {gc.get('total_misses')}")
if gc.get("total_hits", 0) < 1:
    fails.append(f"expected >=1 hit, got {gc.get('total_hits')}")
if gc.get("active_slots", 0) < 1:
    fails.append(f"expected >=1 active slot, got {gc.get('active_slots')}")

# /metrics/serve_summary schema
for k in ("max_concurrent", "grammar_cache", "prefix_cache_enabled", "admission_policy"):
    if k not in ss:
        fails.append(f"serve_summary missing field: {k}")
if isinstance(ss.get("max_concurrent"), int) is False:
    fails.append("serve_summary.max_concurrent not int")
if not isinstance(ss.get("prefix_cache_enabled"), bool):
    fails.append("serve_summary.prefix_cache_enabled not bool")
if ss.get("prefix_cache_enabled") is not True:
    fails.append(f"expected prefix_cache_enabled=true, got {ss.get('prefix_cache_enabled')}")
if ss.get("admission_policy") not in ("none", "page-budget"):
    fails.append(f"serve_summary.admission_policy invalid: {ss.get('admission_policy')}")
gcs = ss.get("grammar_cache")
if not isinstance(gcs, dict):
    fails.append("serve_summary.grammar_cache not dict")
else:
    for k in ("hits", "misses", "evictions", "active"):
        if k not in gcs:
            fails.append(f"serve_summary.grammar_cache missing {k}")
        elif not isinstance(gcs[k], int):
            fails.append(f"serve_summary.grammar_cache.{k} not int")

# Cross-check: summary numbers should equal grammar_cache top-level numbers.
if isinstance(gcs, dict):
    if gcs.get("hits") != gc.get("total_hits"):
        fails.append(f"hits mismatch: summary={gcs.get('hits')} vs grammar={gc.get('total_hits')}")
    if gcs.get("misses") != gc.get("total_misses"):
        fails.append(f"misses mismatch: summary={gcs.get('misses')} vs grammar={gc.get('total_misses')}")
    if gcs.get("evictions") != gc.get("total_evictions"):
        fails.append(f"evictions mismatch: summary={gcs.get('evictions')} vs grammar={gc.get('total_evictions')}")

if fails:
    print("[metrics-endpoints] FAILED:")
    for f in fails:
        print(f"  - {f}")
    sys.exit(1)
else:
    print("[metrics-endpoints] PASSED")
    print(f"  grammar_cache: hits={gc['total_hits']} misses={gc['total_misses']} "
          f"evictions={gc['total_evictions']} active={gc['active_slots']}")
    print(f"  serve_summary: max_concurrent={ss['max_concurrent']} "
          f"prefix_cache={ss['prefix_cache_enabled']} admission={ss['admission_policy']}")
PY

rc=$?
if [[ $rc -eq 0 ]]; then
    echo "[metrics-endpoints] PASSED"
else
    echo "[metrics-endpoints] FAILED"
fi
exit $rc
