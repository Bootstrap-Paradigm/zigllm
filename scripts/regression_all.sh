#!/usr/bin/env bash
# regression_all.sh — run every HTTP + grammar + cache regression test
# end-to-end and report pass/fail for each. One command to confirm that
# the stack is still shippable after any non-trivial edit.
#
# Exits non-zero if any test fails.
#
# Usage: scripts/regression_all.sh [model.gguf]

set -u

MODEL="${1:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
cd "$(dirname "$0")/.."

# Accumulator for final summary.
PASS=0
FAIL=0
FAILED_TESTS=()

# run <label> <script> [args...]  — runs script, grep output for
# failure markers, logs pass/fail.
run() {
    local label="$1"
    shift
    local logfile="/tmp/regression_${label}.log"
    echo ""
    echo "================================================"
    echo "[regression] $label"
    echo "================================================"
    bash "$@" > "$logfile" 2>&1
    local rc=$?
    # Heuristic failure detection: look for obvious error markers OR
    # test scripts that exit non-zero.
    if [[ $rc -ne 0 ]]; then
        echo "[regression] $label FAIL (exit $rc)"
        tail -20 "$logfile"
        FAIL=$((FAIL + 1))
        FAILED_TESTS+=("$label")
        return
    fi
    if grep -qiE "^\[.*\] (FAIL|EMPTY|SSE-NODONE|BADJSON|PARSE-FAIL|bad=[^0])" "$logfile"; then
        echo "[regression] $label FAIL (content-level)"
        grep -iE "FAIL|EMPTY|SSE-NODONE|BADJSON|PARSE-FAIL|bad=[^0]" "$logfile" | head -5
        FAIL=$((FAIL + 1))
        FAILED_TESTS+=("$label")
        return
    fi
    # Extract a headline stat for the summary table.
    local headline
    headline=$(tail -30 "$logfile" | grep -E "total: ok=|req [1-9]|^.*: total" | tail -3 | tr '\n' '|')
    echo "[regression] $label PASS"
    echo "    $headline"
    PASS=$((PASS + 1))
}

echo "[regression] model = $MODEL"
echo "[regression] starting regression suite at $(date)"

# Core: HTTP prefix cache 11× smoke (req 1 cold > req 2/3 warm)
run prefix_cache        scripts/bench_http_prefix_cache.sh "$MODEL"

# Auto-grammar A/B (JSON intent fires, plain doesn't)
run auto_grammar        scripts/bench_http_auto_grammar.sh "$MODEL"

# Grammar compile cache (cold vs warm)
run grammar_cache       scripts/bench_http_grammar_cache.sh "$MODEL"

# Grammar cache eviction at >8 distinct grammars
run grammar_eviction    scripts/bench_grammar_eviction.sh "$MODEL"

# stream=false edge cases (short, maxtok, escapes, nested JSON, long prompt)
run stream_false_edges  scripts/bench_stream_false_edges.sh "$MODEL"

# Concurrent stress (at capacity — 4 clients, expect 4/4 ok)
run stress_4clients     scripts/stress_http_concurrent.sh "$MODEL" 4

# Concurrent stress (over capacity — 12 clients, expect mix of ok/busy)
run stress_12clients    scripts/stress_http_concurrent.sh "$MODEL" 12

# 5 formal output modes (yaml, regex, markdown_table, python, bash)
run formal_modes        scripts/bench_formal_modes.sh "$MODEL"

# 4 additional formal modes (html, toml, ini, csv)
run formal_modes_ext    scripts/bench_formal_modes_ext.sh "$MODEL"

# /metrics/grammar_cache + /metrics/serve_summary endpoints
run metrics_endpoints   scripts/bench_metrics_endpoints.sh "$MODEL"

# /metrics/prom Prometheus text exposition endpoint
run prom_endpoint       scripts/bench_prom_endpoint.sh "$MODEL"

# Model-compatibility smoke across 4 supported GGUFs (fresh serve per model)
run http_model_compat   scripts/bench_model_compat.sh

# Cross-model chat-template correctness (Qwen ChatML vs SmolLM HF-template).
# Fresh serve per model. 7B is SKIP-SLOW internally if load >90s; script
# still exits 0 in that case, so regression stays green on constrained boxes.
run http_chat_template  scripts/bench_chat_template_cross_model.sh

# n_ctx boundary + malformed-request edge cases
run http_prompt_edges   scripts/bench_prompt_length_edges.sh "$MODEL"

# Every built-in grammar compiles + fires correctly (self-audit #1)
run audit_grammars      scripts/audit_all_grammars.sh "$MODEL"

# Algebra backend vtable kernels (GEMM / attention / rms_norm) + model plan
run algebra_kernels     scripts/bench_algebra_kernels.sh

# Algebra Phase 2 probe: per-token MFA RMSNorm dispatches + L2 delta bound.
# Requires -Dbackend=algebra build; script self-gates and errors cleanly.
# We wrap in a guard so regression_all.sh doesn't hard-fail on a ggml-only
# zigllm binary — Phase 2 is a capability test, not a default smoke.
if ./zig-out/bin/zigllm --model "$MODEL" --max-tokens 1 --trace "X" 2>&1 | grep -q "algebra"; then
    run algebra_phase2   scripts/bench_algebra_phase2.sh "$MODEL"
else
    echo ""
    echo "================================================"
    echo "[regression] algebra_phase2 SKIP (current zigllm is ggml build)"
    echo "================================================"
fi

# OpenAI-compliant tool_calls[] response shape (N档)
run tool_calls          scripts/bench_tool_calling.sh "$MODEL"

# --- OPTIONAL long-running benches (NOT part of the standard 9-test run) ---
# These take 5–10 min each and spin up a fresh serve per run, so they are
# excluded from the default regression loop to keep it fast (~3 min).
# Uncomment to include endurance + leak-detect in the run.
#
#   stress_sustained_load.sh: 500 sequential requests, checks p50/p90/p99
#                             latency stays bounded and RSS drift < 100 MB.
#   stress_leak_detect.sh:    1000 identical requests, compares RSS growth
#                             slope of first-half vs last-half.
#
# run http_sustained     scripts/stress_sustained_load.sh 500 "$MODEL"
# run http_leak          scripts/stress_leak_detect.sh    1000 "$MODEL"

echo ""
echo "================================================"
echo "[regression] SUMMARY"
echo "================================================"
echo "  passed: $PASS"
echo "  failed: $FAIL"
if [[ $FAIL -gt 0 ]]; then
    echo "  failures:"
    for t in "${FAILED_TESTS[@]}"; do
        echo "    - $t (see /tmp/regression_${t}.log)"
    done
    exit 1
fi
echo ""
echo "[regression] all green at $(date)"
