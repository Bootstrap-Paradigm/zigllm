#!/usr/bin/env bash
# End-to-end test: starts zigllm serve on port 8170, runs all 5 TS examples via tsx.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLIENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CLIENT_DIR/../.." && pwd)"

ZIGLLM_BIN="$REPO_ROOT/zig-out/bin/zigllm"
MODEL_PATH="${MODEL:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT="${ZIGLLM_PORT:-8170}"
export ZIGLLM_PORT="$PORT"
export MLX_METAL_PATH="${MLX_METAL_PATH:-/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/}"

LOG_DIR="$(mktemp -d -t zigllm-ts-clienttest.XXXXXX)"
SERVER_LOG="$LOG_DIR/server.log"

echo "zigllm bin     : $ZIGLLM_BIN"
echo "model          : $MODEL_PATH"
echo "port           : $PORT"
echo "server log     : $SERVER_LOG"

if [ ! -x "$ZIGLLM_BIN" ]; then
  echo "FATAL: zigllm binary not found at $ZIGLLM_BIN (build it first)"
  exit 2
fi
if [ ! -f "$MODEL_PATH" ]; then
  echo "FATAL: model file not found: $MODEL_PATH"
  exit 2
fi

# Pick a TS runner. Prefer a local-installed tsx, then npx tsx (may fetch),
# then plain tsc + node. If none work, bail out with a useful message.
TS_RUNNER=""
if [ -x "$CLIENT_DIR/node_modules/.bin/tsx" ]; then
  TS_RUNNER="$CLIENT_DIR/node_modules/.bin/tsx"
elif command -v tsx >/dev/null 2>&1; then
  TS_RUNNER="$(command -v tsx)"
elif command -v npx >/dev/null 2>&1; then
  # --yes prevents interactive prompt; tsx is ~1MB, fetches fast.
  TS_RUNNER="npx --yes tsx"
fi

if [ -z "$TS_RUNNER" ]; then
  echo "FATAL: no TypeScript runner found (need tsx or npx)."
  exit 2
fi
echo "ts runner      : $TS_RUNNER"

cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$ZIGLLM_BIN" serve \
  --port "$PORT" \
  --model "$MODEL_PATH" \
  --prefix-cache \
  --n-ctx 4096 \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "server pid     : $SERVER_PID"

READY=0
for i in $(seq 1 60); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "FATAL: server exited early. Last 40 log lines:"
    tail -n 40 "$SERVER_LOG"
    exit 2
  fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" -o /dev/null 2>/dev/null; then
    READY=1
    echo "server ready after ${i}s"
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "FATAL: server did not become healthy in 60s. Last 40 log lines:"
  tail -n 40 "$SERVER_LOG"
  exit 2
fi

# /v1/models 200 only means HTTP is up; the chat engine may still be warming.
# Hit /v1/chat/completions until it returns 200 (i.e. not 503 "Server busy").
WARM=0
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' \
    --max-time 30 -H 'Content-Type: application/json' \
    -X POST -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0,"stream":false}' \
    "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null)
  if [ "$code" = "200" ]; then
    WARM=1
    echo "chat engine warm after ${i} attempt(s)"
    break
  fi
  sleep 1
done
if [ "$WARM" -ne 1 ]; then
  echo "WARN: chat engine not warm after 30 attempts (last HTTP $code), proceeding anyway"
fi
sleep 1

declare -a NAMES=(
  "01_basic"
  "02_streaming"
  "03_json_mode"
  "04_sql_mode"
  "05_cached_prompt"
)
declare -a RESULTS=()
declare -a EXITS=()

cd "$CLIENT_DIR"
for name in "${NAMES[@]}"; do
  script="$CLIENT_DIR/examples/${name}.ts"
  out_log="$LOG_DIR/${name}.log"
  echo
  echo "=============================================================="
  echo "running: $name"
  echo "=============================================================="
  set +e
  # shellcheck disable=SC2086
  $TS_RUNNER "$script" 2>&1 | tee "$out_log"
  rc=${PIPESTATUS[0]}
  set -e 2>/dev/null || true
  RESULTS+=("$name")
  EXITS+=("$rc")
  # Wait for server to release its admission slot before next test.
  # A bare sleep 0.5 was too aggressive — the server keeps the session
  # bound for a brief post-cleanup window, so the next request hits
  # 503. Poll /v1/chat/completions with a tiny probe until we get a
  # non-503 reply (up to 10s).
  for _ in $(seq 1 20); do
    code=$(curl -s -o /dev/null -w '%{http_code}' \
      --max-time 10 -H 'Content-Type: application/json' \
      -X POST -d '{"messages":[{"role":"user","content":"x"}],"max_tokens":1,"stream":false}' \
      "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null)
    [ "$code" = "200" ] && break
    sleep 0.5
  done
done

echo
echo "=============================================================="
echo "SUMMARY"
echo "=============================================================="
total=${#RESULTS[@]}
fails=0
for i in $(seq 0 $((total - 1))); do
  rc=${EXITS[$i]}
  name=${RESULTS[$i]}
  if [ "$rc" -eq 0 ]; then
    printf "  PASS  %s\n" "$name"
  else
    printf "  FAIL  %s  (exit=%s)\n" "$name" "$rc"
    fails=$((fails + 1))
  fi
done

echo
echo "logs: $LOG_DIR"

if [ "$fails" -gt 0 ]; then
  echo "RESULT: $fails/$total examples failed"
  exit 1
fi
echo "RESULT: $total/$total examples passed"
exit 0
