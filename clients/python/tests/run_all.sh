#!/usr/bin/env bash
# End-to-end test runner: starts zigllm serve, runs each example, reports pass/fail.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLIENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CLIENT_DIR/../.." && pwd)"

ZIGLLM_BIN="$REPO_ROOT/zig-out/bin/zigllm"
MODEL_PATH="/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
PORT="${ZIGLLM_PORT:-8140}"
export ZIGLLM_PORT="$PORT"
export MLX_METAL_PATH="/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/"

LOG_DIR="$(mktemp -d -t zigllm-clienttest.XXXXXX)"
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

cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Start server. Prefix cache required for example 5.
"$ZIGLLM_BIN" serve \
  --port "$PORT" \
  --model "$MODEL_PATH" \
  --prefix-cache \
  --n-ctx 4096 \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "server pid     : $SERVER_PID"

# Health check via /v1/models (up to 60s).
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

PY="${PYTHON:-python3}"

declare -a NAMES=(
  "01_basic"
  "02_streaming"
  "03_json_mode"
  "04_sql_mode"
  "05_cached_prompt"
)
declare -a RESULTS=()
declare -a EXITS=()

for name in "${NAMES[@]}"; do
  script="$CLIENT_DIR/examples/${name}.py"
  out_log="$LOG_DIR/${name}.log"
  echo
  echo "=============================================================="
  echo "running: $name"
  echo "=============================================================="
  set +e
  "$PY" "$script" 2>&1 | tee "$out_log"
  rc=${PIPESTATUS[0]}
  set -e 2>/dev/null || true
  RESULTS+=("$name")
  EXITS+=("$rc")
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
