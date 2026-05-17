#!/usr/bin/env bash
# End-to-end test for the bash client. Starts zigllm serve on 8171, runs demo.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLIENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CLIENT_DIR/../.." && pwd)"

ZIGLLM_BIN="$REPO_ROOT/zig-out/bin/zigllm"
MODEL_PATH="${MODEL:-/Users/wangtz/projects/claude/research/iree/models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}"
PORT="${ZIGLLM_PORT:-8171}"
export ZIGLLM_PORT="$PORT"
export MLX_METAL_PATH="${MLX_METAL_PATH:-/Users/wangtz/zigllm-deps/mlx-c-fresh/build/_deps/mlx-build/mlx/backend/metal/kernels/}"

LOG_DIR="$(mktemp -d -t zigllm-bash-clienttest.XXXXXX)"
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
[ "$WARM" -ne 1 ] && echo "WARN: chat engine not warm (last HTTP $code)"
sleep 1

set +e
bash "$CLIENT_DIR/examples/demo.sh"
rc=$?
set -e 2>/dev/null || true

echo
echo "logs: $LOG_DIR"
exit $rc
