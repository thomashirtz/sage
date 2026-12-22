#!/usr/bin/env bash
# Start a single-GPU vLLM server (:8001) behind the LiteLLM proxy (:8000).
#
# Usage:
#   bash infra/serve_stack.sh q36_27b
#   GPU_ID=0 LITELLM_PORT=8000 VLLM_PORT=8001 bash infra/serve_stack.sh q38_27b
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ALIAS="${1:-q36_27b}"
GPU_ID="${GPU_ID:-0}"
VLLM_PORT="${VLLM_PORT:-8001}"
LITELLM_PORT="${LITELLM_PORT:-8000}"
LITELLM_BIN="${LITELLM_BIN:-$PROJECT_ROOT/.venv/bin/litellm}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs}"

if [ ! -x "$LITELLM_BIN" ]; then
  echo "litellm not found at $LITELLM_BIN. Run: bash infra/setup_venv.sh --serve" >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
VLLM_LOG="$LOG_DIR/vllm_${ALIAS}.log"
LITELLM_LOG="$LOG_DIR/litellm.log"

VLLM_PID=""
LITELLM_PID=""
cleanup() {
  echo ""
  echo "[stack] Shutting down..."
  [ -n "$LITELLM_PID" ] && kill "$LITELLM_PID" 2>/dev/null || true
  [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[stack] Starting vLLM ($ALIAS on GPU $GPU_ID, port $VLLM_PORT)..."
GPU_ID="$GPU_ID" PORT="$VLLM_PORT" bash "$SCRIPT_DIR/serve_vllm.sh" "$ALIAS" >"$VLLM_LOG" 2>&1 &
VLLM_PID=$!

echo "[stack] Waiting for vLLM at http://127.0.0.1:${VLLM_PORT}/v1/models (log: $VLLM_LOG)..."
for _ in $(seq 1 300); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[stack] vLLM exited unexpectedly. Last lines of $VLLM_LOG:" >&2
    tail -n 40 "$VLLM_LOG" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

if ! curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
  echo "[stack] Timed out waiting for vLLM." >&2
  exit 1
fi

echo "[stack] Starting LiteLLM proxy on port $LITELLM_PORT..."
"$LITELLM_BIN" --config "$SCRIPT_DIR/litellm.yaml" --port "$LITELLM_PORT" >"$LITELLM_LOG" 2>&1 &
LITELLM_PID=$!

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${LITELLM_PORT}/health/liveliness" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[stack] Ready! OpenAI-compatible endpoint: http://localhost:${LITELLM_PORT}/v1 (model: $ALIAS)"
echo "[stack] Press Ctrl+C to stop."
wait
