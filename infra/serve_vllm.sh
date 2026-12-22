#!/usr/bin/env bash
# Launch a single-GPU vLLM OpenAI-compatible server for a supported Qwen model.
#
# Usage:
#   bash infra/serve_vllm.sh q36_27b
#   GPU_ID=0 PORT=8001 MAX_LEN=32768 bash infra/serve_vllm.sh q36_27b
#   GPU_ID=0 PORT=8001 MAX_LEN=49152 bash infra/serve_vllm.sh q38_27b
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${VLLM_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"

ALIAS="${1:-q36_27b}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8001}"
UTIL="${UTIL:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"

case "$ALIAS" in
  q3_32b)
    MODEL="${MODEL_PATH:-Qwen/Qwen3-32B-FP8}"
    MAX_LEN="${MAX_LEN:-32768}"
    EXTRA_ARGS=(--reasoning-parser qwen3)
    ;;
  q36_27b)
    MODEL="${MODEL_PATH:-Qwen/Qwen3.6-27B-FP8}"
    MAX_LEN="${MAX_LEN:-32768}"
    EXTRA_ARGS=(--reasoning-parser qwen3 --language-model-only)
    if [ -n "${GDN_BACKEND:-}" ]; then
      EXTRA_ARGS+=(--additional-config "{\"gdn_prefill_backend\":\"$GDN_BACKEND\"}")
    fi
    ;;
  q38_27b)
    MODEL="${MODEL_PATH:-Qwen/Qwen3.8-27B-FP8}"
    MAX_LEN="${MAX_LEN:-49152}"
    GDN_BACKEND="${GDN_BACKEND:-triton}"
    EXTRA_ARGS=(
      --reasoning-parser qwen3
      --language-model-only
      --additional-config "{\"gdn_prefill_backend\":\"$GDN_BACKEND\"}"
    )
    if [ "${VLLM_MTP:-1}" != "0" ]; then
      EXTRA_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
    fi
    ;;
  -h|--help)
    echo "Usage: [GPU_ID=0 PORT=8001 UTIL=0.90 MAX_LEN=32768] bash infra/serve_vllm.sh <q3_32b|q36_27b|q38_27b>"
    exit 0
    ;;
  *)
    echo "Unsupported model alias: $ALIAS (expected: q3_32b, q36_27b, q38_27b)" >&2
    exit 1
    ;;
esac

if [ ! -x "$PYTHON" ]; then
  echo "Python not found at $PYTHON. Run: bash infra/setup_venv.sh --serve" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

echo "====================================================="
echo "vLLM single-GPU server"
echo "  Alias:   $ALIAS ($MODEL)"
echo "  GPU:     $GPU_ID | Port: $PORT"
echo "  Util:    $UTIL | Max Len: $MAX_LEN | Max Seqs: $MAX_NUM_SEQS"
echo "====================================================="

exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$ALIAS" \
  --port "$PORT" \
  --gpu-memory-utilization "$UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --kv-cache-dtype fp8 \
  --scheduling-policy priority \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
