#!/usr/bin/env bash
# Download one of the supported Qwen models from Hugging Face into HF_HOME.
#
# Usage:
#   bash infra/download_model.sh q36_27b
#   bash infra/download_model.sh q38_27b
#   bash infra/download_model.sh q3_32b
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ALIAS="${1:-q36_27b}"

case "$ALIAS" in
  q3_32b)  REPO="Qwen/Qwen3-32B-FP8" ;;
  q36_27b) REPO="Qwen/Qwen3.6-27B-FP8" ;;
  q38_27b) REPO="Qwen/Qwen3.8-27B-FP8" ;;
  -h|--help)
    echo "Usage: bash infra/download_model.sh <q3_32b|q36_27b|q38_27b>"
    exit 0
    ;;
  *)
    echo "Unsupported model alias: $ALIAS (expected: q3_32b, q36_27b, q38_27b)" >&2
    exit 1
    ;;
esac

if [ -x "$PROJECT_ROOT/.venv/bin/huggingface-cli" ]; then
  HF_CLI="$PROJECT_ROOT/.venv/bin/huggingface-cli"
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CLI="$(command -v huggingface-cli)"
else
  echo "huggingface-cli not found. Run: bash infra/setup_venv.sh" >&2
  exit 1
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
echo "[download] $ALIAS -> $REPO (HF_HOME=$HF_HOME)"
exec "$HF_CLI" download "$REPO"
