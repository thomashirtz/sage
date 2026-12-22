#!/usr/bin/env bash
# Create a clean Python virtual environment (.venv) and install SAGE.
#
# Usage:
#   bash infra/setup_venv.sh           # core + HF tokenizer + dev tools
#   bash infra/setup_venv.sh --serve   # also install vLLM + LiteLLM for local GPU serving
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${VENV_DIR:-$PROJECT_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

EXTRAS="hf,dev"
for arg in "$@"; do
  case "$arg" in
    --serve) EXTRAS="hf,serve,dev" ;;
    -h|--help)
      echo "Usage: bash infra/setup_venv.sh [--serve]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

echo "[setup] Creating virtual environment at $VENV_DIR"
"$PYTHON_BIN" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel setuptools

echo "[setup] Installing sage[$EXTRAS]"
"$VENV_DIR/bin/pip" install -e "$PROJECT_ROOT[$EXTRAS]"

echo ""
echo "Done. Activate with:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "To prepare the Lean 4 + Mathlib verifier workspace:"
echo "  cd $PROJECT_ROOT/verify && lake exe cache get && lake build"
