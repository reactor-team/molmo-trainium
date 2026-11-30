#!/usr/bin/env bash
# Download a MolmoAct2 checkpoint for local inference / evaluation.
#
# Checkpoints are NOT shipped in this repository. They are governed by the terms on their
# original Hugging Face pages (see the "License & attribution" section of README.md).
# This hook fetches them into a
# local directory you then point the engine at (--weights <dir>).
#
# Usage:
#   scripts/download_weights.sh                 # bimanual-YAM policy (default)
#   scripts/download_weights.sh libero          # LIBERO Franka policy
#   MOLMO_WEIGHTS_DIR=/data/molmo scripts/download_weights.sh
set -euo pipefail

WHICH="${1:-yam}"
case "$WHICH" in
  yam)    REPO="allenai/MolmoAct2-BimanualYAM" ;;
  libero) REPO="allenai/MolmoAct2-LIBERO" ;;
  *) echo "usage: $0 [yam|libero]" >&2; exit 2 ;;
esac

DEST="${MOLMO_WEIGHTS_DIR:-$HOME/molmoact2-weights/$WHICH}"
echo "[download] $REPO -> $DEST"
echo "[download] By downloading you accept the model's license terms on Hugging Face."

mkdir -p "$DEST"
if command -v hf >/dev/null 2>&1; then
  hf download "$REPO" --local-dir "$DEST"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO" --local-dir "$DEST"
else
  echo "ERROR: install the Hugging Face CLI first:  pip install -U huggingface_hub" >&2
  exit 1
fi

echo "[download] done. Point the engine at it:"
echo "    python client/predict_client.py --weights $DEST"
