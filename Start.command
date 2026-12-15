#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/select_python.sh
# Optional saved DistilBERT checkpoint. No training or model download on startup.
if [ "$#" -gt 1 ]; then echo 'Usage: bash Start.command [checkpoint_directory]' >&2; exit 2; fi
if [ "$#" -eq 1 ]; then export DOCWISE_TRANSFORMER="$1"; fi
if [ -n "${DOCWISE_TRANSFORMER:-}" ]; then
  if [ ! -f "$DOCWISE_TRANSFORMER/threshold.json" ] || [ ! -f "$DOCWISE_TRANSFORMER/config.json" ] || [ ! -f "$DOCWISE_TRANSFORMER/model.safetensors" ]; then
    echo 'Checkpoint incomplete. Supply the trained directory containing config.json, threshold.json and model.safetensors.' >&2; exit 2
  fi
  envdir=.research-venv
  if [ -x .venv/bin/python ] && .venv/bin/python -c 'import sys; assert (3,11)<=sys.version_info[:2]<(3,13); import torch,transformers,fastapi,uvicorn,fitz,pytesseract,sklearn' >/dev/null 2>&1; then envdir=.venv; fi
  ensure_venv "$envdir"
  if ! "$envdir/bin/python" -c 'import torch,transformers,fastapi,uvicorn,fitz,pytesseract,sklearn' >/dev/null 2>&1; then "$envdir/bin/python" -m pip install -r requirements-research.txt; fi
else
  envdir=.venv
  ensure_venv "$envdir"
  if ! "$envdir/bin/python" -c 'import fastapi,uvicorn,fitz,pytesseract,sklearn' >/dev/null 2>&1; then "$envdir/bin/python" -m pip install -r requirements.txt; fi
fi
if ! command -v tesseract >/dev/null; then echo 'Tesseract not found. Text PDFs work; for OCR install with brew install tesseract.'; fi
port="${DOCWISE_PORT:-8765}"
printf '\nOpen http://127.0.0.1:%s in your browser. Ctrl+C to stop.\n' "$port"
exec "$envdir/bin/python" -m uvicorn docwise.api:app --host 127.0.0.1 --port "$port" --no-access-log
