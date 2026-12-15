#!/usr/bin/env bash
# Real-data transformer fine-tuning is an explicit opt-in research job.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/select_python.sh
ensure_venv .research-venv
source .research-venv/bin/activate
python -m pip install -r requirements-research.txt
python -m scripts.fetch_metadata
python -m scripts.prepare_sroie --metadata-dir data/sroie-metadata --revision 77c4c11490e3c4179ee22f86611569c71c04b5f9 --out data/sroie
out="models/sroie-distilbert-$(date +%Y%m%d-%H%M%S)"
python -m scripts.train_transformer --data data/sroie --revision 12040accade4e8a0f71eabdb258fecc2e7e948be --out "$out" --epochs "${DOCWISE_EPOCHS:-3}" --batch "${DOCWISE_BATCH:-8}"
printf '\nFinished. Aggregate report: %s/evaluation.json\n' "$out"
printf 'Run the trained model: bash Start.command "%s"\n' "$out"
