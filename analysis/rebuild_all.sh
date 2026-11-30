#!/usr/bin/env bash
# analysis/rebuild_all.sh
#
# Rebuild the consolidated CSV and the cross-model findings from every source
# the team has published. Safe to re-run: each step replaces its own rows.
#
# Sources, in order:
#   1. Helen's two Llama-3.2-3B evaluation exports (local zips)
#   2. DK's Qwen2.5-3B pilot          (origin/btt_dk, per-prediction)
#   3. Summary-only runs              (origin/btt_dk, origin/btt_setup_hn)
#
# Usage: bash analysis/rebuild_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
OUT="results/consolidated_predictions.csv"

echo "==> 1/4  Llama-3.2-3B evaluation exports"
"$PY" analysis/consolidate.py \
  --zip evaluation-20261027T235631Z-1-001.zip \
  --zip evaluation-20261028T000906Z-1-001.zip \
  --contributor "Helen Hoang" -o "$OUT"

echo "==> 2/4  Qwen2.5-3B pilot (origin/btt_dk)"
git show origin/btt_dk:experiments/qwen25_3b/results/anonymized_prediction_metrics.csv \
  | "$PY" analysis/adapt_teammate_csv.py --stdin \
      --run-id qwen25_3b_pilot --contributor "DK" \
      --model "Qwen/Qwen2.5-3B-Instruct" --merge-into "$OUT"

echo "==> 3/4  Summary-only runs (Phi-3.5 x2, Mistral-7B)"
"$PY" analysis/import_summaries.py --merge-into "$OUT"

echo "==> 4/4  Cross-model analysis"
"$PY" analysis/cross_model.py --split test \
  --markdown analysis/CROSS_MODEL_FINDINGS.md > /dev/null

echo
echo "Done:"
echo "  $OUT"
echo "  analysis/CROSS_MODEL_FINDINGS.md"
