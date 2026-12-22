#!/usr/bin/env bash
# Score the degraded input (baseline) and every model's outputs on one dataset.
# Usage (from the project root):
#   bash eval/run_all_metrics.sh                       # full run, pattern "*/turb/0.png"
#   bash eval/run_all_metrics.sh "Places365_test_0000024*/turb/0.png"   # quick test on a few groups
set -euo pipefail

PATTERN="${1:-*/turb/0.png}"
DATASET="ATSyn_static"
GT_ROOT="datasets/ATSyn_static/test_static"
MODELS=(PromptIR AdaIR MoCE-IR DOD R2R)    # must match folder names under results/images/

echo "=== input (no restoration) ==="
pixi run -e eval python eval/compute_metrics.py \
  --pred_root "$GT_ROOT" --gt_root "$GT_ROOT" \
  --pattern "$PATTERN" --name input --dataset "$DATASET"

for m in "${MODELS[@]}"; do
  echo "=== $m ==="
  pixi run -e eval python eval/compute_metrics.py \
    --pred_root "results/images/$m/$DATASET" --gt_root "$GT_ROOT" \
    --pattern "$PATTERN" --name "$m" --dataset "$DATASET"
done

pixi run -e eval python eval/summarize_metrics.py --dataset "$DATASET"