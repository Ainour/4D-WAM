#!/usr/bin/env bash
# Record projected feature and action-query QK-logit ranges for one fixed success/fail seed pair.
set -euo pipefail
if [[ $# -ne 5 ]]; then
  echo "Usage: $0 MODEL TASK DOMAIN SUCCESS_SEED FAIL_SEED" >&2
  exit 2
fi
MODEL=$1 TASK_NAME=$2 DOMAIN=$3 SUCCESS_SEED=$4 FAIL_SEED=$5
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN_ID=${RUN_ID:-qk_feature_pair_20261010}
RESULTS_ROOT=${RESULTS_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}
OUT_ROOT=${OUT_ROOT:-$RESULTS_ROOT/ckpt_diagnostic_paired_$RUN_ID}
GPU_ID=${GPU_ID:-0}

QK_STATS=1 RUN_ID="$RUN_ID" OUT_ROOT="$OUT_ROOT" GPU_ID="$GPU_ID" \
  bash scripts/run_ckpt_diagnostic_exact_seed.sh "$MODEL" "$TASK_NAME" "$DOMAIN" "$SUCCESS_SEED" none
QK_STATS=1 RUN_ID="$RUN_ID" OUT_ROOT="$OUT_ROOT" GPU_ID="$GPU_ID" \
  bash scripts/run_ckpt_diagnostic_exact_seed.sh "$MODEL" "$TASK_NAME" "$DOMAIN" "$FAIL_SEED" none

REPORT=${REPORT_PATH:-$ROOT/training_dashboard_site/dist/attention/qk_feature_pair_${RUN_ID}/index.html}
python scripts/visualize_qk_feature_stats.py \
  --trajectory-a "$OUT_ROOT/$MODEL/$TASK_NAME/$DOMAIN/seed$SUCCESS_SEED/none/qk_stats.jsonl" \
  --trajectory-b "$OUT_ROOT/$MODEL/$TASK_NAME/$DOMAIN/seed$FAIL_SEED/none/qk_stats.jsonl" \
  --model "$MODEL" --task "$TASK_NAME" --output "$REPORT"
echo "Visualization: $REPORT"
