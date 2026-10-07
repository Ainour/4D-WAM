#!/usr/bin/env bash
# Full new-standard evaluation for the requested CrossModalPrediction checkpoint.
# WAIT_FOR_PID can serialize this run behind an existing GPU queue.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

WAIT_FOR_PID=${WAIT_FOR_PID:-}
if [[ -n $WAIT_FOR_PID ]]; then
  echo "Waiting for existing evaluation queue pid=$WAIT_FOR_PID"
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do sleep 60; done
fi

# Require three consecutive low-memory observations before taking GPU 0.
free_streak=0
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ $used -lt 2000 ]]; then free_streak=$((free_streak + 1)); else free_streak=0; fi
  echo "GPU wait: used=${used} MiB, free_streak=${free_streak}/3"
  [[ $free_streak -ge 3 ]] && break
  sleep 30
done

CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02
TAG=mix5_cross_modal_prediction_new_standard_step118005
RESULTS_ROOT=/mnt/data/oss/data/evaluate_results/robotwin
RUN_ID=${DIAG_RUN_ID:-$(date +%Y%m%d_%H%M%S)}
DIAGNOSTICS_ROOT="$RESULTS_ROOT/${TAG}_none/diagnostics/$RUN_ID"
REPORT_ROOT="$RESULTS_ROOT/${TAG}_none/reports/$RUN_ID"

export RESULTS_ROOT
export EVAL_EPISODES=100
export EVAL_SEED=42
export REPLAN_STEPS=24
export MECHANISM_DIAG=1
export DIAG_LAYERS=all
export DIAG_RUN_ID=$RUN_ID
export DIAG_INTERVENTION=none

bash scripts/run_eval_with_diagnostics.sh \
  "$TAG" \
  robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction \
  "$CKPT/checkpoints/weights/step_118005.pt" \
  "$CKPT/dataset_stats.json" \
  hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch

python scripts/finalize_diagnostic_evaluation.py \
  --tag "${TAG}_none" \
  --results-root "$RESULTS_ROOT" \
  --diagnostics-root "$DIAGNOSTICS_ROOT" \
  --out "$REPORT_ROOT"

echo "New-standard evaluation complete"
echo "Report: $REPORT_ROOT/index.html"
