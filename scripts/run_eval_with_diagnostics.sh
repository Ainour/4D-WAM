#!/usr/bin/env bash
# Usage: bash scripts/run_eval_with_diagnostics.sh [--dry-run] TAG TASK_CONFIG CKPT STATS [TASK ...]
# Activate the existing RoboTwin evaluation environment before invoking.
set -euo pipefail
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then DRY_RUN=1; shift; fi
if [[ $# -lt 4 ]]; then
  echo "Usage: $0 [--dry-run] TAG TASK_CONFIG CKPT DATASET_STATS [TASK ...]" >&2
  exit 2
fi
TAG=$1
TASK_CONFIG=$2
CKPT=$3
STATS=$4
shift 4
if [[ ! $TAG =~ ^[a-zA-Z0-9_-]+$ ]]; then echo "TAG must contain only letters, digits, _ or -" >&2; exit 2; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ $# == 0 ]]; then set -- hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch; fi
if [[ $DRY_RUN == 0 && ( ! -f $CKPT || ! -f $STATS ) ]]; then
  echo "Checkpoint or dataset stats not found" >&2
  exit 2
fi
INTERVENTION=${DIAG_INTERVENTION:-none}
case "$INTERVENTION" in none|zero_residual) ;; *) echo "Unsupported intervention: $INTERVENTION" >&2; exit 2;; esac
RESULTS_ROOT=${RESULTS_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}
RUN_ID=${DIAG_RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}
DIAG_ROOT="$RESULTS_ROOT/${TAG}_${INTERVENTION}/diagnostics/$RUN_ID"
export FASTWAM_TRAJ_SAMPLING=full
export FASTWAM_MECHANISM_DIAG=${MECHANISM_DIAG:-1}
export FASTWAM_DIAG_INTERVENTION=$INTERVENTION
export FASTWAM_DIAG_LAYERS=${DIAG_LAYERS:-0,14,29}
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"
echo "Trajectory root: $DIAG_ROOT"
echo "Sampling: full; intervention: $INTERVENTION; diagnostics include overhead."
for TASK_NAME in "$@"; do
  for DOMAIN in demo_clean demo_randomized; do
    export FASTWAM_TRAJ_DIAG_DIR="$DIAG_ROOT/$TASK_NAME/$DOMAIN"
    export FASTWAM_TRAJ_TASK=$TASK_NAME
    cmd=(python experiments/robotwin/eval_robotwin_single_yrc.py
      "task=$TASK_CONFIG" "ckpt=$CKPT" "gpu_id=${GPU_ID:-0}" "seed=${EVAL_SEED:-42}"
      "EVALUATION.task_name=$TASK_NAME" "EVALUATION.task_config=$DOMAIN"
      "EVALUATION.eval_num_episodes=${EVAL_EPISODES:-100}"
      "EVALUATION.dataset_stats_path=$STATS" EVALUATION.policy_name=fastwam_policy_yrc
      "EVALUATION.replan_steps=${REPLAN_STEPS:-24}"
      "+EVALUATION.ckpt_tag=${TAG}_${INTERVENTION}" "+EVALUATION.results_root=$RESULTS_ROOT"
      "model.vggt_pretrained_path=${VGGT_CKPT:-/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt}")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ $DRY_RUN == 0 ]]; then "${cmd[@]}"; fi
  done
done
