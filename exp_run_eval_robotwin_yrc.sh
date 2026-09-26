#!/bin/bash
# Eval dataset-ablation mot_dit ckpts.
#
# Usage:
#   bash exp_run_eval_robotwin_yrc.sh <1-5>
#
#   1) select/hanging_mug
#   2) task/hanging_mug
#   3) task-clean/hanging_mug
#   4) task-clean 5 tasks
#   5) select 5 tasks

set -euo pipefail

EXP_ID="${1:?Usage: bash exp_run_eval_robotwin_yrc.sh <1-5>}"

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
case "${EXP_ID}" in
  1)
    EXP_NAME="robotwin_exp_ds_select_hm_mot_dit"
    EXP_DESC="select/hanging_mug"
    ;;
  2)
    EXP_NAME="robotwin_exp_ds_task_hm_mot_dit"
    EXP_DESC="task/hanging_mug"
    ;;
  3)
    EXP_NAME="robotwin_exp_ds_task_clean_hm_mot_dit"
    EXP_DESC="task-clean/hanging_mug"
    ;;
  4)
    EXP_NAME="robotwin_exp_ds_task_clean_5_mot_dit"
    EXP_DESC="task-clean 5 tasks"
    ;;
  5)
    EXP_NAME="robotwin_exp_ds_select_5_mot_dit"
    EXP_DESC="select 5 tasks"
    ;;
  *)
    echo "Error: exp id must be 1..5, got: ${EXP_ID}" >&2
    exit 1
    ;;
esac

EXP_DIR="${CKPT_ROOT}/${EXP_NAME}"
if [[ ! -d "${EXP_DIR}" ]]; then
  echo "Error: missing experiment dir: ${EXP_DIR}" >&2
  exit 1
fi

# latest run directory (timestamped)
RUN_DIR="$(ls -1dt "${EXP_DIR}"/*/ 2>/dev/null | head -1 || true)"
if [[ -z "${RUN_DIR}" ]]; then
  echo "Error: no run dir under ${EXP_DIR}" >&2
  exit 1
fi
RUN_DIR="${RUN_DIR%/}"

DATASET_STATS="${RUN_DIR}/dataset_stats.json"
if [[ ! -f "${DATASET_STATS}" ]]; then
  echo "Error: missing dataset_stats.json: ${DATASET_STATS}" >&2
  exit 1
fi

WEIGHTS_DIR="${RUN_DIR}/checkpoints/weights"
if [[ ! -d "${WEIGHTS_DIR}" ]]; then
  echo "Error: missing weights dir: ${WEIGHTS_DIR}" >&2
  exit 1
fi

# pick highest step_XXXXXX.pt
CKPT="$(ls -1 "${WEIGHTS_DIR}"/step_*.pt 2>/dev/null | sort -V | tail -1 || true)"
if [[ -z "${CKPT}" ]]; then
  echo "Error: no step_*.pt under ${WEIGHTS_DIR} (training may still be running for exp ${EXP_ID})" >&2
  exit 1
fi

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/eval/fastwam/exp_ds_${EXP_ID}_${EXP_NAME}"

TASKS="hanging_mug"

echo "========================================"
echo "exp=${EXP_ID}  ${EXP_DESC}"
echo "run=${RUN_DIR}"
echo "ckpt=${CKPT}"
echo "stats=${DATASET_STATS}"
echo "========================================"

for TASK in $TASKS; do
  echo "Running task: $TASK"
  python experiments/robotwin/run_robotwin_manager_yrc.py \
    task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit \
    ckpt="${CKPT}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${DATASET_STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc
  echo "Finished task: $TASK"
  echo "========================================"
done

echo "All tasks completed!"
