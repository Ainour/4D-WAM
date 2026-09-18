#!/bin/bash
# Evaluate oneTask-per-dataset checkpoints produced by
#   scripts/train_zero1_yrc_oneTask_per_dataset.sh
#
# For each task, use that task's own latest run under:
#   /mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_oneTask/<task>_YYYY-mm-dd_HH-MM-SS/
#
# Usage:
#   bash run_eval_robotwin_yrc_mot_dit_perceiver_oneTask_per_dataset.sh
#   TASKS="move_stapler_pad open_microwave" bash run_eval_robotwin_yrc_mot_dit_perceiver_oneTask_per_dataset.sh

set -euo pipefail

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/eval/fastwam/mot_dit_vggt_omega_perceiver_oneTask_per_dataset"

TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_oneTask"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam/${TASK_CFG}"

# Same datasets as train_zero1_yrc_oneTask_per_dataset.sh (no hanging_mug)
TASKS="${TASKS:-move_stapler_pad open_microwave place_can_basket turn_switch}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

pick_latest_run_dir() {
  local task="$1"
  local latest=""
  # Prefer newest matching <task>_YYYY-mm-dd_HH-MM-SS that has weights + stats.
  while IFS= read -r d; do
    [[ -z "${d}" ]] && continue
    if [[ -d "${d}/checkpoints/weights" ]] && [[ -f "${d}/dataset_stats.json" ]]; then
      if compgen -G "${d}/checkpoints/weights/*.pt" > /dev/null; then
        latest="${d}"
      fi
    fi
  done < <(ls -1d "${CKPT_ROOT}/${task}_"* 2>/dev/null | sort)
  echo "${latest}"
}

pick_ckpt() {
  local run_dir="$1"
  local weights_dir="${run_dir}/checkpoints/weights"

  # Prefer named export if present (same style as run_eval_robotwin_yrc_mot_dit_perceiver.sh)
  if [[ -f "${weights_dir}/mot_dit_vggt_omega_perceiver.pt" ]]; then
    echo "${weights_dir}/mot_dit_vggt_omega_perceiver.pt"
    return 0
  fi

  # Otherwise take the highest step_XXXXXX.pt
  local best=""
  local best_step=-1
  local f base step
  for f in "${weights_dir}"/step_*.pt; do
    [[ -e "${f}" ]] || continue
    base="$(basename "${f}")"
    step="${base#step_}"
    step="${step%.pt}"
    # strip leading zeros for numeric compare
    step=$((10#${step}))
    if (( step > best_step )); then
      best_step="${step}"
      best="${f}"
    fi
  done
  echo "${best}"
}

for TASK in ${TASKS}; do
  echo "========================================"
  echo "Preparing eval for task: ${TASK}"

  RUN_DIR="$(pick_latest_run_dir "${TASK}")"
  if [[ -z "${RUN_DIR}" ]]; then
    echo "[skip] no finished run found for ${TASK} under ${CKPT_ROOT}" >&2
    continue
  fi

  CKPT="$(pick_ckpt "${RUN_DIR}")"
  DATASET_STATS="${RUN_DIR}/dataset_stats.json"

  if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
    echo "[skip] no checkpoint weights in ${RUN_DIR}/checkpoints/weights" >&2
    continue
  fi
  if [[ ! -f "${DATASET_STATS}" ]]; then
    echo "[skip] missing dataset_stats.json in ${RUN_DIR}" >&2
    continue
  fi

  echo "  run_dir: ${RUN_DIR}"
  echo "  ckpt:    ${CKPT}"
  echo "  stats:   ${DATASET_STATS}"
  echo "Running task: ${TASK}"

  python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK}" \
      EVALUATION.dataset_stats_path="${DATASET_STATS}" \
      EVALUATION.policy_name=fastwam_policy_yrc

  echo "Finished task: ${TASK}"
  echo "========================================"
done

echo "All tasks completed!"
