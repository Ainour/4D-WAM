#!/bin/bash
# Full RoboTwin eval (5 tasks × clean+random) for lowest16-trained runs that have weights.
#
# Skipped (no weights / aborted):
#   perceiver/2026-09-04_09-07-56
#   perceiver/2026-09-04_16-20-13
#   perceiver_future/2026-09-04_16-28-43
#
# Evaluable:
#   1) baseline FastWAM final .../2026-09-04_09-35-47  step_064100
#   2) perceiver yrc      .../2026-09-04_16-46-34      step_025640  (mid; training not finished)
#   3) future yrc         .../2026-09-04_16-47-10      step_025640  (mid; training not finished)

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_lowest16_full5_${STAMP}.log"

run_baseline() {
  local TAG="$1"
  local TASK_CFG="$2"
  local CKPT="$3"
  local STATS="$4"

  echo "========== [${TAG}] START $(date) ==========" | tee -a "${MAIN_LOG}"
  echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
  if [[ ! -f "${CKPT}" ]]; then
    echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
    return 1
  fi
  for TASK in ${TASKS}; do
    echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
    python experiments/robotwin/run_robotwin_manager.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK}" \
      EVALUATION.dataset_stats_path="${STATS}" \
      EVALUATION.policy_name=fastwam_policy \
      +EVALUATION.ckpt_tag="${TAG}" \
      2>&1 | tee -a "${MAIN_LOG}"
  done
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
}

run_yrc() {
  local TAG="$1"
  local TASK_CFG="$2"
  local CKPT="$3"
  local STATS="$4"
  shift 4
  local EXTRA=("$@")

  echo "========== [${TAG}] START $(date) ==========" | tee -a "${MAIN_LOG}"
  echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
  if [[ ! -f "${CKPT}" ]]; then
    echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
    return 1
  fi
  for TASK in ${TASKS}; do
    echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK}" \
      EVALUATION.dataset_stats_path="${STATS}" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      +EVALUATION.ckpt_tag="${TAG}" \
      model.vggt_pretrained_path="${VGGT_OMEGA}" \
      "${EXTRA[@]}" \
      2>&1 | tee -a "${MAIN_LOG}"
  done
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
}

echo "===== LOWEST16 full5 eval ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "tasks=${TASKS}" | tee -a "${MAIN_LOG}"

# 1) baseline FastWAM (std processor), latest step
run_baseline \
  "lowest16_baseline_step064100" \
  "robotwin_uncond_3cam_384_1e-4_select" \
  "${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-04_09-35-47/checkpoints/weights/step_064100.pt" \
  "${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-04_09-35-47/dataset_stats.json"

# 2) perceiver-128 on lowest16 (yrc), latest available mid ckpt
run_yrc \
  "lowest16_perceiver128_step025640" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-09-04_16-46-34/checkpoints/weights/step_025640.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-09-04_16-46-34/dataset_stats.json" \
  model.spatial_perceiver_num_latents=128

# 3) future-64 on lowest16 (yrc), latest available mid ckpt
run_yrc \
  "lowest16_future64_step025640" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-04_16-47-10/checkpoints/weights/step_025640.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-04_16-47-10/dataset_stats.json" \
  model.spatial_perceiver_num_latents=64

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
