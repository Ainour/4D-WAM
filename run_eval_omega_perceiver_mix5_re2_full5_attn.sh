#!/bin/bash
# Full mix5 RoboTwin eval for omega_perceiver_*_mix5_re2 + attention visualization.
#
# Tasks: hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch
# Models: 32 / 64 / 128 / 256 latents (override with ATTN_EVAL_CASES=64)
#
# Example:
#   bash run_eval_omega_perceiver_mix5_re2_full5_attn.sh
#   ATTN_EVAL_CASES=64 bash run_eval_omega_perceiver_mix5_re2_full5_attn.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
CASES="${ATTN_EVAL_CASES:-32,64,128,256}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_omega_perceiver_mix5_re2_full5_attn_${STAMP}.log"

export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,-1}"
export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
export FASTWAM_ATTN_VIS_MAX_CALLS="${FASTWAM_ATTN_VIS_MAX_CALLS:-12}"
export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY="${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY:-1}"

declare -A RUN_IDS=(
  [32]="2026-08-28_18-26-22"
  [64]="2026-08-27_00-08-59"
  [128]="2026-08-28_18-25-53"
  [256]="2026-08-28_09-06-30"
)

echo "===== START omega_perceiver_mix5_re2 full5+attn ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "cases=${CASES} tasks=${TASKS}" | tee -a "${MAIN_LOG}"
echo "attn steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} max_calls=${FASTWAM_ATTN_VIS_MAX_CALLS}" | tee -a "${MAIN_LOG}"

IFS=',' read -ra CASE_ARR <<< "${CASES}"
for LAT in "${CASE_ARR[@]}"; do
  LAT="$(echo "${LAT}" | xargs)"
  [[ -z "${LAT}" ]] && continue
  RUN_ID="${RUN_IDS[$LAT]}"
  CKPT="${CKPT_ROOT}/${RUN_ID}/checkpoints/weights/step_118005.pt"
  STATS="${CKPT_ROOT}/${RUN_ID}/dataset_stats.json"
  TAG="omega_perceiver_${LAT}_mix5_re2"
  if [[ ! -f "${CKPT}" ]]; then
    echo "Missing ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
    exit 1
  fi
  VIS_ROOT="${ROOT}/attn_vis_eval_${TAG}_${STAMP}"
  mkdir -p "${VIS_ROOT}"

  echo "========== [${TAG}] START $(date) ==========" | tee -a "${MAIN_LOG}"
  echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
  echo "attn_dir=${VIS_ROOT}" | tee -a "${MAIN_LOG}"

  for TASK in ${TASKS}; do
    echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
    export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}/${TASK}"
    mkdir -p "${FASTWAM_ATTN_VIS_DIR}"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK}" \
      EVALUATION.dataset_stats_path="${STATS}" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      +EVALUATION.ckpt_tag="${TAG}" \
      model.vggt_pretrained_path="${VGGT_OMEGA}" \
      model.spatial_perceiver_num_latents="${LAT}" \
      2>&1 | tee -a "${MAIN_LOG}"
    echo "---- [${TAG}] done task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
  done
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
done

echo "===== FINISHED omega_perceiver_mix5_re2 full5+attn $(date) =====" | tee -a "${MAIN_LOG}"
echo "log=${MAIN_LOG}"
