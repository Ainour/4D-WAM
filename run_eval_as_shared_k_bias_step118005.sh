#!/bin/bash
# Final-step SR eval for AS bridges trained on lowest16 (lat=128):
#   1) as_shared_k  step_118005
#   2) as_bias      step_118005
# select-5 × clean+random → OSS.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL \
  FASTWAM_TRAJ_DIAG_DIR FASTWAM_TRAJ_COLLECT_SUCC FASTWAM_TRAJ_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
LAT=128

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_as_shared_k_bias_${STAMP}.log"

run_one() {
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
  ls -lh "${CKPT}" | tee -a "${MAIN_LOG}"

  for TASK in ${TASKS}; do
    echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK}" \
      EVALUATION.dataset_stats_path="${STATS}" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      MULTIRUN.num_gpus=1 \
      MULTIRUN.max_tasks_per_gpu=1 \
      +EVALUATION.ckpt_tag="${TAG}" \
      +EVALUATION.results_root="${RESULTS_ROOT}" \
      model.vggt_pretrained_path="${VGGT_OMEGA}" \
      model.spatial_perceiver_num_latents="${LAT}" \
      2>&1 | tee -a "${MAIN_LOG}"
  done
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
}

echo "===== AS shared_k + bias select-5 eval ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "tasks=${TASKS}" | tee -a "${MAIN_LOG}"

run_one \
  "lowest16_as_shared_k_step118005" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_shared_k" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_shared_k/2026-09-21_17-36-08/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_shared_k/2026-09-21_17-36-08/dataset_stats.json"

run_one \
  "lowest16_as_bias_step118005" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_bias" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_bias/2026-09-21_17-45-58/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_bias/2026-09-21_17-45-58/dataset_stats.json"

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
echo "Results under ${RESULTS_ROOT}/lowest16_as_shared_k_step118005/ and .../lowest16_as_bias_step118005/" | tee -a "${MAIN_LOG}"
