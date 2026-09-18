#!/bin/bash
# Full5 SR eval for three newly finished trainings:
#   1) fastwam_perceiver_gate_mix5  (= perceiver_3dmix, lat=128, step_118005)
#   2) fastwam_mix5                 (= final baseline, step_029505)
#   3) omega_perceiver_future_128_mix5_fix.log
#        -> actually future_anticollapse lat=128, step_118005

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
MAIN_LOG="${LOG_DIR}/eval_new3_gate_mix5_future128_${STAMP}.log"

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

echo "===== new3 full5 SR ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "MAIN_LOG=${MAIN_LOG}" | tee -a "${MAIN_LOG}"

# 1) gate = 3dmix lat128
run_yrc \
  "fastwam_perceiver_gate_mix5" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_3dmix" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_3dmix/2026-09-08_21-05-41/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_3dmix/2026-09-08_21-05-41/dataset_stats.json" \
  model.spatial_perceiver_num_latents=128

# 2) baseline fastwam_mix5 (new epoch≈5 run)
run_baseline \
  "fastwam_mix5" \
  "robotwin_uncond_3cam_384_1e-4_select" \
  "${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-08_16-25-34/checkpoints/weights/step_029505.pt" \
  "${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-08_16-25-34/dataset_stats.json"

# 3) log name future_128 -> actually future_anticollapse lat128
run_yrc \
  "omega_perceiver_future_128_mix5" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-08_14-56-47/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-08_14-56-47/dataset_stats.json" \
  model.spatial_perceiver_num_latents=128

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
