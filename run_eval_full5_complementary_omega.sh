#!/bin/bash
# full5 eval for the two finished complementary-omega runs (step 118005).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
export RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
export VGGT_CKPT="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
unset SAVE_VIDEO_DIR || true

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${RESULTS_ROOT}/_batch_logs/eval_full5_complementary_omega_${STAMP}.log"
mkdir -p "${RESULTS_ROOT}/_batch_logs"
echo "${LOG}" > "${ROOT}/evaluate_results/robotwin/_batch_logs/eval_full5_complementary_omega_latest.path"

run_full5 () {
  local TASK_CFG="$1"
  local CKPT="$2"
  local STATS="$3"
  local TAG="$4"

  for TASK_NAME in \
    hanging_mug \
    move_stapler_pad \
    open_microwave \
    place_can_basket \
    turn_switch
  do
    echo "---- [${TAG}] task=${TASK_NAME} $(date) ----" | tee -a "${LOG}"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="$TASK_CFG" \
      ckpt="$CKPT" \
      EVALUATION.task_name="$TASK_NAME" \
      EVALUATION.eval_num_episodes=100 \
      EVALUATION.dataset_stats_path="$STATS" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      MULTIRUN.num_gpus=1 \
      MULTIRUN.max_tasks_per_gpu=1 \
      +EVALUATION.ckpt_tag="$TAG" \
      +EVALUATION.results_root="$RESULTS_ROOT" \
      model.vggt_pretrained_path="$VGGT_CKPT" \
      2>&1 | tee -a "${LOG}"
  done
}

echo "===== full5 complementary omega ${STAMP} =====" | tee -a "${LOG}"

run_full5 \
  robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega/2026-09-30_11-30-46/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega/2026-09-30_11-30-46/dataset_stats.json" \
  mix5_complementary_omega_step118005

echo "===== BATCH ALL DONE $(date) sidecar skipped =====" | tee -a "${LOG}"
