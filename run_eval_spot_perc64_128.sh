#!/bin/bash
# Spot SR checks (queued after mix5 orch):
#   1) perc64  open_microwave     clean+random
#   2) perc128 place_can_basket   clean+random
#   3) perc64  place_can_basket   clean only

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
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"

RUN64="2026-08-27_00-08-59"
RUN128="2026-08-28_18-25-53"
CKPT64="${CKPT_ROOT}/${RUN64}/checkpoints/weights/step_118005.pt"
STATS64="${CKPT_ROOT}/${RUN64}/dataset_stats.json"
CKPT128="${CKPT_ROOT}/${RUN128}/checkpoints/weights/step_118005.pt"
STATS128="${CKPT_ROOT}/${RUN128}/dataset_stats.json"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_spot_perc64_128_${STAMP}.log"

run_both() {
  local TAG="$1"
  local CKPT="$2"
  local STATS="$3"
  local LAT="$4"
  local TASK="$5"
  echo "---- [${TAG}] task=${TASK} clean+random $(date) ----" | tee -a "${MAIN_LOG}"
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
}

run_one_phase() {
  local TAG="$1"
  local CKPT="$2"
  local STATS="$3"
  local LAT="$4"
  local TASK="$5"
  local TASK_CONFIG="$6"
  local PHASE_STAMP
  PHASE_STAMP="$(date +%Y%m%d_%H%M%S)"
  echo "---- [${TAG}] task=${TASK} config=${TASK_CONFIG} $(date) ----" | tee -a "${MAIN_LOG}"
  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    EVALUATION.output_dir="${ROOT}/evaluate_results/robotwin/${TAG}/${PHASE_STAMP}" \
    +EVALUATION.ckpt_tag="${TAG}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}"
}

echo "===== spot perc SR ${STAMP} =====" | tee -a "${MAIN_LOG}"

# 1) perc64 open_microwave both
run_both "omega_perceiver_64_mix5_re" "${CKPT64}" "${STATS64}" 64 open_microwave

# 2) perc128 place_can_basket both
run_both "omega_perceiver_128_mix5_re2" "${CKPT128}" "${STATS128}" 128 place_can_basket

# 3) perc64 place_can_basket one side (clean)
run_one_phase "omega_perceiver_64_mix5_re" "${CKPT64}" "${STATS64}" 64 place_can_basket demo_clean

echo "===== spot perc SR DONE $(date) =====" | tee -a "${MAIN_LOG}"
