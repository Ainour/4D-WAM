#!/bin/bash
# Attn collect for omega_perceiver_64_mix5_re:
#   1) final named ckpt + demo_clean
#   2) mid ckpt step_060000 + demo_clean
#   3) mid ckpt step_060000 + demo_randomized
# Each job stops at >=10 success and >=10 fail (every replan; steps 0,2,4,6,8,9; layers 0,14,29).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

CKPT_DIR="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-13_08-57-49"
STATS="${CKPT_DIR}/dataset_stats.json"
VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
TASK="${TASK:-hanging_mug}"
TARGET_SUCC="${TARGET_SUCC:-10}"
TARGET_FAIL="${TARGET_FAIL:-10}"
MAX_EPS="${MAX_EPS:-80}"
MID_STEP="${MID_STEP:-060000}"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_64_mix5_re_mid_clean_${BATCH_STAMP}.log"

run_one() {
  local CKPT="$1"
  local TAG="$2"
  local TASK_CONFIG="$3"
  local STAMP
  STAMP="$(date +%Y%m%d_%H%M%S)"
  local VIS_ROOT="${OSS_EVAL_ROOT}/attn_collect_${TAG}_${TASK}_${TASK_CONFIG}_${STAMP}"
  local MAIN_LOG="${LOG_DIR}/attn_collect_${TAG}_${TASK}_${TASK_CONFIG}_${STAMP}.log"
  mkdir -p "${VIS_ROOT}"

  export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}"
  export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,2,4,6,8,9}"
  export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
  export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY="${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY:-0}"
  unset FASTWAM_ATTN_VIS_MAX_CALLS || true
  export FASTWAM_ATTN_COLLECT_SUCC="${TARGET_SUCC}"
  export FASTWAM_ATTN_COLLECT_FAIL="${TARGET_FAIL}"

  {
    echo "===== START tag=${TAG} config=${TASK_CONFIG} $(date) ====="
    echo "CKPT=${CKPT}"
    echo "VIS_ROOT=${VIS_ROOT}"
    echo "steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} first_replan_only=${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY}"
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    EVALUATION.eval_num_episodes="${MAX_EPS}" \
    EVALUATION.output_dir="${OSS_EVAL_ROOT}/${TAG}_attn_collect_${TASK_CONFIG}_${STAMP}" \
    +EVALUATION.ckpt_tag="${TAG}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents=64 \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE tag=${TAG} config=${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
  echo "Results: ${VIS_ROOT}" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
}

echo "===== BATCH 64 mix5_re mid+clean ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"

# 1) final named ckpt — clean (random already collected 20260902_162718)
run_one \
  "${CKPT_DIR}/checkpoints/weights/omega_perceiver_64_mix5_re.pt" \
  "omega_perceiver_64_mix5_re" \
  "demo_clean"

# 2) mid ckpt — clean
run_one \
  "${CKPT_DIR}/checkpoints/weights/step_${MID_STEP}.pt" \
  "omega_perceiver_64_mix5_re_step${MID_STEP}" \
  "demo_clean"

# 3) mid ckpt — randomized
run_one \
  "${CKPT_DIR}/checkpoints/weights/step_${MID_STEP}.pt" \
  "omega_perceiver_64_mix5_re_step${MID_STEP}" \
  "demo_randomized"

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
