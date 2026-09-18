#!/bin/bash
# Collect attention for omega_perceiver_future_64 (step_118005):
# hanging_mug, >=10 success + >=10 fail, every replan, steps 0,2,4,6,8,9, layers 0,14,29.
# Uses novideo configs to save disk. Runs clean then random until quotas met each.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
RUN="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-02_13-31-43"
CKPT="${RUN}/checkpoints/weights/step_118005.pt"
STATS="${RUN}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future"
TAG="omega_perceiver_future_64"
LAT=64
TASK="${TASK:-hanging_mug}"
TARGET_SUCC="${TARGET_SUCC:-10}"
TARGET_FAIL="${TARGET_FAIL:-10}"
MAX_EPS="${MAX_EPS:-80}"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_future64_${BATCH_STAMP}.log"

run_one() {
  local TASK_CONFIG="$1"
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
    df -h /mnt/data/nas | head -2 || true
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
    +EVALUATION.ckpt_tag="${TAG}_attn" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE config=${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
  ls -d "${VIS_ROOT}"/infer_action_*_success "${VIS_ROOT}"/infer_action_*_fail 2>/dev/null \
    | tee -a "${MAIN_LOG}" "${BATCH_LOG}" || true
}

echo "===== BATCH future64 attn 10/10 ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"
run_one demo_clean_novideo
run_one demo_randomized_novideo
echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
