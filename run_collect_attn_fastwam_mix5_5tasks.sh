#!/bin/bash
# Collect attention for baseline FastWAM mix5 (no spatial):
# 5 tasks × (clean_novideo + random_novideo), >=5 success + >=5 fail each.
# Steps 0,2,4,6,8,9; layers 0,14,29; every replan.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
RUN="${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-04_08-09-21"
CKPT="${RUN}/checkpoints/weights/fastwam-mix5.pt"
STATS="${RUN}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select"
TAG="fastwam_mix5_baseline"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
TARGET_SUCC="${TARGET_SUCC:-5}"
TARGET_FAIL="${TARGET_FAIL:-5}"
MAX_EPS="${MAX_EPS:-80}"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_${TAG}_5tasks_${BATCH_STAMP}.log"

run_one() {
  local TASK="$1"
  local TASK_CONFIG="$2"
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
    echo "===== START tag=${TAG} task=${TASK} config=${TASK_CONFIG} $(date) ====="
    echo "CKPT=${CKPT}"
    echo "VIS_ROOT=${VIS_ROOT}"
    echo "steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} first_replan_only=${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY}"
    echo "targets succ>=${TARGET_SUCC} fail>=${TARGET_FAIL}"
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  python experiments/robotwin/eval_robotwin_single.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy \
    EVALUATION.eval_num_episodes="${MAX_EPS}" \
    EVALUATION.output_dir="${OSS_EVAL_ROOT}/${TAG}_attn_collect_${TASK}_${TASK_CONFIG}_${STAMP}" \
    +EVALUATION.ckpt_tag="${TAG}_attn" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE task=${TASK} config=${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
  ls -d "${VIS_ROOT}"/infer_action_*_success "${VIS_ROOT}"/infer_action_*_fail 2>/dev/null \
    | tee -a "${MAIN_LOG}" "${BATCH_LOG}" || true
}

echo "===== BATCH ${TAG} attn 5/5 × 5 tasks ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"
echo "ckpt=${CKPT}" | tee -a "${BATCH_LOG}"
if [[ ! -f "${CKPT}" ]]; then
  echo "MISSING ckpt: ${CKPT}" | tee -a "${BATCH_LOG}"
  exit 1
fi

for TASK in ${TASKS}; do
  run_one "${TASK}" demo_clean_novideo
  run_one "${TASK}" demo_randomized_novideo
done

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
