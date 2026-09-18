#!/bin/bash
# Collect attention (PNG + numeric .npz) until >=10 success and >=10 fail, then stop.
# Model: omega_perceiver_32_mix5_re2 (step_118005). Task default: hanging_mug (demo_randomized).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
LAT="${LAT:-32}"
TASK="${TASK:-hanging_mug}"
TASK_CONFIG="${TASK_CONFIG:-demo_randomized}"
TARGET_SUCC="${TARGET_SUCC:-10}"
TARGET_FAIL="${TARGET_FAIL:-10}"

declare -A RUN_IDS=(
  [32]="2026-08-28_18-26-22"
  [64]="2026-08-27_00-08-59"
  [128]="2026-08-28_18-25-53"
  [256]="2026-08-28_09-06-30"
)

RUN_ID="${RUN_IDS[${LAT}]}"
CKPT="${CKPT_ROOT}/${RUN_ID}/checkpoints/weights/step_118005.pt"
STATS="${CKPT_ROOT}/${RUN_ID}/dataset_stats.json"
TAG="omega_perceiver_${LAT}_mix5_re2"

STAMP="$(date +%Y%m%d_%H%M%S)"
VIS_ROOT="${OSS_EVAL_ROOT}/attn_collect_${TAG}_${TASK}_${STAMP}"
LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}" "${VIS_ROOT}"
MAIN_LOG="${LOG_DIR}/attn_collect_${TAG}_${TASK}_${STAMP}.log"

export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}"
# Denoising steps + every episode replan (env step index in tag: r0000,r0024,...)
export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,2,4,6,8,9}"
export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY="${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY:-0}"
unset FASTWAM_ATTN_VIS_MAX_CALLS || true
export FASTWAM_ATTN_COLLECT_SUCC="${TARGET_SUCC}"
export FASTWAM_ATTN_COLLECT_FAIL="${TARGET_FAIL}"

echo "===== attn collect ${TAG} task=${TASK} succ>=${TARGET_SUCC} fail>=${TARGET_FAIL} ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "VIS_ROOT=${VIS_ROOT}" | tee -a "${MAIN_LOG}"
echo "steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} first_replan_only=${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY}" | tee -a "${MAIN_LOG}"

# Cap episodes as a safety; early-stop should fire first.
MAX_EPS="${MAX_EPS:-80}"

python experiments/robotwin/eval_robotwin_single_yrc.py \
  task="${TASK_CFG}" \
  ckpt="${CKPT}" \
  gpu_id=0 \
  EVALUATION.task_name="${TASK}" \
  EVALUATION.task_config="${TASK_CONFIG}" \
  EVALUATION.dataset_stats_path="${STATS}" \
  EVALUATION.policy_name=fastwam_policy_yrc \
  EVALUATION.eval_num_episodes="${MAX_EPS}" \
  EVALUATION.output_dir="${OSS_EVAL_ROOT}/${TAG}_attn_collect_${STAMP}" \
  +EVALUATION.ckpt_tag="${TAG}" \
  model.vggt_pretrained_path="${VGGT_OMEGA}" \
  model.spatial_perceiver_num_latents="${LAT}" \
  2>&1 | tee -a "${MAIN_LOG}"

echo "===== DONE $(date) =====" | tee -a "${MAIN_LOG}"
echo "Results under: ${VIS_ROOT}" | tee -a "${MAIN_LOG}"
ls -d "${VIS_ROOT}"/infer_action_*_success "${VIS_ROOT}"/infer_action_*_fail 2>/dev/null | tee -a "${MAIN_LOG}" || true
