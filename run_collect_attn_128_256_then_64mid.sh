#!/bin/bash
# Priority:
#   1) omega_perceiver_{128,256}_mix5_re2 final (step_118005): clean + random
#   2) omega_perceiver_64_mix5_re mid ~50% (step_060000) random  [clean already done]
#   3) omega_perceiver_64_mix5_re mid ~75% (step_080000): clean + random
# Each: >=10 succ + >=10 fail, every replan, steps 0,2,4,6,8,9, layers 0,14,29.
# Uses *_novideo task configs to reduce disk use.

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
TASK="${TASK:-hanging_mug}"
TARGET_SUCC="${TARGET_SUCC:-10}"
TARGET_FAIL="${TARGET_FAIL:-10}"
MAX_EPS="${MAX_EPS:-80}"

declare -A RE2_RUN=(
  [128]="2026-08-28_18-25-53"
  [256]="2026-08-28_09-06-30"
)
RE64="2026-08-13_08-57-49"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_128_256_then_64mid_${BATCH_STAMP}.log"

run_one() {
  local CKPT="$1"
  local TAG="$2"
  local LAT="$3"
  local TASK_CONFIG="$4"   # demo_clean_novideo / demo_randomized_novideo
  local STATS="$5"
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
    echo "===== START tag=${TAG} lat=${LAT} config=${TASK_CONFIG} $(date) ====="
    echo "CKPT=${CKPT}"
    echo "VIS_ROOT=${VIS_ROOT}"
    df -h /mnt/data/nas | head -2 || true
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  # Abort early if disk critically low
  local avail_g
  avail_g=$(df -BG /mnt/data/nas | awk 'NR==2{gsub(/G/,"",$4); print $4}')
  if [[ "${avail_g}" -lt 20 ]]; then
    echo "ABORT: only ${avail_g}G free on NAS" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
    exit 28
  fi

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
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE tag=${TAG} config=${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
}

echo "===== BATCH 128/256 then 64 mid50/75 ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"

# ---- 1) 128 / 256 finals (mix5_re2) ----
for LAT in 128 256; do
  RUN="${RE2_RUN[${LAT}]}"
  CKPT="${CKPT_ROOT}/${RUN}/checkpoints/weights/step_118005.pt"
  STATS="${CKPT_ROOT}/${RUN}/dataset_stats.json"
  TAG="omega_perceiver_${LAT}_mix5_re2"
  for CFG in demo_clean_novideo demo_randomized_novideo; do
    run_one "${CKPT}" "${TAG}" "${LAT}" "${CFG}" "${STATS}"
  done
done

# ---- 2) 64 mix5_re ~50% (step_060000): random only (clean done) ----
CKPT64="${CKPT_ROOT}/${RE64}/checkpoints/weights/step_060000.pt"
STATS64="${CKPT_ROOT}/${RE64}/dataset_stats.json"
run_one "${CKPT64}" "omega_perceiver_64_mix5_re_step060000" 64 demo_randomized_novideo "${STATS64}"

# ---- 3) 64 mix5_re ~75% (step_080000): clean + random ----
CKPT75="${CKPT_ROOT}/${RE64}/checkpoints/weights/step_080000.pt"
run_one "${CKPT75}" "omega_perceiver_64_mix5_re_step080000" 64 demo_clean_novideo "${STATS64}"
run_one "${CKPT75}" "omega_perceiver_64_mix5_re_step080000" 64 demo_randomized_novideo "${STATS64}"

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
