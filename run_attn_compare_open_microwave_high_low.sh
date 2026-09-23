#!/bin/bash
# open_microwave attn compare: low (perc128) + high-outlier (perc32), clean then random.
# Staging on NAS tmp -> flush to OSS VIS_ROOT (set FASTWAM_ATTN_VIS_DIR to OSS).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
TASK="${TASK:-open_microwave}"
TARGET_SUCC="${TARGET_SUCC:-2}"
TARGET_FAIL="${TARGET_FAIL:-2}"
MAX_EPS="${MAX_EPS:-60}"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_compare_open_microwave_${BATCH_STAMP}.log"

# tag|run|lat|note
MODELS=(
  "omega_perceiver_128_mix5_re2|2026-08-28_18-25-53|128|low_SR"
  "omega_perceiver_32_mix5_re2|2026-08-28_18-26-22|32|high_open_microwave"
)

run_one() {
  local TAG="$1"
  local RUN="$2"
  local LAT="$3"
  local NOTE="$4"
  local TASK_CONFIG="$5"
  local CKPT="${CKPT_ROOT}/${RUN}/checkpoints/weights/step_118005.pt"
  local STATS="${CKPT_ROOT}/${RUN}/dataset_stats.json"
  local STAMP
  STAMP="$(date +%Y%m%d_%H%M%S)"
  local VIS_ROOT="${OSS_EVAL_ROOT}/attn_collect_${TAG}_${TASK}_${TASK_CONFIG}_${STAMP}"
  local MAIN_LOG="${LOG_DIR}/attn_collect_${TAG}_${TASK}_${TASK_CONFIG}_${STAMP}.log"

  export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}"
  export FASTWAM_ATTN_VIS_OSS_DIR="${VIS_ROOT}"
  export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,2,4,6,8,9}"
  export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
  export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY="${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY:-0}"
  unset FASTWAM_ATTN_VIS_MAX_CALLS || true
  export FASTWAM_ATTN_COLLECT_SUCC="${TARGET_SUCC}"
  export FASTWAM_ATTN_COLLECT_FAIL="${TARGET_FAIL}"

  {
    echo "===== START ${TAG} (${NOTE}) task=${TASK} ${TASK_CONFIG} $(date) ====="
    echo "CKPT=${CKPT}"
    echo "VIS_ROOT=${VIS_ROOT} targets ${TARGET_SUCC}/${TARGET_FAIL} lat=${LAT}"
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
    EVALUATION.output_dir="${ROOT}/evaluate_results/robotwin/${TAG}_attn/${STAMP}" \
    +EVALUATION.ckpt_tag="${TAG}_attn" \
    +EVALUATION.results_root="${OSS_EVAL_ROOT}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE ${TAG} ${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
}

echo "===== BATCH open_microwave attn compare ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"
for SPEC in "${MODELS[@]}"; do
  IFS='|' read -r TAG RUN LAT NOTE <<<"${SPEC}"
  run_one "${TAG}" "${RUN}" "${LAT}" "${NOTE}" demo_clean_novideo
  run_one "${TAG}" "${RUN}" "${LAT}" "${NOTE}" demo_randomized_novideo
done
echo "===== ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
echo "BATCH_LOG=${BATCH_LOG}"
