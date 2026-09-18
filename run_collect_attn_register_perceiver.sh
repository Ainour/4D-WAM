#!/bin/bash
# Attn collect for omega_rigister_perceiver_mix5 (register+perceiver, default latents=128).
# clean + random, each >=10 succ / >=10 fail.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

CKPT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver/2026-08-09_09-25-27/checkpoints/weights/omega_rigister_perceiver_mix5.pt"
STATS="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver/2026-08-09_09-25-27/dataset_stats.json"
VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver"
TAG="omega_rigister_perceiver_mix5"
LAT="${LAT:-128}"
TASK="${TASK:-hanging_mug}"
TARGET_SUCC="${TARGET_SUCC:-10}"
TARGET_FAIL="${TARGET_FAIL:-10}"
MAX_EPS="${MAX_EPS:-80}"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_register_perceiver_${BATCH_STAMP}.log"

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
    echo "===== START tag=${TAG} lat=${LAT} config=${TASK_CONFIG} $(date) ====="
    echo "CKPT=${CKPT}"
    echo "VIS_ROOT=${VIS_ROOT}"
    df -h /mnt/data/nas | head -2 || true
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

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

  echo "===== DONE config=${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
}

echo "===== BATCH register_perceiver ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"
run_one demo_clean_novideo
run_one demo_randomized_novideo
echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
