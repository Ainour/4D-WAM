#!/bin/bash
# Attn vis for recently finished mix5 SR evals (AS route / bias / shared_k).
# Per (model, task, clean_novideo): collect >=1 success + >=1 fail.
# Layers: 0,14,29 (first / mid / last). No per-head. First replan only.
#
# Usage:
#   bash run_collect_attn_recent_as_succ1_fail1.sh
#   WAIT_GPU=0 MODELS="route" TASKS="hanging_mug" bash ...

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"
WAIT_GPU="${WAIT_GPU:-1}"
# Prefer OSS staging (NAS is near-full; do not use /tmp).
export ROBOTWIN_ATTN_STAGING="${ROBOTWIN_ATTN_STAGING:-/mnt/data/oss/data/tmp/robotwin_attn_collect}"
mkdir -p "${ROBOTWIN_ATTN_STAGING}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_PER_HEAD FASTWAM_ATTN_VIS_HEADS || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
LAT="${LAT:-128}"
TARGET_SUCC="${TARGET_SUCC:-1}"
TARGET_FAIL="${TARGET_FAIL:-1}"
MAX_EPS="${MAX_EPS:-40}"
TASK_CONFIGS="${TASK_CONFIGS:-demo_clean_novideo}"
TASKS="${TASKS:-hanging_mug turn_switch open_microwave place_can_basket move_stapler_pad}"
MODELS="${MODELS:-route bias shared_k}"

# name|task_cfg|ckpt_dir|tag
declare -A RUN_DIR TASK_CFG TAG_NAME
RUN_DIR[route]="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_route/2026-09-23_04-30-38"
RUN_DIR[bias]="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_bias/2026-09-21_17-45-58"
RUN_DIR[shared_k]="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_shared_k/2026-09-21_17-36-08"

TASK_CFG[route]="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_route"
TASK_CFG[bias]="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_bias"
TASK_CFG[shared_k]="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_shared_k"

TAG_NAME[route]="mix5_as_route_step118005"
TAG_NAME[bias]="lowest16_as_bias_step118005"
TAG_NAME[shared_k]="lowest16_as_shared_k_step118005"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_recent_as_s1f1_${BATCH_STAMP}.log"

wait_gpu() {
  if [[ "${WAIT_GPU}" != "1" ]]; then
    return 0
  fi
  echo "[$(date)] waiting for GPU / future128 eval to finish..." | tee -a "${BATCH_LOG}"
  while pgrep -f 'run_eval_lowest16_future_step290215_full16|run_robotwin_manager_yrc.py.*perceiver_future[^_]|eval_robotwin_single_yrc.py.*perceiver_future/' >/dev/null 2>&1 \
     || pgrep -f 'eval_robotwin_single_yrc.py.*step_290215' >/dev/null 2>&1; do
    sleep 60
  done
  # also require free VRAM roughly
  local used
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 0)"
  while [[ "${used}" -gt 2000 ]]; do
    echo "[$(date)] GPU mem used=${used}MiB; sleep..." | tee -a "${BATCH_LOG}"
    sleep 60
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 0)"
  done
  echo "[$(date)] GPU free; starting attn collect" | tee -a "${BATCH_LOG}"
}

setup_vis_env() {
  local VIS_ROOT="$1"
  export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}"
  export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0}"
  export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
  export FASTWAM_ATTN_VIS_PER_HEAD=0
  unset FASTWAM_ATTN_VIS_HEADS || true
  export FASTWAM_ATTN_VIS_SKIP_IMAGE="${FASTWAM_ATTN_VIS_SKIP_IMAGE:-0}"
  export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY=1
  unset FASTWAM_ATTN_VIS_MAX_CALLS || true
  export FASTWAM_ATTN_COLLECT_SUCC="${TARGET_SUCC}"
  export FASTWAM_ATTN_COLLECT_FAIL="${TARGET_FAIL}"
  unset FASTWAM_ATTN_COLLECT_ANY || true
}

run_one() {
  local MODE="$1"
  local TASK="$2"
  local TASK_CONFIG="$3"
  local RUN="${RUN_DIR[$MODE]}"
  local CKPT="${RUN}/checkpoints/weights/step_118005.pt"
  local STATS="${RUN}/dataset_stats.json"
  local CFG="${TASK_CFG[$MODE]}"
  local TAG="${TAG_NAME[$MODE]}"
  local STAMP
  STAMP="$(date +%Y%m%d_%H%M%S)"
  local VIS_ROOT="${OSS_EVAL_ROOT}/attn_collect_${TAG}_s1f1_${TASK}_${TASK_CONFIG}_${STAMP}"
  local MAIN_LOG="${LOG_DIR}/attn_collect_${TAG}_s1f1_${TASK}_${TASK_CONFIG}_${STAMP}.log"

  if [[ ! -f "${CKPT}" ]]; then
    echo "SKIP missing ckpt ${CKPT}" | tee -a "${BATCH_LOG}"
    return 0
  fi
  mkdir -p "${VIS_ROOT}"
  setup_vis_env "${VIS_ROOT}"

  {
    echo "===== START mode=${MODE} tag=${TAG} task=${TASK} ${TASK_CONFIG} $(date) ====="
    echo "CKPT=${CKPT}"
    echo "VIS_ROOT=${VIS_ROOT}"
    echo "layers=${FASTWAM_ATTN_VIS_LAYERS} steps=${FASTWAM_ATTN_VIS_STEPS} per_head=0 first_replan_only=1"
    echo "targets succ>=${TARGET_SUCC} fail>=${TARGET_FAIL} lat=${LAT}"
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${CFG}" \
    ckpt="${CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    EVALUATION.eval_num_episodes="${MAX_EPS}" \
    EVALUATION.output_dir="${OSS_EVAL_ROOT}/${TAG}_attn_s1f1/${STAMP}" \
    +EVALUATION.ckpt_tag="${TAG}_attn_s1f1" \
    +EVALUATION.results_root="${OSS_EVAL_ROOT}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE ${TAG} ${TASK} ${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
  ls -d "${VIS_ROOT}"/infer_action_*_success "${VIS_ROOT}"/infer_action_*_fail 2>/dev/null \
    | tee -a "${MAIN_LOG}" "${BATCH_LOG}" || true
}

{
  echo "===== BATCH recent AS attn s1f1 ${BATCH_STAMP} ====="
  echo "MODELS=${MODELS}"
  echo "TASKS=${TASKS}"
  echo "TASK_CONFIGS=${TASK_CONFIGS}"
  echo "layers=0,14,29 per_head=0 succ/fail=${TARGET_SUCC}/${TARGET_FAIL}"
} | tee -a "${BATCH_LOG}"

wait_gpu

for MODE in ${MODELS}; do
  for TASK in ${TASKS}; do
    for TC in ${TASK_CONFIGS}; do
      run_one "${MODE}" "${TASK}" "${TC}"
    done
  done
done

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
echo "batch_log=${BATCH_LOG}"
