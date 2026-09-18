#!/bin/bash
# Resume omega_perceiver_*_mix5_re2 full5+attn after path-bug abort.
# hanging_mug clean for 32 already done (0.55) under 20260901_155823.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_omega_perceiver_mix5_re2_full5_attn_RESUME_${STAMP}.log"

export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,-1}"
export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
export FASTWAM_ATTN_VIS_MAX_CALLS="${FASTWAM_ATTN_VIS_MAX_CALLS:-12}"
export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY="${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY:-1}"

declare -A RUN_IDS=(
  [32]="2026-08-28_18-26-22"
  [64]="2026-08-27_00-08-59"
  [128]="2026-08-28_18-25-53"
  [256]="2026-08-28_09-06-30"
)

PREV_RUN_TS="20260901_155823"
TAG32="omega_perceiver_32_mix5_re2"
VIS32="${ROOT}/attn_vis_eval_${TAG32}_20260901_155820"

echo "===== RESUME omega_perceiver_mix5_re2 full5+attn ${STAMP} =====" | tee -a "${MAIN_LOG}"

# ---- 32: finish hanging_mug random into previous run dir ----
CKPT32="${CKPT_ROOT}/${RUN_IDS[32]}/checkpoints/weights/step_118005.pt"
STATS32="${CKPT_ROOT}/${RUN_IDS[32]}/dataset_stats.json"
export FASTWAM_ATTN_VIS_DIR="${VIS32}/hanging_mug"
mkdir -p "${FASTWAM_ATTN_VIS_DIR}"

echo "---- [32] hanging_mug random (resume) $(date) ----" | tee -a "${MAIN_LOG}"
python experiments/robotwin/eval_robotwin_single_yrc.py \
  task="${TASK_CFG}" \
  ckpt="${CKPT32}" \
  gpu_id=0 \
  EVALUATION.task_name=hanging_mug \
  EVALUATION.task_config=demo_randomized \
  EVALUATION.dataset_stats_path="${STATS32}" \
  EVALUATION.policy_name=fastwam_policy_yrc \
  EVALUATION.output_dir="${ROOT}/evaluate_results/robotwin/${TASK_CFG}/${PREV_RUN_TS}" \
  +EVALUATION.ckpt_tag="${TAG32}" \
  model.vggt_pretrained_path="${VGGT_OMEGA}" \
  model.spatial_perceiver_num_latents=32 \
  2>&1 | tee -a "${MAIN_LOG}"

# ---- 32: remaining 4 tasks (full clean+random) ----
REMAIN32="move_stapler_pad open_microwave place_can_basket turn_switch"
for TASK in ${REMAIN32}; do
  echo "---- [${TAG32}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
  export FASTWAM_ATTN_VIS_DIR="${VIS32}/${TASK}"
  mkdir -p "${FASTWAM_ATTN_VIS_DIR}"
  python experiments/robotwin/run_robotwin_manager_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT32}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${STATS32}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    +EVALUATION.ckpt_tag="${TAG32}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents=32 \
    2>&1 | tee -a "${MAIN_LOG}"
done
echo "========== [${TAG32}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"

# ---- 64 / 128 / 256 full 5 tasks ----
for LAT in 64 128 256; do
  TAG="omega_perceiver_${LAT}_mix5_re2"
  CKPT="${CKPT_ROOT}/${RUN_IDS[$LAT]}/checkpoints/weights/step_118005.pt"
  STATS="${CKPT_ROOT}/${RUN_IDS[$LAT]}/dataset_stats.json"
  VIS_ROOT="${ROOT}/attn_vis_eval_${TAG}_${STAMP}"
  mkdir -p "${VIS_ROOT}"
  echo "========== [${TAG}] START $(date) ==========" | tee -a "${MAIN_LOG}"
  for TASK in hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch; do
    echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
    export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}/${TASK}"
    mkdir -p "${FASTWAM_ATTN_VIS_DIR}"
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
  done
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
done

echo "===== FINISHED RESUME $(date) =====" | tee -a "${MAIN_LOG}"
echo "log=${MAIN_LOG}"
