#!/bin/bash
# Resume incomplete mix5 GeoHAT: place_can_basket random (clean=0.58 done) + turn_switch full.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL \
  FASTWAM_TRAJ_DIAG_DIR FASTWAM_TRAJ_COLLECT_SUCC FASTWAM_TRAJ_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
LAT=128
TAG="mix5_geohat_step118005"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat"
CKPT="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat/2026-09-22_22-29-50/checkpoints/weights/step_118005.pt"
STATS="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat/2026-09-22_22-29-50/dataset_stats.json"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_mix5_geohat_resume_${STAMP}.log"

run_mgr() {
  local TASK="$1"
  local START_PHASE="${2:-clean}"
  echo "---- [${TAG}] task=${TASK} start_phase=${START_PHASE} $(date) ----" | tee -a "${MAIN_LOG}"
  FASTWAM_EVAL_START_PHASE="${START_PHASE}" \
  python experiments/robotwin/run_robotwin_manager_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    MULTIRUN.num_gpus=1 \
    MULTIRUN.max_tasks_per_gpu=1 \
    +EVALUATION.ckpt_tag="${TAG}" \
    +EVALUATION.results_root="${RESULTS_ROOT}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}"
}

echo "===== mix5 GeoHAT resume ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "remaining: place_can_basket/random + turn_switch/clean+random" | tee -a "${MAIN_LOG}"

run_mgr place_can_basket random
run_mgr turn_switch clean

echo "===== RESUME ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
