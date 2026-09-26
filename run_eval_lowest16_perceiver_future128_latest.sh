#!/bin/bash
# perceiver_future on lowest16 (lat=128), mid-training latest ckpt → select-5 SR eval.
# Run dir: .../perceiver_future/2026-09-20_16-08-53  (text_embeds=lowest16)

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
CKPT_DIR="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-20_16-08-53"
# Prefer newest step_*.pt under weights/
CKPT="$(ls -1 "${CKPT_DIR}/checkpoints/weights"/step_*.pt | sort | tail -1)"
STATS="${CKPT_DIR}/dataset_stats.json"
STEP="$(basename "${CKPT}" .pt)"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future"
TAG="lowest16_perceiver_future128_${STEP}"
RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
LAT="${LAT:-128}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_${TAG}_${STAMP}.log"

{
  echo "===== ${TAG} select-5 eval ${STAMP} ====="
  echo "ckpt=${CKPT}"
  echo "stats=${STATS}"
  echo "tasks=${TASKS}"
  echo "latents=${LAT}"
  echo "results_root=${RESULTS_ROOT}"
  ls -lh "${CKPT}"
} | tee -a "${MAIN_LOG}"

for TASK in ${TASKS}; do
  echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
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
done

echo "===== DONE $(date) =====" | tee -a "${MAIN_LOG}"
echo "Results: ${RESULTS_ROOT}/${TAG}/" | tee -a "${MAIN_LOG}"
