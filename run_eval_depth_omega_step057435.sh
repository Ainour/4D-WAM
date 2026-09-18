#!/bin/bash
# Depth (vggt-omega) final ckpt step_057435 — tasks aligned with training (oneTask: hanging_mug).
# Train run: robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-09-14_02-11-28
# Data: robotwin_select_yrc_oneTask → hanging_mug only (544 eps).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR SAVE_DEPTH_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_DIR="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-09-14_02-11-28"
CKPT="${CKPT_DIR}/checkpoints/weights/step_057435.pt"
STATS="${CKPT_DIR}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_depth"
TAG="depth_omega_step057435"
RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
# Align with training data (oneTask hanging_mug). Override with TASKS=... if needed.
TASKS="${TASKS:-hanging_mug}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_${TAG}_${STAMP}.log"

{
  echo "===== ${TAG} eval ${STAMP} ====="
  echo "ckpt=${CKPT}"
  echo "stats=${STATS}"
  echo "tasks=${TASKS}"
  echo "results_root=${RESULTS_ROOT}"
  ls -lh "${CKPT}"
} | tee -a "${MAIN_LOG}"

if [[ ! -f "${CKPT}" ]]; then
  echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
  exit 1
fi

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
    2>&1 | tee -a "${MAIN_LOG}"
done

echo "===== DONE $(date) =====" | tee -a "${MAIN_LOG}"
echo "Results: ${RESULTS_ROOT}/${TAG}/" | tee -a "${MAIN_LOG}"
