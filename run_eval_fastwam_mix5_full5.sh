#!/bin/bash
# Full RoboTwin eval (5 tasks × clean+random × 100 ep) for baseline FastWAM mix5
# (no spatial / no VGGT): final_robotwin_uncond .../2026-09-04_08-09-21/fastwam-mix5.pt

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL || true

CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
RUN="${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-04_08-09-21"
CKPT="${RUN}/checkpoints/weights/fastwam-mix5.pt"
STATS="${RUN}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select"
TAG="fastwam_mix5_baseline"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_${TAG}_full5_${STAMP}.log"

echo "===== ${TAG} full5 SR ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
echo "tasks=${TASKS}" | tee -a "${MAIN_LOG}"
if [[ ! -f "${CKPT}" ]]; then
  echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
  exit 1
fi

for TASK in ${TASKS}; do
  echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
  python experiments/robotwin/run_robotwin_manager.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy \
    +EVALUATION.ckpt_tag="${TAG}" \
    2>&1 | tee -a "${MAIN_LOG}"
done

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
