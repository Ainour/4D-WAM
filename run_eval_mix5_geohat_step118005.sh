#!/bin/bash
# mix5 GeoHAT only (route already done). Fix: deploy now passes vggt_image_is_pad
# through *args/**kwargs infer_action wrappers (GeoHAT / ASFuse / Spotlight).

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
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
LAT=128
TAG="mix5_geohat_step118005"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat"
CKPT="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat/2026-09-22_22-29-50/checkpoints/weights/step_118005.pt"
STATS="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat/2026-09-22_22-29-50/dataset_stats.json"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_mix5_geohat_rerun_${STAMP}.log"

if ! rg -q '^def get_model' experiments/robotwin/fastwam_policy_yrc/deploy_policy.py; then
  echo "FATAL: deploy_policy.py missing get_model" | tee -a "${MAIN_LOG}"
  exit 1
fi
if ! rg -q '_infer_action_accepts' experiments/robotwin/fastwam_policy_yrc/deploy_policy.py; then
  echo "FATAL: deploy_policy.py missing _infer_action_accepts (vggt pad fix)" | tee -a "${MAIN_LOG}"
  exit 1
fi
if [[ ! -f "${CKPT}" ]]; then
  echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
  exit 1
fi

echo "===== mix5 GeoHAT rerun ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "tag=${TAG} tasks=${TASKS}" | tee -a "${MAIN_LOG}"
echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
ls -lh "${CKPT}" | tee -a "${MAIN_LOG}"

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

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
echo "Results: ${RESULTS_ROOT}/${TAG}/" | tee -a "${MAIN_LOG}"
