#!/bin/bash
# mix5 (robotwin2.0-fastwam-select, 5 tasks) trained AS route + GeoHAT → same 5-task SR eval.
# Both step_118005, lat=128. Tag = mix5_* (NOT lowest16).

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
# Same 5 tasks as mix5 / robotwin2.0-fastwam-select training.
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
LAT=128

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_mix5_as_route_geohat_${STAMP}.log"

if ! rg -q '^def get_model' experiments/robotwin/fastwam_policy_yrc/deploy_policy.py; then
  echo "FATAL: deploy_policy.py missing get_model" | tee -a "${MAIN_LOG}"
  exit 1
fi

run_one() {
  local TAG="$1"
  local TASK_CFG="$2"
  local CKPT="$3"
  local STATS="$4"

  echo "========== [${TAG}] START $(date) ==========" | tee -a "${MAIN_LOG}"
  echo "train_data=robotwin2.0-fastwam-select (mix5)" | tee -a "${MAIN_LOG}"
  echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
  if [[ ! -f "${CKPT}" ]]; then
    echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
    return 1
  fi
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
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
}

echo "===== mix5 AS route + GeoHAT select-5 eval ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "tasks=${TASKS} (match train: robotwin2.0-fastwam-select)" | tee -a "${MAIN_LOG}"

run_one \
  "mix5_as_route_step118005" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_route" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_route/2026-09-23_04-30-38/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_route/2026-09-23_04-30-38/dataset_stats.json"

run_one \
  "mix5_geohat_step118005" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat/2026-09-22_22-29-50/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat/2026-09-22_22-29-50/dataset_stats.json"

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
echo "Results: ${RESULTS_ROOT}/mix5_as_route_step118005/ and ${RESULTS_ROOT}/mix5_geohat_step118005/" | tee -a "${MAIN_LOG}"
