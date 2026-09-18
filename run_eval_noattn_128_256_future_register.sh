#!/bin/bash
# No-attention RoboTwin eval batch:
#   1) omega_perceiver_{128,256}_mix5_re2 (final step_118005)
#   2) perceiver_future / future_joint / register / register_perceiver (given runs)
# Manager runs demo_clean then demo_randomized. No FASTWAM_ATTN_VIS_*.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_noattn_128_256_future_register_${STAMP}.log"

run_model() {
  local TAG="$1"
  local TASK_CFG="$2"
  local CKPT="$3"
  local STATS="$4"
  shift 4
  local EXTRA=("$@")

  echo "========== [${TAG}] START $(date) ==========" | tee -a "${MAIN_LOG}"
  echo "ckpt=${CKPT}" | tee -a "${MAIN_LOG}"
  echo "task_cfg=${TASK_CFG}" | tee -a "${MAIN_LOG}"
  echo "extra=${EXTRA[*]:-}" | tee -a "${MAIN_LOG}"

  if [[ ! -f "${CKPT}" ]]; then
    echo "MISSING ckpt: ${CKPT}" | tee -a "${MAIN_LOG}"
    return 1
  fi

  for TASK in ${TASKS}; do
    echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK}" \
      EVALUATION.dataset_stats_path="${STATS}" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      +EVALUATION.ckpt_tag="${TAG}" \
      model.vggt_pretrained_path="${VGGT_OMEGA}" \
      "${EXTRA[@]}" \
      2>&1 | tee -a "${MAIN_LOG}"
  done
  echo "========== [${TAG}] DONE $(date) ==========" | tee -a "${MAIN_LOG}"
}

echo "===== BATCH no-attn eval ${STAMP} =====" | tee -a "${MAIN_LOG}"
echo "tasks=${TASKS}" | tee -a "${MAIN_LOG}"

# ---- 128 / 256 mix5_re2 ----
run_model \
  "omega_perceiver_128_mix5_re2" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-28_18-25-53/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-28_18-25-53/dataset_stats.json" \
  model.spatial_perceiver_num_latents=128

run_model \
  "omega_perceiver_256_mix5_re2" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-28_09-06-30/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-28_09-06-30/dataset_stats.json" \
  model.spatial_perceiver_num_latents=256

# ---- perceiver_future ----
run_model \
  "omega_perceiver_future_64" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-02_13-31-43/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-02_13-31-43/dataset_stats.json" \
  model.spatial_perceiver_num_latents=64

# ---- perceiver_future_joint ----
run_model \
  "omega_perceiver_future_joint_64" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_joint" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_joint/2026-09-02_12-48-00/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_joint/2026-09-02_12-48-00/dataset_stats.json" \
  model.spatial_perceiver_num_latents=64

# ---- register ----
run_model \
  "omega_register" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register/2026-08-29_17-23-37/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register/2026-08-29_17-23-37/dataset_stats.json"

# ---- register_perceiver ----
run_model \
  "omega_register_perceiver_128" \
  "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver/2026-08-29_15-42-53/checkpoints/weights/step_118005.pt" \
  "${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver/2026-08-29_15-42-53/dataset_stats.json" \
  model.spatial_perceiver_num_latents=128

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${MAIN_LOG}"
