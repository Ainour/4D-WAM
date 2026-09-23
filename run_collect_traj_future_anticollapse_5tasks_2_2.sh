#!/bin/bash
# future_anticollapse lat=128 traj diag: 5 tasks × clean_novideo, 2 succ + 2 fail each.
# Dumps stage on NAS and flush to OSS when each eval process exits.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"
RUN_DIR="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-08_14-56-47"
CKPT="${RUN_DIR}/checkpoints/weights/step_118005.pt"
STATS="${RUN_DIR}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse"
TAG="omega_perceiver_future_anticollapse_128"
LAT=128
TASKS="${TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean_novideo}"
TARGET_SUCC="${TARGET_SUCC:-2}"
TARGET_FAIL="${TARGET_FAIL:-2}"
MAX_EPS="${MAX_EPS:-60}"

LOG_DIR="${OSS_EVAL_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/traj_diag_${TAG}_5tasks_2_2_${BATCH_STAMP}.log"
TRAJ_ROOT="${OSS_EVAL_ROOT}/traj_diag_${TAG}_${BATCH_STAMP}"

export FASTWAM_TRAJ_DIAG_DIR="${TRAJ_ROOT}"
export FASTWAM_TRAJ_COLLECT_SUCC="${TARGET_SUCC}"
export FASTWAM_TRAJ_COLLECT_FAIL="${TARGET_FAIL}"
export FASTWAM_TRAJ_CKPT="${CKPT}"
export FASTWAM_TRAJ_POLICY="fastwam_policy_yrc"

echo "===== BATCH traj diag ${TAG} 2/2 × ${TASK_CONFIG} ${BATCH_STAMP} =====" | tee -a "${BATCH_LOG}"
echo "TRAJ_ROOT=${TRAJ_ROOT}" | tee -a "${BATCH_LOG}"
echo "CKPT=${CKPT}" | tee -a "${BATCH_LOG}"

for TASK in ${TASKS}; do
  STAMP="$(date +%Y%m%d_%H%M%S)"
  MAIN_LOG="${LOG_DIR}/traj_diag_${TAG}_${TASK}_${TASK_CONFIG}_${STAMP}.log"
  export FASTWAM_TRAJ_TASK="${TASK}"
  {
    echo "===== START ${TAG} task=${TASK} ${TASK_CONFIG} $(date) ====="
    echo "TRAJ_ROOT=${TRAJ_ROOT} targets ${TARGET_SUCC}/${TARGET_FAIL}"
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    EVALUATION.eval_num_episodes="${MAX_EPS}" \
    EVALUATION.output_dir="${OSS_EVAL_ROOT}/${TAG}_trajdiag/${BATCH_STAMP}" \
    +EVALUATION.ckpt_tag="${TAG}_trajdiag" \
    +EVALUATION.results_root="${OSS_EVAL_ROOT}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE ${TASK} ${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
done

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
echo "TRAJ_ROOT=${TRAJ_ROOT}" | tee -a "${BATCH_LOG}"
