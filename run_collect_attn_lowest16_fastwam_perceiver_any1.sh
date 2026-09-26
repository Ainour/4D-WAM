#!/bin/bash
# lowest16 attn collect: FastWAM baseline + Perceiver-64
#   16 tasks × clean_novideo × 1 episode each (succ or fail, whatever comes first)
#   per-head (layers 0,14,29 × all 24 heads), first replan only
#   stage on local /tmp then flush to OSS
#
# Override:
#   TASKS="open_microwave hanging_mug" MODELS=perceiver bash ...

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"
ROBOTWIN_ATTN_STAGING="${ROBOTWIN_ATTN_STAGING:-/tmp/robotwin_attn_collect}"
export ROBOTWIN_ATTN_STAGING

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_ROOT="/mnt/data/oss/data/ckpt/fastwam"

FW_CKPT_DIR="${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-11_02-31-34"
FW_CKPT="${FW_CKPT_DIR}/checkpoints/weights/step_072555.pt"
FW_STATS="${FW_CKPT_DIR}/dataset_stats.json"
FW_TASK_CFG="robotwin_uncond_3cam_384_1e-4_select"
FW_TAG="lowest16_baseline_step072555"

PC_CKPT_DIR="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-09-10_22-52-07"
PC_CKPT="${PC_CKPT_DIR}/checkpoints/weights/step_290215.pt"
PC_STATS="${PC_CKPT_DIR}/dataset_stats.json"
PC_TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
PC_TAG="lowest16_perceiver64_step290215"
PC_LAT=64

ALL_TASKS=(
  hanging_mug
  turn_switch
  open_microwave
  place_can_basket
  move_stapler_pad
  stack_bowls_three
  pick_diverse_bottles
  place_mouse_pad
  place_object_basket
  scan_object
  move_can_pot
  place_bread_skillet
  place_object_stand
  stamp_seal
  place_object_scale
  press_stapler
)
if [[ -n "${TASKS:-}" ]]; then
  # shellcheck disable=SC2206
  ALL_TASKS=(${TASKS})
fi

TASK_CONFIGS="${TASK_CONFIGS:-demo_clean_novideo}"
MODELS="${MODELS:-fastwam perceiver}"
TARGET_SUCC="${TARGET_SUCC:-0}"
TARGET_FAIL="${TARGET_FAIL:-0}"
TARGET_ANY="${TARGET_ANY:-1}"
MAX_EPS="${MAX_EPS:-5}"

LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}" "${ROBOTWIN_ATTN_STAGING}" "${OSS_EVAL_ROOT}/_batch_logs"
BATCH_STAMP="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG="${LOG_DIR}/attn_collect_lowest16_any1_${BATCH_STAMP}.log"

setup_vis_env() {
  local VIS_ROOT="$1"
  export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}"
  export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,9}"
  export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"
  export FASTWAM_ATTN_VIS_PER_HEAD="${FASTWAM_ATTN_VIS_PER_HEAD:-1}"
  export FASTWAM_ATTN_VIS_HEADS="${FASTWAM_ATTN_VIS_HEADS:-all}"
  export FASTWAM_ATTN_VIS_SKIP_IMAGE="${FASTWAM_ATTN_VIS_SKIP_IMAGE:-1}"
  export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY="${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY:-1}"
  unset FASTWAM_ATTN_VIS_MAX_CALLS || true
  export FASTWAM_ATTN_COLLECT_SUCC="${TARGET_SUCC}"
  export FASTWAM_ATTN_COLLECT_FAIL="${TARGET_FAIL}"
  export FASTWAM_ATTN_COLLECT_ANY="${TARGET_ANY}"
}

run_one_fastwam() {
  local TASK="$1"
  local TASK_CONFIG="$2"
  local STAMP
  STAMP="$(date +%Y%m%d_%H%M%S)"
  local VIS_ROOT="${OSS_EVAL_ROOT}/attn_collect_${FW_TAG}_any1_${TASK}_${TASK_CONFIG}_${STAMP}"
  local MAIN_LOG="${LOG_DIR}/attn_collect_${FW_TAG}_any1_${TASK}_${TASK_CONFIG}_${STAMP}.log"
  mkdir -p "${VIS_ROOT}"
  setup_vis_env "${VIS_ROOT}"

  {
    echo "===== START model=fastwam tag=${FW_TAG} task=${TASK} ${TASK_CONFIG} $(date) ====="
    echo "CKPT=${FW_CKPT}"
    echo "VIS_ROOT(OSS final)=${VIS_ROOT}"
    echo "STAGING=${ROBOTWIN_ATTN_STAGING} -> flush OSS"
    echo "steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} per_head=${FASTWAM_ATTN_VIS_PER_HEAD} heads=${FASTWAM_ATTN_VIS_HEADS}"
    echo "targets any=${TARGET_ANY} first_replan_only=${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY}"
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  python experiments/robotwin/eval_robotwin_single.py \
    task="${FW_TASK_CFG}" \
    ckpt="${FW_CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${FW_STATS}" \
    EVALUATION.policy_name=fastwam_policy \
    EVALUATION.eval_num_episodes="${MAX_EPS}" \
    EVALUATION.output_dir="${OSS_EVAL_ROOT}/${FW_TAG}_attn_any1/${STAMP}" \
    +EVALUATION.ckpt_tag="${FW_TAG}_attn_any1" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE fastwam ${TASK} ${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
  ls -d "${VIS_ROOT}"/infer_action_*_success "${VIS_ROOT}"/infer_action_*_fail 2>/dev/null \
    | tee -a "${MAIN_LOG}" "${BATCH_LOG}" || true
}

run_one_perceiver() {
  local TASK="$1"
  local TASK_CONFIG="$2"
  local STAMP
  STAMP="$(date +%Y%m%d_%H%M%S)"
  local VIS_ROOT="${OSS_EVAL_ROOT}/attn_collect_${PC_TAG}_any1_${TASK}_${TASK_CONFIG}_${STAMP}"
  local MAIN_LOG="${LOG_DIR}/attn_collect_${PC_TAG}_any1_${TASK}_${TASK_CONFIG}_${STAMP}.log"
  mkdir -p "${VIS_ROOT}"
  setup_vis_env "${VIS_ROOT}"

  {
    echo "===== START model=perceiver tag=${PC_TAG} task=${TASK} ${TASK_CONFIG} $(date) ====="
    echo "CKPT=${PC_CKPT}"
    echo "VIS_ROOT(OSS final)=${VIS_ROOT}"
    echo "STAGING=${ROBOTWIN_ATTN_STAGING} -> flush OSS"
    echo "steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} per_head=${FASTWAM_ATTN_VIS_PER_HEAD} heads=${FASTWAM_ATTN_VIS_HEADS} lat=${PC_LAT}"
    echo "targets any=${TARGET_ANY} first_replan_only=${FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY}"
  } | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${PC_TASK_CFG}" \
    ckpt="${PC_CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${PC_STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    EVALUATION.eval_num_episodes="${MAX_EPS}" \
    EVALUATION.output_dir="${OSS_EVAL_ROOT}/${PC_TAG}_attn_any1/${STAMP}" \
    +EVALUATION.ckpt_tag="${PC_TAG}_attn_any1" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents="${PC_LAT}" \
    2>&1 | tee -a "${MAIN_LOG}" "${BATCH_LOG}"

  echo "===== DONE perceiver ${TASK} ${TASK_CONFIG} $(date) =====" | tee -a "${MAIN_LOG}" "${BATCH_LOG}"
  ls -d "${VIS_ROOT}"/infer_action_*_success "${VIS_ROOT}"/infer_action_*_fail 2>/dev/null \
    | tee -a "${MAIN_LOG}" "${BATCH_LOG}" || true
}

{
  echo "===== BATCH lowest16 attn any1 fastwam+perceiver ${BATCH_STAMP} ====="
  echo "tasks=${ALL_TASKS[*]}"
  echo "configs=${TASK_CONFIGS}"
  echo "models=${MODELS}"
  echo "targets any>=${TARGET_ANY}"
  echo "OSS_EVAL_ROOT=${OSS_EVAL_ROOT}"
  echo "ROBOTWIN_ATTN_STAGING=${ROBOTWIN_ATTN_STAGING}"
  df -h /tmp /mnt/data/nas /mnt/data/oss | head -10 || true
} | tee -a "${BATCH_LOG}"

[[ -f "${FW_CKPT}" ]] || { echo "MISSING ${FW_CKPT}"; exit 1; }
[[ -f "${PC_CKPT}" ]] || { echo "MISSING ${PC_CKPT}"; exit 1; }

for MODEL in ${MODELS}; do
  for TASK in "${ALL_TASKS[@]}"; do
    for TASK_CONFIG in ${TASK_CONFIGS}; do
      case "${MODEL}" in
        fastwam) run_one_fastwam "${TASK}" "${TASK_CONFIG}" ;;
        perceiver) run_one_perceiver "${TASK}" "${TASK_CONFIG}" ;;
        *) echo "Unknown MODEL=${MODEL}"; exit 1 ;;
      esac
    done
  done
done

echo "===== BATCH ALL DONE $(date) =====" | tee -a "${BATCH_LOG}"
