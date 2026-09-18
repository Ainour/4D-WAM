#!/bin/bash
# After anticollapse attn: resume unfinished SR
#   1) fastwam_mix5 full5 (step_029505 @ 2026-09-08_16-25-34) — use single_yrc-style? baseline uses manager
#   2) gate(3dmix) remaining phases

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
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/resume_unfinished_${STAMP}.log"

{
  echo "===== resume unfinished after anticollapse attn ${STAMP} ====="
  date
  df -h /mnt/data/nas | head -2
} | tee -a "${MAIN_LOG}"

echo "===== A) fastwam_mix5 full5 =====" | tee -a "${MAIN_LOG}"
MIX5_CKPT="${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-08_16-25-34/checkpoints/weights/step_029505.pt"
MIX5_STATS="${CKPT_ROOT}/final_robotwin_uncond_3cam_384_1e-4/2026-09-08_16-25-34/dataset_stats.json"
TAG_MIX5="fastwam_mix5"
TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"

# Use single-phase eval with explicit output under TAG to avoid manager path mismatch
# (previous failure: results under step_029505/ but manager looked for fastwam_mix5/).
run_mix5_phase() {
  local TASK="$1"
  local TASK_CONFIG="$2"
  local PHASE_STAMP
  PHASE_STAMP="$(date +%Y%m%d_%H%M%S)"
  echo "---- [${TAG_MIX5}] ${TASK} ${TASK_CONFIG} $(date) ----" | tee -a "${MAIN_LOG}"
  python experiments/robotwin/eval_robotwin_single.py \
    task=robotwin_uncond_3cam_384_1e-4_select \
    ckpt="${MIX5_CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${MIX5_STATS}" \
    EVALUATION.policy_name=fastwam_policy \
    EVALUATION.output_dir="${ROOT}/evaluate_results/robotwin/${TAG_MIX5}/${PHASE_STAMP}" \
    +EVALUATION.ckpt_tag="${TAG_MIX5}" \
    2>&1 | tee -a "${MAIN_LOG}"
}

for TASK in ${TASKS}; do
  run_mix5_phase "${TASK}" demo_clean
  run_mix5_phase "${TASK}" demo_randomized
done

echo "===== B) gate(3dmix) resume remaining =====" | tee -a "${MAIN_LOG}"
GATE_CKPT="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_3dmix/2026-09-08_21-05-41/checkpoints/weights/step_118005.pt"
GATE_STATS="${CKPT_ROOT}/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_3dmix/2026-09-08_21-05-41/dataset_stats.json"
GATE_TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_3dmix"
TAG_GATE="fastwam_perceiver_gate_mix5"

run_gate_phase() {
  local TASK="$1"
  local TASK_CONFIG="$2"
  local PHASE_STAMP
  PHASE_STAMP="$(date +%Y%m%d_%H%M%S)"
  echo "---- [${TAG_GATE}] ${TASK} ${TASK_CONFIG} $(date) ----" | tee -a "${MAIN_LOG}"
  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${GATE_TASK}" \
    ckpt="${GATE_CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.dataset_stats_path="${GATE_STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    EVALUATION.output_dir="${ROOT}/evaluate_results/robotwin/${TAG_GATE}/${PHASE_STAMP}" \
    +EVALUATION.ckpt_tag="${TAG_GATE}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents=128 \
    2>&1 | tee -a "${MAIN_LOG}"
}

# already have: hanging both, stapler both, microwave clean
run_gate_phase open_microwave demo_randomized
run_gate_phase place_can_basket demo_clean
run_gate_phase place_can_basket demo_randomized
run_gate_phase turn_switch demo_clean
run_gate_phase turn_switch demo_randomized

echo "===== ALL RESUME DONE $(date) =====" | tee -a "${MAIN_LOG}"
df -h /mnt/data/nas | head -2 | tee -a "${MAIN_LOG}"
