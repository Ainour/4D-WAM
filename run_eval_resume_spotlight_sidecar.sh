#!/bin/bash
# Fill unfinished evals. Completed phases are not repeated:
#   sidecar  hanging_mug clean = 0.55
#   spotlight hanging_mug clean = 0.27
# Both hanging_mug random runs died early; the other four tasks never finished.

set -u
ROOT="/mnt/data/nas/yangrc/project/FastWAM"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
export RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
export VGGT_CKPT="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"

run_random_only () {
  local TASK_CFG="$1" CKPT="$2" STATS="$3" TAG="$4"
  shift 4
  echo "===== RANDOM ONLY ${TAG} hanging_mug $(date) ====="
  python experiments/robotwin/eval_robotwin_single_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    gpu_id=0 \
    EVALUATION.task_name=hanging_mug \
    EVALUATION.task_config=demo_randomized \
    EVALUATION.eval_num_episodes=100 \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    +EVALUATION.ckpt_tag="${TAG}" \
    +EVALUATION.results_root="${RESULTS_ROOT}" \
    model.vggt_pretrained_path="${VGGT_CKPT}" \
    "$@"
  local rc=$?
  echo "===== RANDOM ONLY ${TAG} exit=${rc} $(date) ====="
  return ${rc}
}

run_full5_tasks () {
  local TASK_CFG="$1" CKPT="$2" STATS="$3" TAG="$4"
  shift 4
  local TASK_NAME
  for TASK_NAME in "$@"; do
    echo "===== FULL ${TAG} ${TASK_NAME} $(date) ====="
    python experiments/robotwin/run_robotwin_manager_yrc.py \
      task="${TASK_CFG}" \
      ckpt="${CKPT}" \
      EVALUATION.task_name="${TASK_NAME}" \
      EVALUATION.eval_num_episodes=100 \
      EVALUATION.dataset_stats_path="${STATS}" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      MULTIRUN.num_gpus=1 \
      MULTIRUN.max_tasks_per_gpu=1 \
      +EVALUATION.ckpt_tag="${TAG}" \
      +EVALUATION.results_root="${RESULTS_ROOT}" \
      model.vggt_pretrained_path="${VGGT_CKPT}" \
      model.spatial_perceiver_num_latents=128
    echo "===== FULL ${TAG} ${TASK_NAME} exit=$? $(date) ====="
  done
}

SIDE_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar"
SIDE_CKPT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21/checkpoints/weights/step_118005.pt"
SIDE_STATS="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21/dataset_stats.json"
SIDE_TAG="mix5_complementary_omega_sidecar_step118005"

SPOT_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_spotlight"
SPOT_CKPT="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_spotlight/2026-09-26_18-27-49/checkpoints/weights/step_118005.pt"
SPOT_STATS="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_spotlight/2026-09-26_18-27-49/dataset_stats.json"
SPOT_TAG="mix5_spotlight_step118005"

run_random_only "${SIDE_CFG}" "${SIDE_CKPT}" "${SIDE_STATS}" "${SIDE_TAG}" \
  model.spatial_perceiver_num_latents=128
run_full5_tasks "${SIDE_CFG}" "${SIDE_CKPT}" "${SIDE_STATS}" "${SIDE_TAG}" \
  move_stapler_pad open_microwave place_can_basket turn_switch

run_random_only "${SPOT_CFG}" "${SPOT_CKPT}" "${SPOT_STATS}" "${SPOT_TAG}" \
  model.spatial_perceiver_num_latents=128
run_full5_tasks "${SPOT_CFG}" "${SPOT_CKPT}" "${SPOT_STATS}" "${SPOT_TAG}" \
  move_stapler_pad open_microwave place_can_basket turn_switch

echo "===== RESUME ALL DONE $(date) ====="
