#!/usr/bin/env bash
# One fixed checkpoint, five tasks x clean/randomized. No checkpoint sweep.
set -euo pipefail
if [[ $# -lt 4 ]]; then
  echo "Usage: bash $0 <soft_video_prior|spatial_query|baseline> <checkpoint.pt> <gpu_id> <unique_tag> [Hydra overrides...]" >&2
  exit 2
fi
readout_mode="$1"
readout_ckpt="$2"
readout_gpu="$3"
readout_tag="$4"
shift 4
case "$readout_mode" in
  soft_video_prior|spatial_query)
    readout_task="robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_${readout_mode}" ;;
  baseline)
    readout_task="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti" ;;
  *) echo "Unknown readout mode: $readout_mode" >&2; exit 2 ;;
esac
if [[ ! "$readout_gpu" =~ ^[0-9]+$ || ! "$readout_tag" =~ ^[a-zA-Z0-9_.-]+$ || "$readout_tag" == . || "$readout_tag" == .. ]]; then
  echo "Use a nonnegative GPU ID and a simple unique experiment tag (no slashes)." >&2
  exit 2
fi
# Resolve checkpoint relative to the caller before changing directory.
readout_ckpt="$(realpath -e -- "$readout_ckpt")"
if [[ ! -f "$readout_ckpt" ]]; then
  echo "Checkpoint must be a file: $readout_ckpt" >&2
  exit 2
fi
readout_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$readout_script_dir/.."
readout_stamp="$(date -u +%Y%m%d_%H%M%S)_${BASHPID}"
read -r -a readout_tasks <<< "${READOUT_EVAL_TASKS:-hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch}"
for readout_robot_task in "${readout_tasks[@]}"; do
  for readout_phase in demo_clean demo_randomized; do
    readout_command=(python experiments/robotwin/eval_robotwin_single_yrc.py
      "task=$readout_task" "ckpt=$readout_ckpt" "gpu_id=$readout_gpu"
      "EVALUATION.task_name=$readout_robot_task" "EVALUATION.task_config=$readout_phase"
      "EVALUATION.policy_name=fastwam_policy_yrc" "EVALUATION.instruction_type=unseen"
      "EVALUATION.eval_num_episodes=100" "EVALUATION.num_inference_steps=10"
      "EVALUATION.replan_steps=24" "seed=42" "mixed_precision=bf16"
      "+EVALUATION.ckpt_tag=$readout_tag"
      "+EVALUATION.results_root=/mnt/data/oss/data/evaluate_results/robotwin"
      "EVALUATION.output_dir=./evaluate_results/robotwin/${readout_tag}/${readout_stamp}"
      "$@")
    printf '%q ' "${readout_command[@]}"
    printf '\n'
    if [[ "${READOUT_EVAL_DRY_RUN:-0}" != 1 ]]; then
      "${readout_command[@]}"
    fi
  done
done
