#!/bin/bash

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/eval/fastwam/mot_dit_vggt_omega_register_perceiver"

# TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
TASKS="hanging_mug"

CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver/2026-08-09_09-25-27/checkpoints/weights/omega_rigister_perceiver_mix5.pt
DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver/2026-08-09_09-25-27/dataset_stats.json

# Extra hydra overrides can be passed after the script, e.g.:
#   bash run_eval_robotwin_yrc_mot_dit_register_perceiver.sh model.spatial_perceiver_num_latents=64
#   bash run_eval_robotwin_yrc_mot_dit_register_perceiver.sh model.vggt_pretrained_path=/path/to/vggt_omega_1b_512.pt
# Action trajectories (absolute 14-D qpos + success) are auto-saved under:
#   evaluate_results/robotwin/<ckpt_tag>/<run_ts>/<task>/trajectories/
EXTRA_ARGS=("$@")

for TASK in $TASKS; do
    echo "Running task: $TASK"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
        task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_register_perceiver \
        ckpt=$CKPT \
        EVALUATION.task_name=$TASK \
        EVALUATION.dataset_stats_path=$DATASET_STATS \
        EVALUATION.policy_name=fastwam_policy_yrc \
        "${EXTRA_ARGS[@]}"
    echo "Finished task: $TASK"
    echo "========================================"
done

echo "All tasks completed!"
