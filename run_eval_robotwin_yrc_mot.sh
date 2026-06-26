#!/bin/bash

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/see_all_mot"

TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot/2026-05-05_07-14-57/checkpoints/weights/step_059005.pt
DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot/2026-05-05_07-14-57/dataset_stats.json

for TASK in $TASKS; do
    echo "Running task: $TASK"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
        task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot \
        ckpt=$CKPT \
        EVALUATION.task_name=$TASK \
        EVALUATION.dataset_stats_path=$DATASET_STATS \
        EVALUATION.policy_name=fastwam_policy_yrc
    echo "Finished task: $TASK"
    echo "========================================"
done

echo "All tasks completed!"
