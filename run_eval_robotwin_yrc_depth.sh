#!/bin/bash

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/eval/fastwam/depth_multi_resume/video"
export SAVE_DEPTH_DIR="/mnt/data/nas/yangrc/eval/fastwam/depth_multi_resume/depth"

# TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
TASKS="hanging_mug"
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-20_21-15-15/checkpoints/weights/step_014360.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-20_21-15-15/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-21_18-50-00/checkpoints/weights/step_014360.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-21_18-50-00/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-22_18-27-45/checkpoints/weights/step_022976.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-22_18-27-45/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-31_23-13-48/checkpoints/weights/step_059005.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-05-31_23-13-48/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-06-08_18-25-22/checkpoints/weights/step_028720.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-06-08_18-25-22/dataset_stats.json
CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-06-11_11-50-01/checkpoints/weights/step_028720.pt
DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_depth/2026-06-11_11-50-01/dataset_stats.json


for TASK in $TASKS; do
    echo "Running task: $TASK"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
        task=robotwin_uncond_3cam_384_1e-4_select_yrc_depth \
        ckpt=$CKPT \
        EVALUATION.task_name=$TASK \
        EVALUATION.dataset_stats_path=$DATASET_STATS \
        EVALUATION.policy_name=fastwam_policy_yrc
    echo "Finished task: $TASK"
    echo "========================================"
done

echo "All tasks completed!"
