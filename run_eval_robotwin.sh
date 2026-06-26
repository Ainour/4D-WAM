#!/bin/bash

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/eval/fastwam/sft_baseline_ori/video"

# TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
TASKS="hanging_mug"
CKPT=/mnt/data/nas/yangrc/project/FastWAM/checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt
DATASET_STATS=/mnt/data/nas/yangrc/project/FastWAM/checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/ckpt_04_22/checkpoints/weights/origin_04_22_step5.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/ckpt_04_22/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/ckpt_04_21/checkpoints/weights/step_027500.pt 没用，是另一个数据集的结果
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/ckpt_04_21/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/2026-05-06_10-37-25/checkpoints/weights/step_029505.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/2026-05-06_10-37-25/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_oneTask/2026-05-25_12-09-45/checkpoints/weights/step_007180.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_oneTask/2026-05-25_12-09-45/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/2026-05-29_16-24-38/checkpoints/weights/step_029505.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/2026-05-29_16-24-38/dataset_stats.json

for TASK in $TASKS; do
    echo "Running task: $TASK"
    python experiments/robotwin/run_robotwin_manager.py \
        task=robotwin_uncond_3cam_384_1e-4_select_oneTask \
        ckpt=$CKPT \
        EVALUATION.task_name=$TASK \
        EVALUATION.dataset_stats_path=$DATASET_STATS
    echo "Finished task: $TASK"
    echo "========================================"
done

echo "All tasks completed!"
        # task=robotwin_uncond_3cam_384_1e-4_select \
