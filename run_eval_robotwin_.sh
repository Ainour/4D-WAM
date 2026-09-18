#!/bin/bash

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"

LOG_FILE=/mnt/data/nas/yangrc/project/FastWAM/eval_robotwin.log
# TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
TASKS="hanging_mug"
CKPT=/mnt/data/nas/yangrc/project/FastWAM/checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt
DATASET_STATS=/mnt/data/nas/yangrc/project/FastWAM/checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/2026-05-06_10-37-25/checkpoints/weights/step_029505.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select/2026-05-06_10-37-25/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4/2026-07-29_08-54-07/checkpoints/weights/final_fastwam_clean.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4/2026-07-29_08-54-07/dataset_stats.json
CKPT=/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4/2026-08-06_14-36-44/checkpoints/weights/fastwam-select5-clean50.pt
DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4/2026-08-06_14-36-44/dataset_stats.json

exec > >(tee -a "$LOG_FILE") 2>&1

echo "========================================"
echo "Start evaluation at $(date)"
echo "========================================"

for TASK in $TASKS; do
    echo ""
    echo "[$(date)] Running task: $TASK"
    python experiments/robotwin/run_robotwin_manager.py \
        task=robotwin_uncond_3cam_384_1e-4_select \
        ckpt=$CKPT \
        EVALUATION.task_name=$TASK \
        EVALUATION.dataset_stats_path=$DATASET_STATS
    echo "[$(date)] Finished task: $TASK"
    echo "----------------------------------------"
done

echo ""
echo "========================================"
echo "All tasks completed at $(date)"
echo "========================================"
