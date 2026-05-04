#!/bin/bash

LOG_FILE=/mnt/data/nas/yangrc/project/FastWAM/eval_robotwin.log
TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
CKPT=/mnt/data/nas/yangrc/project/FastWAM/checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt
DATASET_STATS=/mnt/data/nas/yangrc/project/FastWAM/checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json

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
