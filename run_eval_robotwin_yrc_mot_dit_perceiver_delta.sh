#!/bin/bash

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"
export SAVE_VIDEO_DIR="/mnt/data/nas/yangrc/eval/fastwam/mot_dit_vggt_omega_perceiver"

# TASKS="hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch"
TASKS="hanging_mug"
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/ckpt_04-27/checkpoints/weights/step_023610.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/ckpt_04-27/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/ckpt_04_23/checkpoints/weights/step_023605.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/ckpt_04_23/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/2026-05-02_00-22-54/checkpoints/weights/step_059005.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/2026-05-02_00-22-54/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/2026-05-04_12-21-44/checkpoints/weights/step_059005.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/2026-05-04_12-21-44/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/2026-05-06_22-15-27/checkpoints/weights/step_059005.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit/2026-05-06_22-15-27/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_oneTask/2026-05-13_08-22-35/checkpoints/weights/step_014360.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_oneTask/2026-05-13_08-22-35/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_entropy_oneTask/2026-05-13_20-35-07/checkpoints/weights/step_014360.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_entropy_oneTask/2026-05-13_20-35-07/dataset_stats.json
# CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_entropy_oneTask/2026-05-13_13-29-29/checkpoints/weights/step_014360.pt
# DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_entropy_oneTask/2026-05-13_13-29-29/dataset_stats.json

# vggt hanging_mug only vggt_attn mot_dit_vggt_origi uncond_3cam_384_1e-4_select_yrc_mot_dit/vggt_origin/dataset_stats.json  
# vggt-omega hanging_mug only vggt_attn mot_dit_vggt_omega_oneTask
CKPT=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_delta_oneTask/2026-07-14_15-59-56/checkpoints/weights/mot_dit_vggt_omega_perceiver_delta.pt
DATASET_STATS=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_delta_oneTask/2026-07-14_15-59-56/dataset_stats.json

for TASK in $TASKS; do
    echo "Running task: $TASK"
    python experiments/robotwin/run_robotwin_manager_yrc.py \
        task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_delta_oneTask \
        ckpt=$CKPT \
        EVALUATION.task_name=$TASK \
        EVALUATION.dataset_stats_path=$DATASET_STATS \
        EVALUATION.policy_name=fastwam_policy_yrc
    echo "Finished task: $TASK"
    echo "========================================"
done

echo "All tasks completed!"
