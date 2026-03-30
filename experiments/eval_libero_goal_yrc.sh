#!/usr/bin/bash

gpu=${1:-0}

config_file=configs/ltx_model/libero/action_model_libero_yrc.yaml

output_dir=evaluation_results/libero_all_video_2.1

ckpt_path_goal=/mnt/data/nas/yangrc/project/Genie-Envisioner/ckpts/all_fast/2026_01_30_16_23_00/step_110000/diffusion_pytorch_model.safetensors

EGL_DEVICE_ID=$gpu python  experiments/eval_libero_yrc.py \
    --config_file $config_file \
    --output_dir  $output_dir \
    --ckpt_path $ckpt_path_goal \
    --exec_step 8 \
    --task_suite_name  libero_goal \
    --device $gpu \
    --num_trails_per_task 50 \
    --threshold 20