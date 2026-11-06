#!/usr/bin/env bash
# Train FastWAM on RoboDojo (all 35 tasks, 3 cameras, 14-DoF joint state/action).
#
# Prerequisites (already produced by the data prep pipeline):
#   /mnt/data/oss/data/dataset/robodojo-lerobot-tasks/<task>/   LeRobot v2.1
#   /mnt/data/oss/data/dataset/robodojo-lerobot-tasks/dataset_stats.json
#   /mnt/data/oss/data/dataset/text_embeds_cache/robodojo_all/
#
# Usage:
#   bash scripts/train_robodojo.sh 8
#   bash scripts/train_robodojo.sh 8 data=robodojo_precision num_epochs=10
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train_robodojo.sh <nproc_per_node> [hydra_overrides...]}"
shift
EXTRA_ARGS=("$@")

TASK_BASENAME="robodojo_uncond_3cam_384_1e-4"
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/data/oss/data/ckpt/fastwam/${TASK_BASENAME}/${RUN_ID}}"

echo "[robodojo] nproc=${NPROC_PER_NODE} output_dir=${OUTPUT_DIR}"

accelerate launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes "${NPROC_PER_NODE}" \
  scripts/yrc_train.py \
  "task=robodojo_uncond_3cam_384_1e-4" \
  "output_dir=${OUTPUT_DIR}" \
  "wandb.name=${TASK_BASENAME}" \
  "${EXTRA_ARGS[@]}"
