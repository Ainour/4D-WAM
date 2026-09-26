#!/usr/bin/env bash
# Pretrain SpatialPerceiverVAE (reconstruct frozen VGGT tokens), then load
# checkpoints/weights/spatial_perceiver_*.pt into FastWAMFuture via
# model.spatial_perceiver_pretrained_path=...
#
# Usage:
#   bash scripts/train_perceiver_vae.sh 1
#   bash scripts/train_perceiver_vae.sh 4 model.spatial_perceiver_num_latents=128
#
# Datasets (Hydra data config):
#   mix5 (default in task yaml):     data=robotwin_select_yrc
#                                    # same 5 tasks: also data=robotwin_yrc_select_5
#   mix_lowest16:                    data=robotwin_yrc_lowest16
#
# Continue from a previous run (new output_dir, load weights):
#   bash scripts/train_perceiver_vae.sh 1 \
#     data=robotwin_yrc_lowest16 \
#     resume=/path/to/perceiver_vae_final.pt \
#     num_epochs=5
# Optional step budget (otherwise num_epochs * steps_per_epoch):
#   bash scripts/train_perceiver_vae.sh 1 max_steps=50000
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train_perceiver_vae.sh <nproc_per_node> [hydra_overrides...]}"
shift
EXTRA_ARGS=("$@")

TASK_BASENAME="robotwin_perceiver_vae"
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/data/oss/data/ckpt/fastwam/${TASK_BASENAME}/${RUN_ID}}"

echo "[perceiver_vae] nproc=${NPROC_PER_NODE} output_dir=${OUTPUT_DIR}"

accelerate launch \
  --num_processes "${NPROC_PER_NODE}" \
  --mixed_precision bf16 \
  scripts/yrc_train_perceiver_vae.py \
  "task=robotwin_perceiver_vae" \
  "output_dir=${OUTPUT_DIR}" \
  "wandb.name=${TASK_BASENAME}" \
  "${EXTRA_ARGS[@]}"
