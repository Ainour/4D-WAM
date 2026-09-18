#!/bin/bash
# Evaluate libero vggt-omega perceiver checkpoint.
# Workers use conda env: fastwam-eval-vggt
# (via experiments/libero/run_libero_parallel_test_vggt_omega.sh)
#
# Usage:
#   bash run_eval_libero_yrc_mot_dit_perceiver.sh
#   NUM_GPUS=4 bash run_eval_libero_yrc_mot_dit_perceiver.sh

set -euo pipefail

export DIFFSYNTH_MODEL_BASE_PATH="/mnt/data/nas/yangrc/project/FastWAM/checkpoints"

TASK_CFG="libero_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
RUN_DIR="/mnt/data/oss/data/ckpt/fastwam/${TASK_CFG}/2026-07-20_03-58-51"
CKPT="${RUN_DIR}/checkpoints/weights/step_086790.pt"
DATASET_STATS="${RUN_DIR}/dataset_stats.json"
NUM_GPUS="${NUM_GPUS:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "Running libero eval"
echo "  task:  ${TASK_CFG}"
echo "  ckpt:  ${CKPT}"
echo "  stats: ${DATASET_STATS}"
echo "  gpus:  ${NUM_GPUS}"

python experiments/libero/run_libero_manager_vggt_omega.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    EVALUATION.dataset_stats_path="${DATASET_STATS}" \
    MULTIRUN.num_gpus="${NUM_GPUS}"

echo "All tasks completed!"
