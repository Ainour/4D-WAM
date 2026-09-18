#!/usr/bin/env bash
# Sequentially train oneTask on each robotwin-select dataset (excluding hanging_mug).
#
# Usage:
#   bash scripts/train_zero1_yrc_oneTask_per_dataset.sh 8
#   bash scripts/train_zero1_yrc_oneTask_per_dataset.sh 8 \
#       robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_oneTask
#   bash scripts/train_zero1_yrc_oneTask_per_dataset.sh 8 <task> [extra hydra overrides...]
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train_zero1_yrc_oneTask_per_dataset.sh <nproc_per_node> [task] [hydra_overrides...]}"
shift

TASK="${1:-robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_oneTask}"
if [[ "${#}" -gt 0 ]]; then
  shift
fi
EXTRA_ARGS=("$@")

DATASET_ROOT="/mnt/data/oss/data/dataset/robotwin2.0-fastwam-select"
DATASETS=(
  move_stapler_pad
  open_microwave
  place_can_basket
  turn_switch
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

for ds in "${DATASETS[@]}"; do
  ds_path="${DATASET_ROOT}/${ds}"
  if [[ ! -d "${ds_path}" ]]; then
    echo "[skip] dataset not found: ${ds_path}" >&2
    continue
  fi

  run_id="${ds}_$(date +%Y-%m-%d_%H-%M-%S)"
  echo "============================================================"
  echo "[train] task=${TASK} dataset=${ds} run_id=${run_id}"
  echo "============================================================"

  RUN_ID="${run_id}" bash scripts/train_zero1_yrc.sh "${NPROC_PER_NODE}" \
    "task=${TASK}" \
    "data.train.dataset_dirs=[${ds_path}]" \
    "data.val.dataset_dirs=[${ds_path}]" \
    "wandb.name=${TASK}_${ds}" \
    "${EXTRA_ARGS[@]}"
done

echo "[done] finished all datasets: ${DATASETS[*]}"
