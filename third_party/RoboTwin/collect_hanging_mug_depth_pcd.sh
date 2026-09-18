#!/bin/bash
# Collect hanging_mug with depth + pointcloud via trajectory replay.
#
# Usage:
#   bash collect_hanging_mug_depth_pcd.sh [task_config] [gpu_id]
# Example:
#   bash collect_hanging_mug_depth_pcd.sh hanging_mug_depth_pcd_test 0
#   bash collect_hanging_mug_depth_pcd.sh hanging_mug_depth_pcd_clean 0

set -euo pipefail

TASK_NAME="hanging_mug"
TASK_CONFIG="${1:-hanging_mug_depth_pcd_test}"
GPU_ID="${2:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONDA_ENV="${ROBOTWIN_CONDA_ENV:-fastwam-eval-robotwin-new}"
CONDA_ROOT="${CONDA_ROOT:-/mnt/data/nas/yangrc/miniconda}"

if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
fi

if [[ -f script/.update_path.sh ]]; then
    ./script/.update_path.sh > /dev/null 2>&1 || true
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONWARNINGS="ignore::UserWarning"
export PATH="${CONDA_ROOT}/envs/${CONDA_ENV}/bin:${PATH}"

OUT_DIR="/mnt/data/nas/yangrc/data/robotwin/hanging_mug_depth_pcd/${TASK_NAME}/${TASK_CONFIG}"
mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/collect.log"

echo "=== hanging_mug depth+pcd collect ==="
echo "  config:    ${TASK_CONFIG}"
echo "  conda env: ${CONDA_ENV}"
echo "  gpu:       ${GPU_ID}"
echo "  output:    ${OUT_DIR}"
echo "  log:       ${LOG_FILE}"
echo "===================================="

bash script/prepare_hanging_mug_depth_pcd.sh

conda run -n "${CONDA_ENV}" --no-capture-output \
    python script/collect_data.py "${TASK_NAME}" "${TASK_CONFIG}" \
    2>&1 | tee -a "${LOG_FILE}"

rm -rf "data/${TASK_NAME}/${TASK_CONFIG}/.cache" 2>/dev/null || true

echo "Done. HDF5: ${OUT_DIR}/data/"
ls "${OUT_DIR}/data"/episode*.hdf5 2>/dev/null | wc -l
