#!/bin/bash
# Collect hanging_mug_ex dataset (RGB + depth + object poses + pointcloud)
#
# Usage:
#   bash collect_hanging_mug_ex.sh [task_config] [gpu_id]
# Example:
#   bash collect_hanging_mug_ex.sh hanging_mug_ex 0
#   bash collect_hanging_mug_ex.sh hanging_mug_ex_test 0   # smoke test (1 episode)

set -euo pipefail

TASK_NAME="hanging_mug_ex"
TASK_CONFIG="${1:-hanging_mug_ex}"
GPU_ID="${2:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# RoboTwin sim deps (sapien, curobo) live in this env, not in fastwam training env
CONDA_ENV="${ROBOTWIN_CONDA_ENV:-fastwam-eval-robotwin-new}"
CONDA_ROOT="${CONDA_ROOT:-/mnt/data/nas/yangrc/miniconda}"

if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
fi

if [[ -f script/.update_path.sh ]]; then
    ./script/.update_path.sh > /dev/null 2>&1 || true
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONWARNINGS="ignore::UserWarning"
# Prefer conda ffmpeg on PATH for video writing
export PATH="${CONDA_ROOT}/envs/${CONDA_ENV}/bin:${PATH}"

echo "=== RoboTwin data collection ==="
echo "  task:      ${TASK_NAME} / ${TASK_CONFIG}"
echo "  conda env: ${CONDA_ENV}"
echo "  gpu:       ${GPU_ID}"
echo "  output:    ${SCRIPT_DIR}/data/${TASK_NAME}/${TASK_CONFIG}/"
echo "================================"

conda run -n "${CONDA_ENV}" --no-capture-output \
    python script/collect_data.py "${TASK_NAME}" "${TASK_CONFIG}"

rm -rf "data/${TASK_NAME}/${TASK_CONFIG}/.cache"

echo "Done. HDF5 episodes: data/${TASK_NAME}/${TASK_CONFIG}/data/"
