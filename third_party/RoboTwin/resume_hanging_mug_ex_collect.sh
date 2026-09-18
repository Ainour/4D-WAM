#!/bin/bash
# Resume hanging_mug_ex replay collection: fill missing randomized + collect clean.
#
# Usage:
#   bash resume_hanging_mug_ex_collect.sh [gpu_id]

set -euo pipefail

GPU_ID="${1:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONDA_ROOT="${CONDA_ROOT:-/mnt/data/nas/yangrc/miniconda}"
# shellcheck source=/dev/null
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
export PATH="${CONDA_ROOT}/bin:${PATH}"

OUT_BASE="/mnt/data/nas/yangrc/data/robotwin/hanging_mug_ex_replay"
LOG_FILE="${OUT_BASE}/resume_collect.log"
RAND_DATA="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_randomized/data"
CLEAN_DATA="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_clean/data"

mkdir -p "${OUT_BASE}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo ""
echo "========== $(date) :: hanging_mug_ex resume collect start =========="
echo "GPU=${GPU_ID}"

count_hdf5() {
  local d="$1"
  ls "${d}"/episode*.hdf5 2>/dev/null | wc -l
}

echo "Before: randomized=$(count_hdf5 "${RAND_DATA}") / 500, clean=$(count_hdf5 "${CLEAN_DATA}") / 50"

echo ""
echo "--- Phase A: resume randomized (skip existing hdf5) ---"
bash collect_hanging_mug_ex.sh hanging_mug_ex_replay_randomized "${GPU_ID}"
echo "After randomized: $(count_hdf5 "${RAND_DATA}") / 500"

echo ""
echo "--- Phase B: collect clean ---"
bash collect_hanging_mug_ex.sh hanging_mug_ex_replay_clean "${GPU_ID}"
echo "After clean: $(count_hdf5 "${CLEAN_DATA}") / 50"

echo ""
echo "--- Phase C: merge into replay_merged ---"
MERGED="${OUT_BASE}/hanging_mug_ex/replay_merged"
mkdir -p "${MERGED}/data" "${MERGED}/video"
RAND_VIDEO="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_randomized/video"
CLEAN_VIDEO="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_clean/video"

rm -f "${MERGED}/data"/episode*.hdf5 "${MERGED}/video"/episode*.mp4 2>/dev/null || true

for f in "${RAND_DATA}"/episode*.hdf5; do
  [[ -f "$f" ]] && cp "$f" "${MERGED}/data/"
done
for f in "${RAND_VIDEO}"/episode*.mp4; do
  [[ -f "$f" ]] && cp "$f" "${MERGED}/video/"
done
for ((i=0; i<50; i++)); do
  src_h5="${CLEAN_DATA}/episode${i}.hdf5"
  src_mp4="${CLEAN_VIDEO}/episode${i}.mp4"
  dst_idx=$((500 + i))
  [[ -f "${src_h5}" ]] && cp "${src_h5}" "${MERGED}/data/episode${dst_idx}.hdf5"
  [[ -f "${src_mp4}" ]] && cp "${src_mp4}" "${MERGED}/video/episode${dst_idx}.mp4"
done

merged_count=$(count_hdf5 "${MERGED}/data")
echo "Merged ${merged_count} HDF5 episodes -> ${MERGED}/data/"
echo "========== $(date) :: hanging_mug_ex resume collect done =========="
echo "Final: randomized=$(count_hdf5 "${RAND_DATA}") / 500, clean=$(count_hdf5 "${CLEAN_DATA}") / 50, merged=${merged_count}"
