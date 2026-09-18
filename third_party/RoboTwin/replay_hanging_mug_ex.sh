#!/bin/bash
# Replay original 550 hanging_mug trajectories and collect depth + object poses.
#
# Usage:
#   bash replay_hanging_mug_ex.sh [gpu_id]

set -euo pipefail

GPU_ID="${1:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OUT_BASE="/mnt/data/nas/yangrc/data/robotwin/hanging_mug_ex_replay"
LOG_FILE="${OUT_BASE}/replay.log"

mkdir -p "${OUT_BASE}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo ""
echo "========== $(date) :: hanging_mug_ex replay start =========="

bash script/prepare_hanging_mug_replay.sh

echo ""
echo "--- Phase A: replay 500 randomized episodes ---"
bash collect_hanging_mug_ex.sh hanging_mug_ex_replay_randomized "${GPU_ID}"

echo ""
echo "--- Phase B: replay 50 clean episodes ---"
bash collect_hanging_mug_ex.sh hanging_mug_ex_replay_clean "${GPU_ID}"

echo ""
echo "--- Phase C: merge episodes 0-549 ---"
RAND_DATA="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_randomized/data"
CLEAN_DATA="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_clean/data"
RAND_VIDEO="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_randomized/video"
CLEAN_VIDEO="${OUT_BASE}/hanging_mug_ex/hanging_mug_ex_replay_clean/video"
MERGED="${OUT_BASE}/hanging_mug_ex/replay_merged"

mkdir -p "${MERGED}/data" "${MERGED}/video"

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
    if [[ -f "${src_h5}" ]]; then
        cp "${src_h5}" "${MERGED}/data/episode${dst_idx}.hdf5"
    fi
    if [[ -f "${src_mp4}" ]]; then
        cp "${src_mp4}" "${MERGED}/video/episode${dst_idx}.mp4"
    fi
done

merged_count=$(ls "${MERGED}/data"/episode*.hdf5 2>/dev/null | wc -l)
echo "Merged ${merged_count} HDF5 episodes -> ${MERGED}/data/"
echo "========== $(date) :: hanging_mug_ex replay done =========="
