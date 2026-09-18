#!/bin/bash
# Prepare seed.txt + _traj_data symlinks for replay from original RoboTwin raw data.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_BASE="/mnt/data/oss/data/dataset/robotwin2.0/dataset/hanging_mug"
OUT_BASE="/mnt/data/nas/yangrc/data/robotwin/hanging_mug_ex_replay/hanging_mug_ex"

SRC_RAND="${RAW_BASE}/aloha-agilex_randomized_500"
SRC_CLEAN="${RAW_BASE}/aloha-agilex_clean_50"

DST_RAND="${OUT_BASE}/hanging_mug_ex_replay_randomized"
DST_CLEAN="${OUT_BASE}/hanging_mug_ex_replay_clean"
DST_MERGED="${OUT_BASE}/replay_merged"

prepare_split() {
    local src_dir="$1"
    local dst_dir="$2"
    local num_episodes="$3"

    echo "Preparing ${dst_dir} (${num_episodes} episodes) from ${src_dir}"

    mkdir -p "${dst_dir}/_traj_data"

    if [[ ! -f "${src_dir}/seed.txt" ]]; then
        echo "ERROR: missing ${src_dir}/seed.txt"
        exit 1
    fi
    cp "${src_dir}/seed.txt" "${dst_dir}/seed.txt"

    if [[ -f "${src_dir}/scene_info.json" ]]; then
        cp "${src_dir}/scene_info.json" "${dst_dir}/scene_info.json"
    else
        echo "{}" > "${dst_dir}/scene_info.json"
    fi

    for ((i=0; i<num_episodes; i++)); do
        src_pkl="${src_dir}/_traj_data/episode${i}.pkl"
        dst_pkl="${dst_dir}/_traj_data/episode${i}.pkl"
        if [[ ! -f "${src_pkl}" ]]; then
            echo "ERROR: missing ${src_pkl}"
            exit 1
        fi
        ln -sf "${src_pkl}" "${dst_pkl}" 2>/dev/null || cp "${src_pkl}" "${dst_pkl}"
    done

    seed_count=$(wc -w < "${dst_dir}/seed.txt")
    traj_count=$(ls "${dst_dir}/_traj_data"/episode*.pkl | wc -l)
    echo "  seeds=${seed_count}, traj_files=${traj_count}"
}

echo "=== Prepare hanging_mug replay trajectories ==="
prepare_split "${SRC_RAND}" "${DST_RAND}" 500
prepare_split "${SRC_CLEAN}" "${DST_CLEAN}" 50

mkdir -p "${DST_MERGED}/data" "${DST_MERGED}/video"
echo "Merged output dir: ${DST_MERGED}"
echo "Done."
