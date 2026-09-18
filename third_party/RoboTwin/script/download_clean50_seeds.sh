#!/bin/bash
# Download + extract seed/_traj_data for RoboTwin clean_50 tasks needed for depth+pcd replay.
#
# Usage:
#   bash script/download_clean50_seeds.sh [task1 task2 ...]
#   bash script/download_clean50_seeds.sh          # all 50 clean tasks

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_ROOT="/mnt/data/oss/data/dataset/robotwin2.0/dataset"
SELECT_ROOT="/mnt/data/oss/data/dataset/robotwin2.0_select/dataset"
CLEAN_LIST="/mnt/data/oss/data/dataset/robotwin2.0-fastwam-task-clean"
HF_REPO="TianxingChen/RoboTwin2.0"
CONDA_PY="${CONDA_PY:-/mnt/data/nas/yangrc/miniconda/envs/fastwam-eval-robotwin-new/bin/python}"
export HF_HUB_DISABLE_XET=1

has_seeds() {
  local d="$1"
  [[ -f "${d}/seed.txt" && -d "${d}/_traj_data" ]] || return 1
  local n
  n=$(ls "${d}/_traj_data"/episode*.pkl 2>/dev/null | wc -l)
  [[ "${n}" -ge 50 ]]
}

find_raw() {
  local task="$1"
  for root in "${RAW_ROOT}" "${SELECT_ROOT}"; do
    local d="${root}/${task}/aloha-agilex_clean_50"
    if has_seeds "${d}"; then
      echo "${d}"
      return 0
    fi
  done
  return 1
}

download_and_extract() {
  local task="$1"
  local dest_parent="${RAW_ROOT}/${task}"
  local dest="${dest_parent}/aloha-agilex_clean_50"
  local zip_path="${dest_parent}/aloha-agilex_clean_50.zip"

  mkdir -p "${dest_parent}"
  echo "[download] ${task}"
  "${CONDA_PY}" - <<PY
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="${HF_REPO}",
    repo_type="dataset",
    filename="dataset/${task}/aloha-agilex_clean_50.zip",
    local_dir="${RAW_ROOT%/dataset}",
    local_dir_use_symlinks=False,
)
print("downloaded")
PY

  # zip extracts to aloha-agilex_clean_50/ under dest_parent
  echo "[extract seeds+traj] ${task}"
  rm -rf "${dest}"
  mkdir -p "${dest}"
  # Only extract what replay needs (skip bulky hdf5/video)
  unzip -qo "${zip_path}" \
    "aloha-agilex_clean_50/seed.txt" \
    "aloha-agilex_clean_50/scene_info.json" \
    "aloha-agilex_clean_50/_traj_data/*" \
    -d "${dest_parent}"
  # keep zip for resume; optional: rm zip to save space
  if has_seeds "${dest}"; then
    echo "[ok] ${task} seeds=$(wc -w < "${dest}/seed.txt") traj=$(ls "${dest}/_traj_data"/episode*.pkl | wc -l)"
  else
    echo "[FAIL] ${task} incomplete after extract" >&2
    return 1
  fi
}

if [[ "$#" -gt 0 ]]; then
  TASKS=("$@")
else
  mapfile -t TASKS < <(ls "${CLEAN_LIST}")
fi

ok=0
skip=0
fail=0
for task in "${TASKS[@]}"; do
  if find_raw "${task}" >/dev/null; then
    echo "[skip] ${task} already has seeds at $(find_raw "${task}")"
    skip=$((skip + 1))
    continue
  fi
  if download_and_extract "${task}"; then
    ok=$((ok + 1))
  else
    fail=$((fail + 1))
  fi
done

echo "=== download done: new=${ok} skip=${skip} fail=${fail} ==="
