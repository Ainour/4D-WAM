#!/bin/bash
# Collect 200 clean episodes for the 5 select tasks.
# Records seeds under each task dir (seed.txt) and a shared manifest for expansion.
#
# Usage:
#   bash batch_collect_clean200_select5.sh [gpu_id]
#
# Resume:
#   Re-run the same command. collect_data.py resumes from seed.txt / existing hdf5.
# Expand later (e.g. to 400):
#   1) bump episode_num in task_config/demo_clean_200.yml
#   2) re-run; new seeds start from max(seed.txt)+1 (no duplicates)

set -euo pipefail

GPU_ID="${1:-0}"
TASK_CONFIG="demo_clean_200"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONDA_ENV="${ROBOTWIN_CONDA_ENV:-fastwam-eval-robotwin-new}"
CONDA_ROOT="${CONDA_ROOT:-/mnt/data/nas/yangrc/miniconda}"
LOCAL_ROOT="/root/data/robotwin2.0-clean200"
OSS_ROOT="/mnt/data/oss/data/dataset/robotwin2.0-clean200"
NAS_ROOT="/mnt/data/nas/yangrc/data/robotwin/clean200"
LOG_DIR="${NAS_ROOT}/_batch_logs"
MANIFEST="${NAS_ROOT}/seed_manifest.jsonl"

# hanging_mug last: often slower, and may overlap with eval on same GPU.
TASKS=(
  turn_switch
  move_stapler_pad
  open_microwave
  place_can_basket
  hanging_mug
)

mkdir -p "${LOCAL_ROOT}" "${OSS_ROOT}" "${NAS_ROOT}" "${LOG_DIR}"
MASTER_LOG="${LOG_DIR}/batch_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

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
export TOKENIZERS_PARALLELISM=false

sync_task() {
  local task="$1"
  local src="${LOCAL_ROOT}/${task}/${TASK_CONFIG}"
  local dst_oss="${OSS_ROOT}/${task}/${TASK_CONFIG}"
  local dst_nas="${NAS_ROOT}/${task}/${TASK_CONFIG}"
  mkdir -p "${dst_oss}" "${dst_nas}"

  # Always sync seeds + scene info first (small, critical for expansion).
  for f in seed.txt scene_info.json; do
    if [[ -f "${src}/${f}" ]]; then
      cp -f "${src}/${f}" "${dst_oss}/${f}"
      cp -f "${src}/${f}" "${dst_nas}/${f}"
    fi
  done

  # Sync collected data/videos/instructions (best-effort if partial).
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --partial "${src}/" "${dst_oss}/" || true
    rsync -a --partial --include='seed.txt' --include='scene_info.json' \
      --include='_traj_data/***' --include='_traj_data' \
      --exclude='*' "${src}/" "${dst_nas}/" || true
  else
    cp -a "${src}/." "${dst_oss}/" 2>/dev/null || true
  fi

  local n_seeds=0
  local max_seed=-1
  if [[ -f "${src}/seed.txt" ]]; then
    n_seeds=$(wc -w < "${src}/seed.txt")
    max_seed=$(tr ' ' '\n' < "${src}/seed.txt" | awk 'NF{print}' | sort -n | tail -1)
  fi
  local n_hdf5
  n_hdf5=$(ls "${src}/data"/episode*.hdf5 2>/dev/null | wc -l || true)
  local next_seed=$((max_seed + 1))
  printf '{"ts":"%s","task":"%s","config":"%s","n_seeds":%s,"n_hdf5":%s,"max_seed":%s,"next_seed":%s,"seed_file":"%s"}\n' \
    "$(date -Iseconds)" "${task}" "${TASK_CONFIG}" "${n_seeds}" "${n_hdf5}" "${max_seed}" "${next_seed}" \
    "${dst_nas}/seed.txt" | tee -a "${MANIFEST}"
}

echo "========== $(date) :: clean200 select5 start gpu=${GPU_ID} =========="
echo "local: ${LOCAL_ROOT}"
echo "oss:   ${OSS_ROOT}"
echo "nas:   ${NAS_ROOT} (seed backup + manifest)"
echo "tasks: ${TASKS[*]}"

ok=0
fail=0
skip=0
for task in "${TASKS[@]}"; do
  out="${LOCAL_ROOT}/${task}/${TASK_CONFIG}"
  mkdir -p "${out}"
  n_hdf5=$(ls "${out}/data"/episode*.hdf5 2>/dev/null | wc -l || true)
  n_seeds=0
  [[ -f "${out}/seed.txt" ]] && n_seeds=$(wc -w < "${out}/seed.txt")

  if [[ "${n_hdf5}" -ge 200 && "${n_seeds}" -ge 200 ]]; then
    echo "[skip] ${task} already ${n_hdf5}/200 hdf5, ${n_seeds}/200 seeds"
    sync_task "${task}"
    skip=$((skip + 1))
    continue
  fi

  echo ""
  echo "========== $(date) :: START ${task} (hdf5=${n_hdf5}/200 seeds=${n_seeds}/200) =========="
  task_log="${LOG_DIR}/${task}_$(date +%Y%m%d_%H%M%S).log"
  set +e
  conda run -n "${CONDA_ENV}" --no-capture-output \
    python script/collect_data.py "${task}" "${TASK_CONFIG}" \
    2>&1 | tee -a "${task_log}"
  rc=${PIPESTATUS[0]}
  set -e

  rm -rf "${out}/.cache" 2>/dev/null || true
  sync_task "${task}"

  n_hdf5=$(ls "${out}/data"/episode*.hdf5 2>/dev/null | wc -l || true)
  n_seeds=0
  [[ -f "${out}/seed.txt" ]] && n_seeds=$(wc -w < "${out}/seed.txt")
  if [[ "${rc}" -eq 0 && "${n_hdf5}" -ge 200 && "${n_seeds}" -ge 200 ]]; then
    echo "========== $(date) :: OK ${task} hdf5=${n_hdf5} seeds=${n_seeds} =========="
    ok=$((ok + 1))
  else
    echo "========== $(date) :: FAIL/INCOMPLETE ${task} rc=${rc} hdf5=${n_hdf5} seeds=${n_seeds} =========="
    fail=$((fail + 1))
  fi
done

echo ""
echo "========== $(date) :: batch done ok=${ok} skip=${skip} fail=${fail} =========="
echo "master log: ${MASTER_LOG}"
echo "seed manifest: ${MANIFEST}"
echo "To expand later: raise episode_num in task_config/${TASK_CONFIG}.yml and re-run this script."
