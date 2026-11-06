#!/usr/bin/env bash
# Train the action->video attention-copy variants without changing old experiments.
#
# Usage:
#   bash scripts/train_as_copy.sh perceiver 8
#   bash scripts/train_as_copy.sh grid 8
#   bash scripts/train_as_copy.sh grid_middle 8
#   bash scripts/train_as_copy.sh both 8
#   bash scripts/train_as_copy.sh perceiver 8 learning_rate=5e-5 resume=/path/to/ckpt.pt
#
# Optional environment variables:
#   RUN_TAG=my_run       suffix used in the log filename (default: UTC timestamp)
#   LOG_DIR=/path        log directory (default: repository root)
#   DRY_RUN=1            print commands without starting training
#
# "both" runs perceiver first and grid second, sequentially, so two 8-GPU jobs do
# not accidentally contend for the same devices.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_SETUP="/mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh"
CONDA_ENV="fastwam-vggt-omega"

usage() {
  cat <<'EOF'
Usage: bash scripts/train_as_copy.sh <perceiver|grid|grid_middle|both> [nproc] [hydra_overrides...]

Examples:
  bash scripts/train_as_copy.sh perceiver 8
  bash scripts/train_as_copy.sh grid 8
  bash scripts/train_as_copy.sh grid_middle 8
  RUN_TAG=copy_ablation bash scripts/train_as_copy.sh both 8
  bash scripts/train_as_copy.sh grid 8 learning_rate=5e-5 resume=/path/to/ckpt.pt
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

VARIANT="$1"
shift

NPROC=8
if [[ $# -gt 0 && "$1" =~ ^[1-9][0-9]*$ ]]; then
  NPROC="$1"
  shift
fi
EXTRA_OVERRIDES=("$@")

case "${VARIANT}" in
  perceiver|grid|grid_middle|both) ;;
  *)
    echo "Unknown variant: ${VARIANT}" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ ! -f "${CONDA_SETUP}" ]]; then
  echo "Conda setup script not found: ${CONDA_SETUP}" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "${CONDA_SETUP}"
conda activate "${CONDA_ENV}"
cd "${ROOT}"

RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}}"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p "${LOG_DIR}"

COMMON_OVERRIDES=(
  "data=robotwin_select_yrc"
  "data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  "model.as_copy_video_grid_hw=[12,10]"
  "model.as_copy_head_grid_hw=[8,10]"
  "model.as_copy_omega_grid_hw=[24,32]"
  "model.as_copy_grid_output_hw=[8,10]"
  "model.as_copy_scale=1.0"
  "wandb.mode=offline"
)

run_variant() {
  local name="$1"
  local task
  local log_file="${LOG_DIR}/fastwam_as_copy_${name}_${RUN_TAG}.log"
  local -a variant_overrides=()

  case "${name}" in
    perceiver)
      task="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_perceiver"
      variant_overrides+=("model.spatial_perceiver_num_latents=128")
      ;;
    grid)
      task="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid"
      variant_overrides+=("model.spatial_perceiver_num_latents=80")
      ;;
    grid_middle)
      task="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_middle"
      variant_overrides+=("model.spatial_perceiver_num_latents=80")
      ;;
    *)
      echo "Internal error: unsupported variant ${name}" >&2
      return 2
      ;;
  esac

  local -a command=(
    bash scripts/train_zero1_yrc.sh "${NPROC}"
    "task=${task}"
    "${COMMON_OVERRIDES[@]}"
    "${variant_overrides[@]}"
    "${EXTRA_OVERRIDES[@]}"
  )

  printf 'Variant: %s\nLog: %s\nCommand:' "${name}" "${log_file}"
  printf ' %q' "${command[@]}"
  printf '\n'

  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi

  "${command[@]}" >"${log_file}" 2>&1
}

if [[ "${VARIANT}" == "both" ]]; then
  run_variant perceiver
  run_variant grid
else
  run_variant "${VARIANT}"
fi
