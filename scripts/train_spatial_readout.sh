#!/usr/bin/env bash
# Two independent experiments; no implicit warm-start and no baseline edits.
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: bash $0 <soft_video_prior|spatial_query> <num_gpus> [Hydra overrides...]" >&2
  exit 2
fi
readout_mode="$1"
readout_gpus="$2"
shift 2
case "$readout_mode" in
  soft_video_prior|spatial_query) ;;
  *) echo "Unknown readout mode: $readout_mode" >&2; exit 2 ;;
esac
if [[ ! "$readout_gpus" =~ ^[1-9][0-9]*$ ]]; then
  echo "num_gpus must be a positive integer" >&2
  exit 2
fi
readout_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$readout_script_dir/.."
exec bash scripts/train_zero1_yrc.sh "$readout_gpus" \
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_${readout_mode}" "$@"
