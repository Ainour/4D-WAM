#!/usr/bin/env bash
set -euo pipefail

variant="${1:?Usage: bash scripts/train_spatial_future_anti.sh <wan_init|head_rope> <nproc> [overrides...]}"
nproc="${2:?Specify the number of processes}"
shift 2
case "$variant" in
  wan_init|head_rope) ;;
  *) echo "Expected wan_init or head_rope, got: $variant" >&2; exit 2 ;;
esac
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
exec bash scripts/train_zero1_yrc.sh "$nproc" \
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_${variant}" \
  "$@"
