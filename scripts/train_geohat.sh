#!/usr/bin/env bash
# Train FastWAM + GeoHAT gated geometry→video fusion (anticollapse base).
# Usage:
#   bash scripts/train_geohat.sh 8
#   bash scripts/train_geohat.sh 8 model.spatial_perceiver_num_latents=128
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
NPROC="${1:?Usage: bash scripts/train_geohat.sh <nproc> [hydra_overrides...]}"
shift
exec bash scripts/train_zero1_yrc.sh "${NPROC}" \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_geohat \
  "$@"
