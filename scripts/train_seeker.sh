#!/usr/bin/env bash
# Train FastWAM + Seeker spatial focus (standalone, no AVA).
# Usage:
#   bash scripts/train_seeker.sh 8
#   bash scripts/train_seeker.sh 8 model.spatial_perceiver_num_latents=128
#   bash scripts/train_seeker.sh 8 resume=/path/to/ckpt.pt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
NPROC="${1:?Usage: bash scripts/train_seeker.sh <nproc> [hydra_overrides...]}"
shift
exec bash scripts/train_zero1_yrc.sh "${NPROC}" \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_seeker \
  "$@"
