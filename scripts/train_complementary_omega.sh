#!/usr/bin/env bash
# Train the isolated complementary video/raw-Omega variant.
# Usage:
#   bash scripts/train_complementary_omega.sh 8
#   bash scripts/train_complementary_omega.sh 8 model.complementary_modality_dropout=0.2
#   bash scripts/train_complementary_omega.sh 8 resume=/path/to/checkpoint.pt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
NPROC="${1:?Usage: bash scripts/train_complementary_omega.sh <nproc> [hydra_overrides...]}"
shift
exec bash scripts/train_zero1_yrc.sh "${NPROC}" \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega \
  "$@"
