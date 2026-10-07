#!/usr/bin/env bash
# Train the exact-warm-start, camera-aware raw-Omega sidecar variant.
# Usage:
#   bash scripts/train_complementary_omega_sidecar.sh 8
#   bash scripts/train_complementary_omega_sidecar.sh 8 resume=/path/to/anticollapse.pt
#   bash scripts/train_complementary_omega_sidecar.sh 8 model.sidecar_enable_common=false
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
NPROC="${1:?Usage: bash scripts/train_complementary_omega_sidecar.sh <nproc> [hydra_overrides...]}"
shift
exec bash scripts/train_zero1_yrc.sh "${NPROC}" \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar \
  "$@"
