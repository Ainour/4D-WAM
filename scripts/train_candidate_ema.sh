#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
NPROC="${1:?Usage: train_candidate_ema.sh <nproc_per_node> [hydra overrides...]}"
shift
cd "${PROJECT_DIR}"
exec bash scripts/train_zero1_yrc.sh "${NPROC}" \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_candidate_ema \
  "$@"
