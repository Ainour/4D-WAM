#!/usr/bin/env bash
# Activate the FastWAM training environment before running.
set -euo pipefail
perceiver_gpus="${1:-8}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ ! "$perceiver_gpus" =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU count must be a positive integer" >&2
  exit 2
fi
perceiver_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$perceiver_root"
exec bash scripts/train_zero1_yrc.sh "$perceiver_gpus" \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha_perceiver "$@"
