#!/usr/bin/env bash
set -euo pipefail
decision_mode="${1:-strategy}"
decision_gpus="${2:-8}"
decision_seed="${3:-42}"
shift "$(( $# < 3 ? $# : 3 ))"
if [[ ! "$decision_mode" =~ ^(position|strategy|counterfactual)$ || ! "$decision_gpus" =~ ^[1-9][0-9]*$ || ! "$decision_seed" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash $0 [position|strategy|counterfactual] [gpus=8] [seed=42] [Hydra overrides...]" >&2
  exit 2
fi
decision_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$decision_root"
decision_command=(bash scripts/train_zero1_yrc.sh "$decision_gpus"
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_${decision_mode}"
  "seed=$decision_seed" "wandb.mode=offline" "$@")
printf '%q ' "${decision_command[@]}"
printf '\n'
if [[ "${SPATIAL_DECISION_DRY_RUN:-0}" != 1 ]]; then
  exec "${decision_command[@]}"
fi
