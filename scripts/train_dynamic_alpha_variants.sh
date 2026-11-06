#!/usr/bin/env bash
# Activate fastwam-vggt-omega before launching one independent job.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 <headwise|aware|bounded> [gpus=8] [seed=43] [Hydra overrides...]" >&2
  exit 2
fi
dynamic_variant="$1"
dynamic_gpus="${2:-8}"
dynamic_seed="${3:-43}"
shift "$(( $# < 3 ? $# : 3 ))"
case "$dynamic_variant" in
  headwise|aware|bounded) ;;
  *) echo "Unknown variant: $dynamic_variant" >&2; exit 2 ;;
esac
if [[ ! "$dynamic_gpus" =~ ^[1-9][0-9]*$ || ! "$dynamic_seed" =~ ^[0-9]+$ ]]; then
  echo "GPU count must be positive and seed nonnegative" >&2
  exit 2
fi
dynamic_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$dynamic_root"
dynamic_command=(bash scripts/train_zero1_yrc.sh "$dynamic_gpus"
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_alpha_${dynamic_variant}"
  "seed=$dynamic_seed" "data=robotwin_select_yrc"
  "data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  "wandb.mode=offline" "$@")
printf '%q ' "${dynamic_command[@]}"
printf '\n'
if [[ "${DYNAMIC_ALPHA_DRY_RUN:-0}" != 1 ]]; then
  exec "${dynamic_command[@]}"
fi
