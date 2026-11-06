#!/usr/bin/env bash
# Isolated training runs; activate the project environment before calling.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 <preserve|grid_control|fixed_half|layer> [gpus=8] [seed=43] [Hydra overrides...]" >&2
  exit 2
fi
alpha_mode="$1"
alpha_gpus="${2:-8}"
alpha_seed="${3:-43}"
shift "$(( $# < 3 ? $# : 3 ))"
if [[ ! "$alpha_gpus" =~ ^[1-9][0-9]*$ || ! "$alpha_seed" =~ ^[0-9]+$ ]]; then
  echo "GPU count must be positive and seed nonnegative" >&2
  exit 2
fi
alpha_prefix=robotwin_uncond_3cam_384_1e-4_select_yrc_
case "$alpha_mode" in
  preserve) alpha_task="${alpha_prefix}mot_dit_perceiver_future_as_copy_grid_all_preserve_mass" ;;
  grid_control) alpha_task="${alpha_prefix}mot_dit_perceiver_future_anticollapse_grid_pool" ;;
  fixed_half) alpha_task="${alpha_prefix}as_copy_fixed_alpha_half" ;;
  layer) alpha_task="${alpha_prefix}as_copy_layer_alpha" ;;
  *) echo "Unknown mode: $alpha_mode" >&2; exit 2 ;;
esac
alpha_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$alpha_root"
alpha_command=(bash scripts/train_zero1_yrc.sh "$alpha_gpus"
  "task=$alpha_task" "seed=$alpha_seed" "data=robotwin_select_yrc"
  "data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  "wandb.mode=offline" "$@")
printf '%q ' "${alpha_command[@]}"
printf '\n'
if [[ "${PRESERVE_ALPHA_DRY_RUN:-0}" != 1 ]]; then
  exec "${alpha_command[@]}"
fi
