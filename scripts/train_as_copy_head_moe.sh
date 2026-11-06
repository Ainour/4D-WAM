#!/usr/bin/env bash
# Activate the FastWAM training environment before launching.
set -euo pipefail
head_moe_gpus="${1:-8}"
head_moe_seed="${2:-42}"
shift "$(( $# < 2 ? $# : 2 ))"
if [[ ! "$head_moe_gpus" =~ ^[1-9][0-9]*$ || ! "$head_moe_seed" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash $0 [gpus=8] [seed=42] [Hydra overrides...]" >&2
  exit 2
fi
head_moe_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$head_moe_root"
head_moe_command=(bash scripts/train_zero1_yrc.sh "$head_moe_gpus"
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_head_moe"
  "seed=$head_moe_seed" "data=robotwin_select_yrc" "wandb.mode=offline"
  "data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  "$@")
printf '%q ' "${head_moe_command[@]}"
printf '\n'
if [[ "${AS_HEAD_MOE_DRY_RUN:-0}" != 1 ]]; then
  exec "${head_moe_command[@]}"
fi
