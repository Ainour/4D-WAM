#!/usr/bin/env bash
set -euo pipefail
vs_moe_mode="${1:-attention}"
vs_moe_gpus="${2:-8}"
vs_moe_seed="${3:-42}"
shift "$(( $# < 3 ? $# : 3 ))"
if [[ ! "$vs_moe_mode" =~ ^(pixel|attention)$ || ! "$vs_moe_gpus" =~ ^[1-9][0-9]*$ || ! "$vs_moe_seed" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash $0 [pixel|attention] [gpus=8] [seed=42] [Hydra overrides...]" >&2
  exit 2
fi
vs_moe_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$vs_moe_root"
vs_moe_command=(bash scripts/train_zero1_yrc.sh "$vs_moe_gpus"
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_vs_${vs_moe_mode}_moe"
  "seed=$vs_moe_seed" "data=robotwin_select_yrc" "wandb.mode=offline"
  "data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  "$@")
printf '%q ' "${vs_moe_command[@]}"
printf '\n'
if [[ "${VS_MOE_DRY_RUN:-0}" != 1 ]]; then
  exec "${vs_moe_command[@]}"
fi
