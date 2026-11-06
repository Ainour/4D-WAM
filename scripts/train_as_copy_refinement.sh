#!/usr/bin/env bash
# One independent experiment per launch; activate fastwam-vggt-omega first.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 <spatial_rescore|local_transport> [gpus=8] [seed=42] [Hydra overrides...]" >&2
  exit 2
fi
refinement_variant="$1"
refinement_gpus="${2:-8}"
refinement_seed="${3:-42}"
shift "$(( $# < 3 ? $# : 3 ))"
case "$refinement_variant" in
  spatial_rescore|local_transport) ;;
  *) echo "Unknown refinement: $refinement_variant" >&2; exit 2 ;;
esac
if [[ ! "$refinement_gpus" =~ ^[1-9][0-9]*$ || ! "$refinement_seed" =~ ^[0-9]+$ ]]; then
  echo "GPU count must be positive and seed nonnegative" >&2
  exit 2
fi
refinement_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$refinement_root"
refinement_command=(bash scripts/train_zero1_yrc.sh "$refinement_gpus"
  "task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_${refinement_variant}"
  "seed=$refinement_seed" "data=robotwin_select_yrc"
  "data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test"
  "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  "wandb.mode=offline" "$@")
printf '%q ' "${refinement_command[@]}"
printf '\n'
if [[ "${AS_REFINEMENT_DRY_RUN:-0}" != 1 ]]; then
  exec "${refinement_command[@]}"
fi
