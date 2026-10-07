#!/usr/bin/env bash
# Train one of the five isolated image/spatial complementarity variants.
#
# Usage:
#   bash run_train_image_spatial_variant_mix5.sh prediction_level
#   bash run_train_image_spatial_variant_mix5.sh common_private
#   bash run_train_image_spatial_variant_mix5.sh disagreement
#   bash run_train_image_spatial_variant_mix5.sh relations
#   bash run_train_image_spatial_variant_mix5.sh cross_prediction
#
# Optional environment variables:
#   NPROC=8
#   RESUME=/path/to/checkpoint.pt
#   LOG_DIR=/path/to/log/directory
#
# Extra arguments are passed to Hydra and override the defaults below:
#   bash run_train_image_spatial_variant_mix5.sh relations learning_rate=5e-5

set -eo pipefail

CONDA_SH=/mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
PROJECT_ROOT=/mnt/data/nas/yangrc/project/FastWAM
DEFAULT_RESUME=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-08_14-56-47/checkpoints/weights/step_118005.pt

source "${CONDA_SH}"
conda activate fastwam-vggt-omega
cd "${PROJECT_ROOT}"

set -u

VARIANT="${1:?Usage: bash run_train_image_spatial_variant_mix5.sh <prediction_level|common_private|disagreement|relations|cross_prediction> [hydra_overrides...]}"
shift

case "${VARIANT}" in
  prediction_level)
    TASK=robotwin_uncond_3cam_384_1e-4_select_yrc_prediction_level_fusion
    ;;
  common_private)
    TASK=robotwin_uncond_3cam_384_1e-4_select_yrc_common_private
    ;;
  disagreement)
    TASK=robotwin_uncond_3cam_384_1e-4_select_yrc_disagreement_refinement
    ;;
  relations)
    TASK=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_relations
    ;;
  cross_prediction)
    TASK=robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction
    ;;
  *)
    echo "Unknown variant: ${VARIANT}" >&2
    exit 2
    ;;
esac

NPROC="${NPROC:-8}"
RESUME="${RESUME:-${DEFAULT_RESUME}}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}}"
LOG_FILE="${LOG_DIR}/fastwam_image_spatial_${VARIANT}_mix5_t.log"

echo "variant=${VARIANT}"
echo "task=${TASK}"
echo "nproc=${NPROC}"
echo "resume=${RESUME}"
echo "log=${LOG_FILE}"

exec bash scripts/train_zero1_yrc.sh "${NPROC}" \
  task="${TASK}" \
  data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  model.spatial_perceiver_num_latents=128 \
  resume="${RESUME}" \
  wandb.mode=offline \
  "$@" \
  > "${LOG_FILE}" 2>&1
