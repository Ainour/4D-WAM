#!/usr/bin/env bash
# Usage: bash scripts/train_image_spatial_variant.sh <nproc> <variant> [overrides...]
# Variants: prediction_level | common_private | disagreement | relations | cross_prediction
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
NPROC="${1:?Missing nproc}"
VARIANT="${2:?Missing variant}"
shift 2
case "${VARIANT}" in
  prediction_level) TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_prediction_level_fusion" ;;
  common_private) TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_common_private" ;;
  disagreement) TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_disagreement_refinement" ;;
  relations) TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_relations" ;;
  cross_prediction) TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction" ;;
  *) echo "Unknown variant: ${VARIANT}" >&2; exit 2 ;;
esac
exec bash scripts/train_zero1_yrc.sh "${NPROC}" task="${TASK}" "$@"
