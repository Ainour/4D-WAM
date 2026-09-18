#!/usr/bin/env bash
# Enable MoT action↔vision/3D attention visualization during RoboTwin eval.
#
# Outputs under $FASTWAM_ATTN_VIS_DIR:
#   infer_action_*/latent/   modality routing + token heatmaps
#   infer_action_*/image/    overlays on Wan image + VGGT image
#   (or infer_joint_* if the policy calls infer_joint)
#
# Example:
#   bash scripts/run_eval_with_attn_vis.sh \
#     bash run_eval_robotwin_yrc_mot.sh ...your usual args...
#
# Optional env overrides:
#   FASTWAM_ATTN_VIS_DIR     default: ./attn_vis_mot
#   FASTWAM_ATTN_VIS_STEPS   default: 0,-1   (first & last denoising step)
#   FASTWAM_ATTN_VIS_LAYERS  default: 0,14,29
#   FASTWAM_ATTN_VIS_MAX_CALLS          max dumps per process (unset = unlimited)
#   FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY  1=only first replan of each episode (policy)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FASTWAM_ATTN_VIS_DIR="${FASTWAM_ATTN_VIS_DIR:-${ROOT}/attn_vis_mot}"
export FASTWAM_ATTN_VIS_STEPS="${FASTWAM_ATTN_VIS_STEPS:-0,-1}"
export FASTWAM_ATTN_VIS_LAYERS="${FASTWAM_ATTN_VIS_LAYERS:-0,14,29}"

mkdir -p "${FASTWAM_ATTN_VIS_DIR}"
echo "[attn-vis] dir=${FASTWAM_ATTN_VIS_DIR} steps=${FASTWAM_ATTN_VIS_STEPS} layers=${FASTWAM_ATTN_VIS_LAYERS} max_calls=${FASTWAM_ATTN_VIS_MAX_CALLS:-unlimited}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <eval-command...>"
  echo "  e.g. $0 bash run_eval_robotwin_yrc_mot.sh ..."
  exit 1
fi

exec "$@"
