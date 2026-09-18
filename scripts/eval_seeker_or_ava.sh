#!/usr/bin/env bash
# Evaluate a Seeker or AVA FastWAM checkpoint on RoboTwin (YRC manager).
#
# Usage:
#   bash scripts/eval_seeker_or_ava.sh /path/to/checkpoint.pt seeker [extra hydra overrides...]
#   bash scripts/eval_seeker_or_ava.sh /path/to/checkpoint.pt ava
#
# Notes:
#   - Train task yaml determines model class at train time; for eval the ckpt must
#     match the Hydra task/model used when training (or pass matching overrides).
#   - Prefer evaluating with the same task config used for training, e.g.:
#       task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_seeker
#       task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_ava
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

CKPT="${1:?Usage: bash scripts/eval_seeker_or_ava.sh <ckpt.pt> <seeker|ava> [hydra...]}"
VARIANT="${2:?Usage: bash scripts/eval_seeker_or_ava.sh <ckpt.pt> <seeker|ava> [hydra...]}"
shift 2

case "${VARIANT}" in
  seeker)
    TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_seeker"
    TAG_PREFIX="omega_seeker"
    ;;
  ava)
    TASK="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_ava"
    TAG_PREFIX="omega_ava"
    ;;
  *)
    echo "VARIANT must be seeker or ava, got: ${VARIANT}" >&2
    exit 1
    ;;
esac

TAG="${TAG_PREFIX}_$(basename "$(dirname "${CKPT}")")_$(basename "${CKPT}" .pt)"

python experiments/robotwin/run_robotwin_manager_yrc.py \
  task="${TASK}" \
  ckpt="${CKPT}" \
  +EVALUATION.ckpt_tag="${TAG}" \
  EVALUATION.policy_name=fastwam_policy_yrc \
  "$@"
