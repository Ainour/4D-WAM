#!/usr/bin/env bash
# Seeker-style text→image and text→spatial attn overlays (NOT action→vision).
#
# Usage:
#   bash scripts/run_diag_seeker_text_image_spatial.sh
#   bash scripts/run_diag_seeker_text_image_spatial.sh cuda:0
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

DEVICE="${DEVICE:-cuda:0}"
if [[ "${1:-}" == cuda* ]] || [[ "${1:-}" == cpu ]]; then
  DEVICE="$1"
  shift
fi

ENV_NAME="${FASTWAM_ENV:-fastwam-eval-robotwin-fix-clone-vggt-omega}"
if [[ -x "/mnt/data/nas/yangrc/miniconda/envs/${ENV_NAME}/bin/python" ]]; then
  PY="/mnt/data/nas/yangrc/miniconda/envs/${ENV_NAME}/bin/python"
else
  PY="python"
fi

OUT="${OUT_DIR:-${ROOT}/diag_out/seeker_text_image_spatial_$(date +%Y%m%d_%H%M%S)}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${ROOT}/checkpoints}"

echo "[run] python=${PY}"
echo "[run] device=${DEVICE} out=${OUT}"

PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}" \
  "${PY}" "${ROOT}/scripts/diag_seeker_text_image_spatial_attn.py" \
  --device="${DEVICE}" \
  --out-dir="${OUT}" \
  --frame-index="${FRAME_INDEX--1}" \
  --episode="${EPISODE:-0}" \
  --latents="${LATENTS:-128}" \
  "$@"
