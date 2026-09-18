#!/usr/bin/env bash
# T5 text → RGB image (ViT patches) query diagnostic — NOT VGGT.
# Usage:
#   bash scripts/run_diag_text_query_rgb.sh
#   bash scripts/run_diag_text_query_rgb.sh cuda:0
#   FRAME_INDEX=0 bash scripts/run_diag_text_query_rgb.sh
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

OUT="${OUT_DIR:-${ROOT}/diag_out/text_query_rgb_$(date +%Y%m%d_%H%M%S)}"
FRAME_INDEX="${FRAME_INDEX--1}"
EPISODE="${EPISODE:-0}"
MODE="${MODE:-pooled}"

echo "[run] python=${PY}"
echo "[run] device=${DEVICE} out=${OUT} frame_index=${FRAME_INDEX}"

PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}" \
  "${PY}" "${ROOT}/scripts/diag_text_query_rgb.py" \
  --device="${DEVICE}" \
  --out-dir="${OUT}" \
  --frame-index="${FRAME_INDEX}" \
  --episode="${EPISODE}" \
  --mode="${MODE}" \
  "$@"
