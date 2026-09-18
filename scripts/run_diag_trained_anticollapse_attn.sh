#!/usr/bin/env bash
# Trained future_anticollapse MoT attn → RGB overlays (1 frame / select task).
#
# Usage:
#   bash scripts/run_diag_trained_anticollapse_attn.sh
#   bash scripts/run_diag_trained_anticollapse_attn.sh cuda:0
#   NUM_INFER_STEPS=6 bash scripts/run_diag_trained_anticollapse_attn.sh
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

OUT="${OUT_DIR:-${ROOT}/diag_out/trained_anticollapse_attn_$(date +%Y%m%d_%H%M%S)}"
FRAME_INDEX="${FRAME_INDEX--1}"
EPISODE="${EPISODE:-0}"
NUM_INFER_STEPS="${NUM_INFER_STEPS:-10}"
LATENTS="${LATENTS:-128}"

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${ROOT}/checkpoints}"

echo "[run] python=${PY}"
echo "[run] device=${DEVICE} out=${OUT}"

PYTHONPATH="${ROOT}/src:${ROOT}:${PYTHONPATH:-}" \
  "${PY}" "${ROOT}/scripts/diag_trained_anticollapse_attn.py" \
  --device="${DEVICE}" \
  --out-dir="${OUT}" \
  --frame-index="${FRAME_INDEX}" \
  --episode="${EPISODE}" \
  --num-inference-steps="${NUM_INFER_STEPS}" \
  --latents="${LATENTS}" \
  "$@"
