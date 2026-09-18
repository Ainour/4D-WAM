#!/bin/bash
# Wait for current register-pair eval to finish, then run:
#   1) fastwam-mix5 full5 success-rate
#   2) fastwam-mix5 5-task attention collect (5 succ + 5 fail each)

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
ORCH_LOG="${LOG_DIR}/orch_mix5_sr_then_attn_${STAMP}.log"

WAIT_PID="${WAIT_PID:-}"
if [[ -z "${WAIT_PID}" ]]; then
  # Prefer the known register-pair launcher; else any long-running robotwin eval.
  WAIT_PID="$(pgrep -f '/tmp/run_eval_register_pair_full5.sh' | head -1 || true)"
fi
if [[ -z "${WAIT_PID}" ]]; then
  WAIT_PID="$(pgrep -f 'run_robotwin_manager(_yrc)?\.py|eval_robotwin_single(_yrc)?\.py|script/eval_policy.py' | head -1 || true)"
fi

{
  echo "===== orch mix5 after register ${STAMP} ====="
  echo "WAIT_PID=${WAIT_PID:-none}"
  date
} | tee -a "${ORCH_LOG}"

if [[ -n "${WAIT_PID}" ]]; then
  echo "Waiting for pid ${WAIT_PID} ..." | tee -a "${ORCH_LOG}"
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 60
  done
  echo "Wait target exited $(date)" | tee -a "${ORCH_LOG}"
  # Brief settle for GPU teardown
  sleep 30
else
  echo "No active wait target; starting immediately." | tee -a "${ORCH_LOG}"
fi

echo "===== 1/2 SR full5 =====" | tee -a "${ORCH_LOG}"
bash "${ROOT}/run_eval_fastwam_mix5_full5.sh" 2>&1 | tee -a "${ORCH_LOG}"

echo "===== 2/2 attn 5tasks 5/5 =====" | tee -a "${ORCH_LOG}"
bash "${ROOT}/run_collect_attn_fastwam_mix5_5tasks.sh" 2>&1 | tee -a "${ORCH_LOG}"

echo "===== ORCH ALL DONE $(date) =====" | tee -a "${ORCH_LOG}"
