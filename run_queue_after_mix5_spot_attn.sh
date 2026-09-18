#!/bin/bash
# After mix5 SR+attn orch finishes, run:
#   1-3) spot perc SR checks
#   4)   perc64 5-task attn 2/2
#   5)   register 5-task attn 2/2 (latent + video + register→patch proj)

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
ORCH_LOG="${LOG_DIR}/orch_after_mix5_spot_attn_${STAMP}.log"

WAIT_PID="${WAIT_PID:-}"
if [[ -z "${WAIT_PID}" ]]; then
  WAIT_PID="$(pgrep -f 'run_mix5_sr_then_attn_after_register\.sh' | head -1 || true)"
fi
if [[ -z "${WAIT_PID}" ]]; then
  WAIT_PID="$(pgrep -f '/tmp/run_eval_register_pair_full5\.sh' | head -1 || true)"
fi

{
  echo "===== orch after mix5: spot SR + perc64/register attn ${STAMP} ====="
  echo "WAIT_PID=${WAIT_PID:-none}"
  date
} | tee -a "${ORCH_LOG}"

if [[ -n "${WAIT_PID}" ]]; then
  echo "Waiting for pid ${WAIT_PID} ..." | tee -a "${ORCH_LOG}"
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 60
  done
  echo "Wait target exited $(date)" | tee -a "${ORCH_LOG}"
  sleep 30
else
  echo "No wait target; starting now." | tee -a "${ORCH_LOG}"
fi

echo "===== 1/3 spot perc SR =====" | tee -a "${ORCH_LOG}"
bash "${ROOT}/run_eval_spot_perc64_128.sh" 2>&1 | tee -a "${ORCH_LOG}"

echo "===== 2/3 perc64 attn 5tasks 2/2 =====" | tee -a "${ORCH_LOG}"
bash "${ROOT}/run_collect_attn_perc64_5tasks_2_2.sh" 2>&1 | tee -a "${ORCH_LOG}"

echo "===== 3/3 register attn 5tasks 2/2 =====" | tee -a "${ORCH_LOG}"
bash "${ROOT}/run_collect_attn_register_5tasks_2_2.sh" 2>&1 | tee -a "${ORCH_LOG}"

echo "===== ORCH ALL DONE $(date) =====" | tee -a "${ORCH_LOG}"
