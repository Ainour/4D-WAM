#!/bin/bash
# Wait for lowest16 future128 eval to free the GPU, then launch AS shared_k + bias.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=/tmp/eval_as_shared_k_bias_waiter.out

{
  echo "[$(date)] waiter start; waiting for future128 eval to finish"
  while pgrep -f 'run_eval_lowest16_perceiver_future128_latest\.sh' >/dev/null 2>&1 \
     || pgrep -f 'run_robotwin_manager_yrc\.py.*perceiver_future[^_]' >/dev/null 2>&1 \
     || pgrep -f 'eval_robotwin_single_yrc\.py.*perceiver_future[^_]' >/dev/null 2>&1 \
     || pgrep -f 'lowest16_perceiver_future128_step_170000' >/dev/null 2>&1; do
    echo "[$(date)] future128 eval still busy; sleep 120s"
    sleep 120
  done
  while pgrep -f 'eval_robotwin_single' >/dev/null 2>&1 \
     || pgrep -f 'run_robotwin_manager' >/dev/null 2>&1; do
    echo "[$(date)] other robotwin eval still running; sleep 120s"
    sleep 120
  done
  echo "[$(date)] GPU free; launching AS shared_k + bias"
  cd "${ROOT}"
  exec bash ./run_eval_as_shared_k_bias_step118005.sh
} >>"${LOG}" 2>&1
