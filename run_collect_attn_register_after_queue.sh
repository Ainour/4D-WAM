#!/bin/bash
# Wait for the 128/256/64mid batch to finish, then start register_perceiver collect.
set -euo pipefail
OSS_EVAL_ROOT="${OSS_EVAL_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WAIT_PID="${1:-}"
LOG=/tmp/attn_collect_register_after_queue.out

{
  echo "[$(date)] waiter start; WAIT_PID=${WAIT_PID}"
  if [[ -n "${WAIT_PID}" ]]; then
    while kill -0 "${WAIT_PID}" 2>/dev/null; do
      sleep 60
    done
    echo "[$(date)] pid ${WAIT_PID} exited"
  fi
  # Also wait until no sibling collect scripts / eval_policy left
  while pgrep -f 'run_collect_attn_128_256_then_64mid.sh' >/dev/null 2>&1 \
     || pgrep -f 'eval_policy.py' >/dev/null 2>&1; do
    echo "[$(date)] still have collect/eval running; sleep 60"
    sleep 60
  done
  echo "[$(date)] starting register_perceiver collect"
  bash "${ROOT}/run_collect_attn_register_perceiver.sh"
  echo "[$(date)] register_perceiver collect finished"
} >>"${LOG}" 2>&1
