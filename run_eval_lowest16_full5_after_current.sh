#!/bin/bash
# Wait for current no-attn joint/register batch to finish, then start lowest16 full eval.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=/tmp/eval_lowest16_waiter.out

{
  echo "[$(date)] waiter start; waiting for run_eval_noattn_resume_joint_register / future_joint eval to finish"
  while pgrep -f 'run_eval_noattn_resume_joint_register\.sh' >/dev/null 2>&1 \
     || pgrep -f 'run_robotwin_manager_yrc.py.*perceiver_future_joint' >/dev/null 2>&1 \
     || pgrep -f 'eval_robotwin_single_yrc.py.*perceiver_future_joint' >/dev/null 2>&1 \
     || pgrep -f 'run_robotwin_manager_yrc.py.*omega_register' >/dev/null 2>&1 \
     || pgrep -f 'run_eval_noattn_resume_joint' >/dev/null 2>&1; do
    echo "[$(date)] still busy (joint/register batch); sleep 120s"
    sleep 120
  done
  # also wait if any other robotwin eval is holding the GPU
  while pgrep -f 'eval_robotwin_single' >/dev/null 2>&1 \
     || pgrep -f 'run_robotwin_manager' >/dev/null 2>&1; do
    echo "[$(date)] other robotwin eval still running; sleep 120s"
    sleep 120
  done
  echo "[$(date)] GPU free; launching lowest16 full5"
  cd "${ROOT}"
  exec bash ./run_eval_lowest16_full5.sh
} >>"${LOG}" 2>&1
