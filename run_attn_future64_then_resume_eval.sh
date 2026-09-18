#!/bin/bash
# Pause current register→lowest16 batch, run future64 attn 10/10, then resume register→lowest16.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=/tmp/attn_future64_then_resume.out

{
  echo "[$(date)] stopping register_then_lowest16 to free GPU for future64 attn"
  pkill -9 -f 'run_eval_register_then_lowest16' 2>/dev/null || true
  pkill -9 -f 'run_robotwin_manager.*omega_register' 2>/dev/null || true
  pkill -9 -f 'run_robotwin_manager_yrc.py.*register' 2>/dev/null || true
  pkill -9 -f 'eval_robotwin_single_yrc.py.*register' 2>/dev/null || true
  pkill -9 -f "eval_policy.py.*register" 2>/dev/null || true
  # wait GPU clear
  for i in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "[$(date)] gpu_mem_used=${used}MiB"
    if [[ "${used}" -lt 2000 ]]; then
      break
    fi
    # kill leftover eval_policy if any
    pkill -9 -f 'script/eval_policy.py' 2>/dev/null || true
    sleep 5
  done

  echo "[$(date)] launching future64 attn collect"
  cd "${ROOT}"
  bash ./run_collect_attn_future64_succ_fail_10.sh

  echo "[$(date)] attn done; resuming register → register_perceiver → lowest16"
  nohup bash ./run_eval_register_then_lowest16.sh > /tmp/eval_register_then_lowest16_resume.out 2>&1 &
  echo "[$(date)] resume pid=$!"
} >>"${LOG}" 2>&1
