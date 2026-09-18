#!/bin/bash
# Re-eval Perceiver-64 tasks that underperformed FastWAM baseline (strictly worse
# on clean and/or random vs lowest16_baseline_step072555).
# Fresh ckpt_tag so prior results are not skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_DIR="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-09-10_22-52-07"
CKPT="${CKPT_DIR}/checkpoints/weights/step_290215.pt"
STATS="${CKPT_DIR}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
TAG="lowest16_perceiver64_step290215_retest"
RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"

# Worse than baseline on at least one of clean/random
ALL_TASKS=(
  hanging_mug
  turn_switch
  open_microwave
  stack_bowls_three
  pick_diverse_bottles
  place_object_basket
  scan_object
  move_can_pot
  place_bread_skillet
  place_object_stand
  press_stapler
)

if [[ -n "${TASKS:-}" ]]; then
  # shellcheck disable=SC2206
  ALL_TASKS=(${TASKS})
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT}/evaluate_results/robotwin/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_${TAG}_${STAMP}.log"

{
  echo "===== ${TAG} retest_worse ${STAMP} ====="
  echo "ckpt=${CKPT}"
  echo "results_root=${RESULTS_ROOT}/${TAG}"
  echo "n_tasks=${#ALL_TASKS[@]}"
  echo "tasks=${ALL_TASKS[*]}"
  echo "model_yaml_bytes=$(wc -c < configs/model/fastwam_yrc_mot_dit_perceiver.yaml)"
  ls -lh "${CKPT}"
} | tee -a "${MAIN_LOG}"

if [[ ! -s configs/model/fastwam_yrc_mot_dit_perceiver.yaml ]]; then
  echo "FATAL: configs/model/fastwam_yrc_mot_dit_perceiver.yaml is empty" | tee -a "${MAIN_LOG}"
  exit 2
fi

for TASK in "${ALL_TASKS[@]}"; do
  echo "---- [${TAG}] task=${TASK} $(date) ----" | tee -a "${MAIN_LOG}"
  python experiments/robotwin/run_robotwin_manager_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    MULTIRUN.num_gpus=1 \
    MULTIRUN.max_tasks_per_gpu=1 \
    +EVALUATION.ckpt_tag="${TAG}" \
    +EVALUATION.results_root="${RESULTS_ROOT}" \
    model.vggt_pretrained_path="${VGGT_OMEGA}" \
    model.spatial_perceiver_num_latents=64 \
    2>&1 | tee -a "${MAIN_LOG}"
done

echo "===== RETEST DONE $(date) =====" | tee -a "${MAIN_LOG}"

python3 - "$RESULTS_ROOT" "$TAG" <<'PY' | tee -a "${MAIN_LOG}"
import json
import sys
from pathlib import Path

root, tag = Path(sys.argv[1]), sys.argv[2]
base = root / tag
best = {}
for run in sorted(base.iterdir()) if base.is_dir() else []:
    sj = run / "summary.json"
    if not sj.exists():
        continue
    try:
        data = json.loads(sj.read_text())
    except Exception:
        continue
    for row in data.get("per_task", []):
        name = row.get("task_name")
        c, r = row.get("clean_success_rate"), row.get("random_success_rate")
        if name and c is not None and r is not None:
            best[name] = {"task_name": name, "clean_success_rate": c, "random_success_rate": r}
out = {
    "per_task": [best[k] for k in sorted(best)],
    "overall": {
        "n_complete": len(best),
        "clean_mean_success_rate": (sum(v["clean_success_rate"] for v in best.values()) / len(best)) if best else None,
        "random_mean_success_rate": (sum(v["random_success_rate"] for v in best.values()) / len(best)) if best else None,
    },
}
base.mkdir(parents=True, exist_ok=True)
agg = base / "aggregate_summary.json"
agg.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
print(f"wrote {agg}")
PY
