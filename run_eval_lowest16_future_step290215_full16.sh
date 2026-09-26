#!/bin/bash
# Full lowest16 eval (16 tasks × clean+random) for perceiver_future final ckpt.
# Train run: .../perceiver_future/2026-09-20_16-08-53 (log: omega_perceiver_future_64_lowest16)
# Config spatial_perceiver_num_latents=128 → override LAT=128 at eval.
# Skips a task if OSS already has both clean+random rates under ckpt_tag.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT}/checkpoints"
unset SAVE_VIDEO_DIR || true
unset FASTWAM_ATTN_VIS_DIR ATTN_VIS_DIR FASTWAM_ATTN_VIS_MAX_CALLS \
  FASTWAM_ATTN_COLLECT_SUCC FASTWAM_ATTN_COLLECT_FAIL \
  FASTWAM_TRAJ_DIAG_DIR FASTWAM_TRAJ_COLLECT_SUCC FASTWAM_TRAJ_COLLECT_FAIL || true

VGGT_OMEGA="/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
CKPT_DIR="/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/2026-09-20_16-08-53"
CKPT="${CKPT_DIR}/checkpoints/weights/step_290215.pt"
STATS="${CKPT_DIR}/dataset_stats.json"
TASK_CFG="robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future"
TAG="lowest16_perceiver_future128_step290215"
RESULTS_ROOT="/mnt/data/oss/data/evaluate_results/robotwin"
LAT="${LAT:-128}"

ALL_TASKS=(
  hanging_mug
  turn_switch
  open_microwave
  place_can_basket
  move_stapler_pad
  stack_bowls_three
  pick_diverse_bottles
  place_mouse_pad
  place_object_basket
  scan_object
  move_can_pot
  place_bread_skillet
  place_object_stand
  stamp_seal
  place_object_scale
  press_stapler
)

if [[ -n "${TASKS:-}" ]]; then
  # shellcheck disable=SC2206
  ALL_TASKS=(${TASKS})
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_ROOT}/_batch_logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/eval_${TAG}_full16_${STAMP}.log"

task_done() {
  local task="$1"
  python3 - "$RESULTS_ROOT" "$TAG" "$task" <<'PY'
import json, sys
from pathlib import Path
root, tag, task = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
base = root / tag
if not base.is_dir():
    raise SystemExit(1)
for run in sorted(base.iterdir()):
    sj = run / "summary.json"
    if not sj.exists():
        continue
    try:
        data = json.loads(sj.read_text())
    except Exception:
        continue
    for row in data.get("per_task", []):
        if row.get("task_name") != task:
            continue
        c, r = row.get("clean_success_rate"), row.get("random_success_rate")
        if c is not None and r is not None:
            raise SystemExit(0)
raise SystemExit(1)
PY
}

{
  echo "===== ${TAG} full16 ${STAMP} ====="
  echo "ckpt=${CKPT}"
  echo "stats=${STATS}"
  echo "latents=${LAT}"
  echo "results_root=${RESULTS_ROOT}"
  ls -lh "${CKPT}"
} | tee -a "${MAIN_LOG}"

if [[ ! -s configs/model/fastwam_yrc_mot_dit_perceiver_future.yaml ]]; then
  echo "FATAL: model yaml empty" | tee -a "${MAIN_LOG}"
  exit 2
fi
if [[ ! -f "${CKPT}" ]]; then
  echo "FATAL: missing ckpt ${CKPT}" | tee -a "${MAIN_LOG}"
  exit 2
fi

for TASK in "${ALL_TASKS[@]}"; do
  if task_done "${TASK}"; then
    echo "---- SKIP ${TASK} (already has clean+random) $(date) ----" | tee -a "${MAIN_LOG}"
    continue
  fi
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
    model.spatial_perceiver_num_latents="${LAT}" \
    2>&1 | tee -a "${MAIN_LOG}"
done

echo "===== FULL16 DONE $(date) =====" | tee -a "${MAIN_LOG}"

python3 - "$RESULTS_ROOT" "$TAG" <<'PY' | tee -a "${MAIN_LOG}"
import json
from pathlib import Path
import sys
root, tag = Path(sys.argv[1]), sys.argv[2]
base = root / tag
tasks = {}
for run in sorted(base.iterdir()) if base.is_dir() else []:
    sj = run / "summary.json"
    if not sj.exists():
        continue
    data = json.loads(sj.read_text())
    for row in data.get("per_task", []):
        t = row["task_name"]
        cur = tasks.setdefault(t, {"clean": None, "random": None})
        if row.get("clean_success_rate") is not None:
            cur["clean"] = row["clean_success_rate"]
        if row.get("random_success_rate") is not None:
            cur["random"] = row["random_success_rate"]
print("===== AGGREGATE =====")
cs, rs, n = [], [], 0
for t, v in tasks.items():
    print(f"{t:24s} clean={v['clean']} random={v['random']}")
    if v["clean"] is not None and v["random"] is not None:
        cs.append(v["clean"]); rs.append(v["random"]); n += 1
if n:
    print(f"__overall__ ({n} tasks) clean_mean={sum(cs)/n:.4f} random_mean={sum(rs)/n:.4f}")
out = {
    "per_task": [
        {"task_name": t, "clean_success_rate": v["clean"], "random_success_rate": v["random"]}
        for t, v in tasks.items()
    ],
    "overall": {
        "n_complete": n,
        "clean_mean_success_rate": (sum(cs) / n if n else None),
        "random_mean_success_rate": (sum(rs) / n if n else None),
    },
}
agg = base / "aggregate_summary.json"
agg.parent.mkdir(parents=True, exist_ok=True)
agg.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"wrote {agg}")
PY
