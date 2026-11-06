#!/usr/bin/env bash
# Collect exactly one successful and one failed full trajectory per model/task.
# The accepted simulator seeds become the paired seed set for later interventions.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

RUN_ID=${RUN_ID:-20261010_ckpt_diagnostic}
GPU_ID=${GPU_ID:-0}
DOMAIN=${DOMAIN:-demo_randomized}
MAX_EPISODES=${MAX_EPISODES:-20}
EVAL_SEED=${EVAL_SEED:-42}
RESULTS_ROOT=${RESULTS_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}
TRAJ_ROOT=${TRAJ_ROOT:-$RESULTS_ROOT/ckpt_diagnostic_trajectories_$RUN_ID}
LOG_ROOT=${LOG_ROOT:-/mnt/data/nas/yangrc/tmp/ckpt_diagnostic_trajectories_$RUN_ID}
MODEL_FILTER=${MODEL_FILTER:-all}
TASK_FILTER=${TASK_FILTER:-all}

TASKS=(hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch)
MODELS=(
  "baseline|robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-08_14-56-47|model.spatial_perceiver_num_latents=128"
  "cross_modal_prediction|robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02|"
  "complementary_omega_v1|robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega/2026-09-30_11-30-46|"
  "sidecar_v2|robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21|"
)

selected() {
  [[ $2 == all || ,$2, == *,$1,* ]]
}

mkdir -p "$LOG_ROOT"
STATUS="$LOG_ROOT/status.tsv"
[[ -s "$STATUS" ]] || printf 'timestamp\tmodel\ttask\tdomain\tstatus\n' > "$STATUS"

for spec in "${MODELS[@]}"; do
  IFS='|' read -r model task_cfg ckpt_dir extra <<< "$spec"
  selected "$model" "$MODEL_FILTER" || continue
  ckpt="$ckpt_dir/checkpoints/weights/step_118005.pt"
  stats="$ckpt_dir/dataset_stats.json"
  [[ -f "$ckpt" && -f "$stats" ]] || { echo "Missing checkpoint/stats for $model" >&2; exit 2; }
  for task in "${TASKS[@]}"; do
    selected "$task" "$TASK_FILTER" || continue
    final="$TRAJ_ROOT/$model/$task/$DOMAIN"
    done_file="$final/.complete_1success_1fail"
    [[ -f "$done_file" ]] && continue
    log="$LOG_ROOT/${model}__${task}__${DOMAIN}.log"
    printf '%s\t%s\t%s\t%s\trunning\n' "$(date -Is)" "$model" "$task" "$DOMAIN" >> "$STATUS"
    set +e
    (
      export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"
      export FASTWAM_TRAJ_DIAG_DIR="$final"
      export FASTWAM_TRAJ_SAMPLING=outcome_quota
      export FASTWAM_TRAJ_COLLECT_SUCC=1
      export FASTWAM_TRAJ_COLLECT_FAIL=1
      export FASTWAM_TRAJ_TASK="$task"
      export FASTWAM_MECHANISM_DIAG=0
      export FASTWAM_DIAG_INTERVENTION=none
      export FASTWAM_LOCAL_RESULTS_ROOT=${FASTWAM_LOCAL_RESULTS_ROOT:-/mnt/data/nas/yangrc/tmp/robotwin_eval_results}
      args=(python experiments/robotwin/eval_robotwin_single_yrc.py
        "task=$task_cfg" "ckpt=$ckpt" "gpu_id=$GPU_ID" "seed=$EVAL_SEED"
        "EVALUATION.task_name=$task" "EVALUATION.task_config=$DOMAIN"
        "EVALUATION.eval_num_episodes=$MAX_EPISODES"
        "EVALUATION.dataset_stats_path=$stats" EVALUATION.policy_name=fastwam_policy_yrc
        EVALUATION.replan_steps=24 "+EVALUATION.results_root=$RESULTS_ROOT"
        "+EVALUATION.ckpt_tag=diag_collect_${RUN_ID}_${model}_${task}_${DOMAIN}"
        model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt)
      [[ -n "$extra" ]] && args+=("$extra")
      "${args[@]}"
    ) > "$log" 2>&1
    rc=$?
    set -e
    if [[ $rc -ne 0 ]]; then
      printf '%s\t%s\t%s\t%s\tfailed_rc_%d\n' "$(date -Is)" "$model" "$task" "$DOMAIN" "$rc" >> "$STATUS"
      tail -100 "$log"
      exit "$rc"
    fi
    counts=$(python3 - "$final/collect_manifest.jsonl" <<'PY'
import json, sys
succ = fail = 0
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if not row.get("kept"):
            continue
        if row.get("success"):
            succ += 1
        else:
            fail += 1
print(f"{succ} {fail}")
PY
    )
    read -r succ fail <<< "$counts"
    if (( succ >= 1 && fail >= 1 )); then
      touch "$done_file"
      printf '%s\t%s\t%s\t%s\tcomplete_s%d_f%d\n' "$(date -Is)" "$model" "$task" "$DOMAIN" "$succ" "$fail" >> "$STATUS"
    else
      printf '%s\t%s\t%s\t%s\tincomplete_s%d_f%d\n' "$(date -Is)" "$model" "$task" "$DOMAIN" "$succ" "$fail" >> "$STATUS"
    fi
  done
done

printf 'trajectories=%s\nstatus=%s\n' "$TRAJ_ROOT" "$STATUS"
