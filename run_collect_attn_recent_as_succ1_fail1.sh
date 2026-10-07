#!/usr/bin/env bash
# Collect one successful and one failed attention trajectory for every recent
# completed model on the five RoboTwin mix5 tasks.
#
# The script is resumable at the model/task level: a pair whose manifest has
# already reached both quotas is skipped. Two workers share GPU 0 by default;
# override NUM_WORKERS=1 if another GPU job needs the memory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
GPU_ID=${GPU_ID:-0}
NUM_WORKERS=${NUM_WORKERS:-2}
MAX_EPISODES=${MAX_EPISODES:-20}
TASK_CONFIG=${TASK_CONFIG:-demo_randomized}
OUT_ROOT=${OUT_ROOT:-$ROOT/evaluate_results/robotwin/recent_models_attn_s1f1_$RUN_ID}
ATTN_ROOT="$OUT_ROOT/attention"
LOG_ROOT="$OUT_ROOT/logs"
STATUS_FILE="$OUT_ROOT/status.tsv"
mkdir -p "$ATTN_ROOT" "$LOG_ROOT"

export FASTWAM_ATTN_COLLECT_SUCC=1
export FASTWAM_ATTN_COLLECT_FAIL=1
export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY=1
export FASTWAM_ATTN_VIS_STEPS=0,9
export FASTWAM_ATTN_VIS_LAYERS=0,14,29
export ROBOTWIN_ATTN_STAGING=/mnt/data/nas/yangrc/tmp/robotwin_attn_vis
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"

TASKS=(
  hanging_mug
  move_stapler_pad
  open_microwave
  place_can_basket
  turn_switch
)

# name|Hydra task config|checkpoint run directory|final checkpoint
MODELS=(
  "anticollapse|robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-28_21-53-58|step_290215.pt"
  "prediction_level_fusion|robotwin_uncond_3cam_384_1e-4_select_yrc_prediction_level_fusion|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_prediction_level_fusion/2026-10-02_11-10-52|step_118005.pt"
  "common_private|robotwin_uncond_3cam_384_1e-4_select_yrc_common_private|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_common_private/2026-10-02_11-30-58|step_118005.pt"
  "cross_modal_prediction|robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02|step_118005.pt"
  "disagreement_refinement|robotwin_uncond_3cam_384_1e-4_select_yrc_disagreement_refinement|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_disagreement_refinement/2026-10-04_17-18-35|step_118005.pt"
  "spatial_relations|robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_relations|/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_relations/2026-10-04_20-56-32|step_118005.pt"
)

manifest_complete() {
  local manifest=$1
  [[ -s $manifest ]] || return 1
  awk '
    /"kept_succ": 1/ { s=1 }
    /"kept_fail": 1/ { f=1 }
    END { exit !(s && f) }
  ' "$manifest"
}

run_pair() {
  local model_name=$1
  local task_cfg=$2
  local ckpt_dir=$3
  local ckpt_file=$4
  local task_name=$5
  local pair_root="$ATTN_ROOT/$model_name/$task_name"
  local manifest="$pair_root/collect_manifest.jsonl"
  local log_file="$LOG_ROOT/${model_name}__${task_name}.log"
  local tag="recent_attn_${model_name}_${task_name}_s1f1"

  if manifest_complete "$manifest"; then
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$model_name" "$task_name" skipped_complete >> "$STATUS_FILE"
    return 0
  fi

  mkdir -p "$pair_root"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$model_name" "$task_name" running >> "$STATUS_FILE"
  (
    export FASTWAM_ATTN_VIS_DIR="$pair_root"
    python experiments/robotwin/eval_robotwin_single_yrc.py \
      "task=$task_cfg" \
      "ckpt=$ckpt_dir/checkpoints/weights/$ckpt_file" \
      "gpu_id=$GPU_ID" \
      seed=42 \
      "EVALUATION.task_name=$task_name" \
      "EVALUATION.task_config=$TASK_CONFIG" \
      "EVALUATION.eval_num_episodes=$MAX_EPISODES" \
      "EVALUATION.dataset_stats_path=$ckpt_dir/dataset_stats.json" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      EVALUATION.replan_steps=24 \
      "+EVALUATION.ckpt_tag=$tag" \
      "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"
  ) > "$log_file" 2>&1
  local rc=$?

  if [[ $rc -ne 0 ]]; then
    printf '%s\t%s\t%s\tfailed_rc_%d\n' "$(date -Is)" "$model_name" "$task_name" "$rc" >> "$STATUS_FILE"
    return "$rc"
  fi
  if manifest_complete "$manifest"; then
    printf '%s\t%s\t%s\tcomplete\n' "$(date -Is)" "$model_name" "$task_name" >> "$STATUS_FILE"
  else
    printf '%s\t%s\t%s\tquota_incomplete_after_%d\n' "$(date -Is)" "$model_name" "$task_name" "$MAX_EPISODES" >> "$STATUS_FILE"
  fi
}

worker() {
  local worker_id=$1
  local idx=0
  local spec model_name task_cfg ckpt_dir ckpt_file task_name
  for spec in "${MODELS[@]}"; do
    if (( idx % NUM_WORKERS != worker_id )); then
      idx=$((idx + 1))
      continue
    fi
    IFS='|' read -r model_name task_cfg ckpt_dir ckpt_file <<< "$spec"
    for task_name in "${TASKS[@]}"; do
      # Keep the queue moving if one pair fails; its status/log preserve the error.
      run_pair "$model_name" "$task_cfg" "$ckpt_dir" "$ckpt_file" "$task_name" || true
    done
    idx=$((idx + 1))
  done
}

printf 'timestamp\tmodel\ttask\tstatus\n' > "$STATUS_FILE"
printf 'run_id=%s workers=%s max_episodes=%s task_config=%s\n' \
  "$RUN_ID" "$NUM_WORKERS" "$MAX_EPISODES" "$TASK_CONFIG"
printf 'output=%s\n' "$OUT_ROOT"

pids=()
for ((worker_id=0; worker_id<NUM_WORKERS; worker_id++)); do
  worker "$worker_id" &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done

printf 'collection workers finished; status=%s\n' "$STATUS_FILE"
exit "$rc"
