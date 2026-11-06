#!/usr/bin/env bash
# Paired causal evaluation of action attention. Every condition uses the same
# checkpoint, task, simulator seed, and policy seed. Results and trajectories
# are written to OSS through the project's NAS staging mechanism.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
GPU_ID=${GPU_ID:-0}
TASK_NAME=${TASK_NAME:-open_microwave}
FRACTION=${FRACTION:-0.1}
ATTN_SEED=${ATTN_SEED:-20261010}
RESULT_ROOT=${RESULT_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}
DIAG_ROOT=${DIAG_ROOT:-$RESULT_ROOT/attention_counterfactual_$RUN_ID}
LOG_ROOT=${LOG_ROOT:-/mnt/data/nas/yangrc/tmp/attention_counterfactual_$RUN_ID}

TASK_CFG=${TASK_CFG:-robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction}
CKPT_DIR=${CKPT_DIR:-/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02}
CKPT_FILE=${CKPT_FILE:-step_118005.pt}
MODEL_NAME=${MODEL_NAME:-cross_modal_prediction}

# Layers are selected from the controlled 30-layer routing scan: evaluate each
# modality where action queries actually allocate substantial mass to it.
VIDEO_LAYERS=${VIDEO_LAYERS:-8,10,11,12,13}
SPATIAL_LAYERS=${SPATIAL_LAYERS:-0,25,27,28,29}
ACTION_LAYERS=${ACTION_LAYERS:-24,25,26,27,28,29}
CONDITIONS=${CONDITIONS:-none,attn_remove_top_video,attn_remove_random_video,attn_remove_top_spatial,attn_remove_random_spatial}

mkdir -p "$LOG_ROOT"
STATUS="$LOG_ROOT/status.tsv"
[[ -s "$STATUS" ]] || printf 'timestamp\tcondition\ttask\tstatus\n' > "$STATUS"

layers_for() {
  case "$1" in
    *video) printf '%s' "$VIDEO_LAYERS" ;;
    *spatial) printf '%s' "$SPATIAL_LAYERS" ;;
    *action) printf '%s' "$ACTION_LAYERS" ;;
    none) printf '%s' "0,8,10,11,12,13,25,27,28,29" ;;
    *) return 2 ;;
  esac
}

IFS=',' read -r -a condition_list <<< "$CONDITIONS"
for condition in "${condition_list[@]}"; do
  condition=${condition//[[:space:]]/}
  [[ -n "$condition" ]] || continue
  layers=$(layers_for "$condition")
  tag="attn_cf_${RUN_ID}_${MODEL_NAME}_${condition}_${TASK_NAME}"
  diag="$DIAG_ROOT/$MODEL_NAME/$TASK_NAME/$condition"
  done_file="$diag/.complete"
  [[ -f "$done_file" ]] && continue
  printf '%s\t%s\t%s\trunning\n' "$(date -Is)" "$condition" "$TASK_NAME" >> "$STATUS"
  set +e
  (
    export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"
    export FASTWAM_TRAJ_DIAG_DIR="$diag"
    export FASTWAM_TRAJ_SAMPLING=full
    export FASTWAM_TRAJ_COLLECT_SUCC=0
    export FASTWAM_TRAJ_COLLECT_FAIL=0
    export FASTWAM_MECHANISM_DIAG=1
    export FASTWAM_DIAG_INTERVENTION="$condition"
    export FASTWAM_DIAG_LAYERS="$layers"
    export FASTWAM_DIAG_ATTN_FRACTION="$FRACTION"
    export FASTWAM_DIAG_ATTN_SEED="$ATTN_SEED"
    python experiments/robotwin/eval_robotwin_single_yrc.py \
      "task=$TASK_CFG" "ckpt=$CKPT_DIR/checkpoints/weights/$CKPT_FILE" \
      "gpu_id=$GPU_ID" seed=42 \
      "EVALUATION.task_name=$TASK_NAME" EVALUATION.task_config=demo_randomized \
      EVALUATION.eval_num_episodes=1 EVALUATION.replan_steps=24 \
      "EVALUATION.dataset_stats_path=$CKPT_DIR/dataset_stats.json" \
      EVALUATION.policy_name=fastwam_policy_yrc \
      "+EVALUATION.results_root=$RESULT_ROOT" "+EVALUATION.ckpt_tag=$tag" \
      model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt
  ) > "$LOG_ROOT/${condition}.log" 2>&1
  rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    mkdir -p "$diag"
    touch "$done_file"
    printf '%s\t%s\t%s\tcomplete\n' "$(date -Is)" "$condition" "$TASK_NAME" >> "$STATUS"
  else
    printf '%s\t%s\t%s\tfailed_rc_%d\n' "$(date -Is)" "$condition" "$TASK_NAME" "$rc" >> "$STATUS"
    tail -80 "$LOG_ROOT/${condition}.log"
    exit "$rc"
  fi
done

python scripts/analyze_attention_counterfactual.py "$DIAG_ROOT/$MODEL_NAME/$TASK_NAME" \
  --output "$DIAG_ROOT/$MODEL_NAME/$TASK_NAME/paired_action_effects.csv"
printf 'diagnostics=%s\nlogs=%s\n' "$DIAG_ROOT" "$LOG_ROOT"
