#!/usr/bin/env bash
# Paired single-seed local-position sensitivity diagnostic on a frozen checkpoint.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
GPU_ID=${GPU_ID:-0}
TASK_NAME=${TASK_NAME:-open_microwave}
DOMAIN=${DOMAIN:-demo_randomized}
SIM_SEED=${SIM_SEED:-20261021}
POLICY_SEED=${POLICY_SEED:-42}
INFERENCE_STEPS=${INFERENCE_STEPS:-10}
OUT_ROOT=${OUT_ROOT:-/mnt/data/nas/yangrc/tmp/spatial_position_shift_${RUN_ID}}
RESULTS_ROOT=${RESULTS_ROOT:-/mnt/data/nas/yangrc/tmp/robotwin_eval_results}

TASK_CFG=${TASK_CFG:-robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction}
CKPT_DIR=${CKPT_DIR:-/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02}
CKPT_FILE=${CKPT_FILE:-step_118005.pt}
MODEL_NAME=${MODEL_NAME:-cross_modal_prediction}
STATS=${STATS:-$CKPT_DIR/dataset_stats.json}
CKPT=$CKPT_DIR/checkpoints/weights/$CKPT_FILE

[[ -f "$CKPT" ]] || { echo "Checkpoint not found: $CKPT" >&2; exit 2; }
[[ -f "$STATS" ]] || { echo "Dataset stats not found: $STATS" >&2; exit 2; }

mkdir -p "$OUT_ROOT" "$RESULTS_ROOT"
STATUS="$OUT_ROOT/status.tsv"
[[ -s "$STATUS" ]] || printf 'condition\tdy\tdx\tstatus\n' > "$STATUS"

run_condition() {
  local condition=$1 dy=$2 dx=$3
  local final="$OUT_ROOT/$condition"
  local log="$OUT_ROOT/$condition.log"
  if [[ -f "$final/.complete" ]]; then
    return
  fi
  printf '%s\t%s\t%s\trunning\n' "$condition" "$dy" "$dx" >> "$STATUS"
  set +e
  (
    export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"
    export FASTWAM_EVAL_START_SEED="$SIM_SEED"
    export FASTWAM_TRAJ_DIAG_DIR="$final"
    export FASTWAM_TRAJ_SAMPLING=full
    export FASTWAM_TRAJ_COLLECT_SUCC=0 FASTWAM_TRAJ_COLLECT_FAIL=0
    export FASTWAM_ATTN_VIS_DIR="$final/attn"
    export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY=1
    export FASTWAM_MECHANISM_DIAG=1
    export FASTWAM_DIAG_INTERVENTION=none
    export FASTWAM_RAW_POSITION_GRID=24,32
    export FASTWAM_CHECKPOINT_LOAD_CPU=1
    if [[ "$condition" != identity ]]; then
      export FASTWAM_DIAG_INTERVENTION=spatial_raw_shift
      export FASTWAM_RAW_POSITION_SHIFT="$dy,$dx"
    fi
    python experiments/robotwin/eval_robotwin_single_yrc.py \
      "task=$TASK_CFG" "ckpt=$CKPT" "gpu_id=$GPU_ID" "seed=$POLICY_SEED" \
      "EVALUATION.task_name=$TASK_NAME" "EVALUATION.task_config=$DOMAIN" \
      EVALUATION.eval_num_episodes=1 "EVALUATION.num_inference_steps=$INFERENCE_STEPS" \
      EVALUATION.policy_name=fastwam_policy_yrc EVALUATION.replan_steps=24 \
      "EVALUATION.dataset_stats_path=$STATS" "+EVALUATION.results_root=$RESULTS_ROOT" \
      "+EVALUATION.ckpt_tag=spatial_pos_${RUN_ID}_${MODEL_NAME}_${condition}_${TASK_NAME}" \
      model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt
  ) > "$log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    mkdir -p "$final"
    touch "$final/.complete"
    printf '%s\t%s\t%s\tcomplete\n' "$condition" "$dy" "$dx" >> "$STATUS"
  else
    printf '%s\t%s\t%s\tfailed_rc_%d\n' "$condition" "$dy" "$dx" "$rc" >> "$STATUS"
    tail -100 "$log"
    exit "$rc"
  fi
}

# Toroidal one-patch shifts preserve every raw feature vector and the global
# feature distribution, while moving its association to the 24x32 grid site.
run_condition identity 0 0
run_condition right_1 0 1
run_condition left_1 0 -1
run_condition down_1 1 0
run_condition up_1 -1 0

python scripts/analyze_spatial_position_shift.py "$OUT_ROOT" \
  --output "$OUT_ROOT/paired_action_effects.csv"
printf 'diagnostics=%s\nlogs=%s\n' "$OUT_ROOT" "$OUT_ROOT"
