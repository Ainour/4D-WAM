#!/usr/bin/env bash
# Replay one collected simulator seed under one diagnostic condition.
set -euo pipefail
if [[ $# -ne 5 ]]; then
  echo "Usage: $0 MODEL TASK DOMAIN SIMULATOR_SEED CONDITION" >&2
  exit 2
fi
MODEL=$1 TASK_NAME=$2 DOMAIN=$3 SIM_SEED=$4 CONDITION=$5
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

GPU_ID=${GPU_ID:-0}
RUN_ID=${RUN_ID:-20261010_ckpt_diagnostic}
INFERENCE_STEPS=${INFERENCE_STEPS:-10}
FRACTION=${FRACTION:-0.1}
ATTN_SEED=${ATTN_SEED:-20261010}
RESULTS_ROOT=${RESULTS_ROOT:-/mnt/data/oss/data/evaluate_results/robotwin}
OUT_ROOT=${OUT_ROOT:-$RESULTS_ROOT/ckpt_diagnostic_paired_$RUN_ID}

case "$MODEL" in
  baseline)
    TASK_CFG=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse
    CKPT_DIR=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/2026-09-08_14-56-47
    VIDEO_LAYERS=6,7,8,11,12; SPATIAL_LAYERS=0,26,27,28,29
    EXTRA=model.spatial_perceiver_num_latents=128 ;;
  cross_modal_prediction)
    TASK_CFG=robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction
    CKPT_DIR=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02
    VIDEO_LAYERS=8,10,11,12,13; SPATIAL_LAYERS=0,25,27,28,29; EXTRA= ;;
  complementary_omega_v1)
    TASK_CFG=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega
    CKPT_DIR=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega/2026-09-30_11-30-46
    VIDEO_LAYERS=all; SPATIAL_LAYERS=all; EXTRA= ;;
  sidecar_v2)
    TASK_CFG=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar
    CKPT_DIR=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21
    VIDEO_LAYERS=all; SPATIAL_LAYERS=all; EXTRA= ;;
  *) echo "Unknown model: $MODEL" >&2; exit 2 ;;
esac

case "$CONDITION" in
  attn_*_video) LAYERS=$VIDEO_LAYERS ;;
  attn_*_spatial) LAYERS=$SPATIAL_LAYERS ;;
  attn_identity) LAYERS=${IDENTITY_LAYERS:-$VIDEO_LAYERS} ;;
  none|zero_residual) LAYERS=${DIAG_LAYERS:-0,14,29} ;;
  *) echo "Unsupported condition: $CONDITION" >&2; exit 2 ;;
esac
[[ $LAYERS != all || $CONDITION != attn_identity ]] || LAYERS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29

FINAL="$OUT_ROOT/$MODEL/$TASK_NAME/$DOMAIN/seed$SIM_SEED/$CONDITION"
[[ -f "$FINAL/.complete" ]] && exit 0
export FASTWAM_EVAL_START_SEED="$SIM_SEED"
export FASTWAM_TRAJ_DIAG_DIR="$FINAL"
export FASTWAM_TRAJ_SAMPLING=full
export FASTWAM_TRAJ_COLLECT_SUCC=0 FASTWAM_TRAJ_COLLECT_FAIL=0
export FASTWAM_QK_STATS=${QK_STATS:-0}
if [[ "$FASTWAM_QK_STATS" == "1" ]]; then
  export FASTWAM_QK_STATS_DIR="$FINAL"
fi
export FASTWAM_MECHANISM_DIAG=1 FASTWAM_DIAG_INTERVENTION="$CONDITION"
export FASTWAM_DIAG_LAYERS="$LAYERS" FASTWAM_DIAG_ATTN_FRACTION="$FRACTION"
export FASTWAM_DIAG_ATTN_SEED="$ATTN_SEED"
export FASTWAM_LOCAL_RESULTS_ROOT=${FASTWAM_LOCAL_RESULTS_ROOT:-/mnt/data/nas/yangrc/tmp/robotwin_eval_results}
export FASTWAM_CHECKPOINT_LOAD_CPU=${FASTWAM_CHECKPOINT_LOAD_CPU:-1}
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/checkpoints"

args=(python experiments/robotwin/eval_robotwin_single_yrc.py
  "task=$TASK_CFG" "ckpt=$CKPT_DIR/checkpoints/weights/step_118005.pt"
  "gpu_id=$GPU_ID" seed=42 "EVALUATION.task_name=$TASK_NAME"
  "EVALUATION.task_config=$DOMAIN" EVALUATION.eval_num_episodes=1
  "EVALUATION.num_inference_steps=$INFERENCE_STEPS"
  "EVALUATION.dataset_stats_path=$CKPT_DIR/dataset_stats.json"
  EVALUATION.policy_name=fastwam_policy_yrc EVALUATION.replan_steps=24
  "+EVALUATION.results_root=$RESULTS_ROOT"
  "+EVALUATION.ckpt_tag=diag_${RUN_ID}_${MODEL}_${TASK_NAME}_${DOMAIN}_seed${SIM_SEED}_${CONDITION}"
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt)
[[ -n "$EXTRA" ]] && args+=("$EXTRA")
"${args[@]}"
mkdir -p "$FINAL"
touch "$FINAL/.complete"
