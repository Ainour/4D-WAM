#!/usr/bin/env bash
# Capture one fixed RoboTwin observation for as-copy-era checkpoints without NPZs.
# The postprocessor chooses important layers independently for video and spatial.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=/mnt/data/nas/yangrc/miniconda/envs/fastwam-eval-robotwin-fix-clone-vggt-omega/bin/python
CKPT_ROOT=/mnt/data/oss/data/ckpt/fastwam
OUT="$ROOT/diag_out/selected_action_attention_20261023/captures"
TASK_PREFIX=robotwin_uncond_3cam_384_1e-4_select_yrc_

# name|Hydra task suffix|latents override (used only when task has this field)
SPECS=(
  'raw_omega_future|mot_dit_raw_omega_future|64'
  'raw_omega_future_no_vs|mot_dit_raw_omega_future_no_vs|64'
  'raw_omega_current|mot_dit_raw_omega_current|64'
  'grid_pool_future_anti|mot_dit_perceiver_future_anticollapse_grid_pool_future_anti|80'
  'video_guided_raw_omega_direct_future_anti|video_guided_raw_omega_direct_future_anti|80'
  'conv_spatial_future|mot_dit_conv_spatial_future|64'
  'spatial_future_anti_head_rope|spatial_future_anti_head_rope|80'
  'spatial_future_anti_wan_init|spatial_future_anti_wan_init|80'
  'candidate_ema|candidate_ema|80'
  'multiscale_deformable_fusion|multiscale_deformable_fusion|128'
  'spatial_future_anti_spatial_query|spatial_future_anti_spatial_query|80'
  'multiscale_deformable_fusion_full30|multiscale_deformable_fusion|128'
)

mkdir -p "$OUT"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r name suffix latents <<< "$spec"
  cfg="${TASK_PREFIX}${suffix}"
  target="$OUT/$name"
  if [[ -f "$target/summary.json" ]]; then
    echo "SKIP $name: complete summary already exists"
    continue
  fi
  shopt -s nullglob
  candidates=("$CKPT_ROOT/$cfg"/*/checkpoints/weights/step_*.pt)
  shopt -u nullglob
  if ((${#candidates[@]} == 0)); then
    echo "MISSING_CHECKPOINT $name $cfg"
    continue
  fi
  IFS=$'\n' sorted=($(printf '%s\n' "${candidates[@]}" | sort -V))
  unset IFS
  ckpt="${sorted[${#sorted[@]}-1]}"
  run_dir="${ckpt%/checkpoints/weights/*}"
  stats="$run_dir/dataset_stats.json"
  if [[ ! -f "$stats" ]]; then
    echo "MISSING_STATS $name $stats"
    continue
  fi
  echo "START $name $ckpt"
  if "$PYTHON" "$ROOT/scripts/diag_trained_anticollapse_attn.py" \
    --tasks hanging_mug --ckpt "$ckpt" --stats "$stats" \
    --task-cfg "$cfg" --latents "$latents" \
    --vis-steps 9 --vis-layers "$(seq -s, 0 29)" \
    --out-dir "$target" --vis-tag "${name}_selected_capture" \
    > "$OUT/${name}.log" 2>&1; then
    echo "DONE $name"
  else
    echo "FAILED $name (see $OUT/${name}.log)"
  fi
done
"$PYTHON" "$ROOT/scripts/render_selected_action_attention.py"
