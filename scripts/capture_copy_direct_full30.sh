#!/usr/bin/env bash
# Complete the all-layer numeric capture for variants previously sampled only
# at copy-active or hand-picked layers. Output remains isolated from old runs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=/mnt/data/nas/yangrc/miniconda/envs/fastwam-eval-robotwin-fix-clone-vggt-omega/bin/python
CKPT_ROOT=/mnt/data/oss/data/ckpt/fastwam
OUT="$ROOT/diag_out/selected_action_attention_20261023/full30_captures"
TASK_PREFIX=robotwin_uncond_3cam_384_1e-4_select_yrc_

SPECS=(
  'as_copy_grid_middle|mot_dit_perceiver_future_as_copy_grid_middle|80'
  'as_copy_perceiver|mot_dit_perceiver_future_as_copy_perceiver|128'
  'video_guided_raw_omega_direct|mot_dit_video_guided_raw_omega_direct|80'
)
mkdir -p "$OUT"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r name suffix latents <<< "$spec"
  cfg="${TASK_PREFIX}${suffix}"
  target="$OUT/$name"
  model_overrides=()
  if [[ "$name" == as_copy_grid_middle ]]; then
    # This checkpoint's saved training config used layers 6–15. The current
    # task YAML lists only five layers, so an explicit override is required.
    target="$OUT/${name}_training_layers"
    model_overrides=(--model-override 'model.as_copy_middle_layers=[6,7,8,9,10,11,12,13,14,15]')
  fi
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
    "${model_overrides[@]}" \
    --vis-steps 9 --vis-layers "$(seq -s, 0 29)" \
    --out-dir "$target" --vis-tag "${name}_full30" \
    > "$OUT/${name}.log" 2>&1; then
    echo "DONE $name"
  else
    echo "FAILED $name (see $OUT/${name}.log)"
  fi
done
"$PYTHON" "$ROOT/scripts/render_selected_action_attention.py"
