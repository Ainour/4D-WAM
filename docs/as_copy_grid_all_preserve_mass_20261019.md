# AS Copy Grid: all layers with native spatial mass preserved

Independent experiment `as_copy_grid_all_preserve_mass` reuses the existing
middle-copy implementation and factory. Its model config changes only
`as_copy_middle_layers` to all 30 zero-based indices, 0–29. Its task inherits the
middle task, including training settings and loss weights. No old defaults or
code paths change. This is an AS Copy ablation, not an EMA variant.

For every batch/head/action query, compute native joint attention with A→S
enabled. Let `m_s = sum(P_native(A→spatial_current))` and
`p_v = normalize(P_native(A→head_video))`. Use
`P_effective = P_native_AS + alpha * (m_s * p_v - P_native_AS)` with `alpha=1`.
Replace only the spatial-current value contribution. Video/action contributions
and non-action output rows keep their native values. Spatial-current mass is
preserved rather than replaced by head-video mass, unlike the old all-layer
`as_copy_grid` experiment. Both spatial and head-video use matching 8×10 grids.

The same operator handles joint and cached action-only attention. Checkpoint
structure, recorder fields (`as_middle_copy_*`) and metric names are inherited
from middle-copy; these names do not imply that only middle layers are active.
Use this new task/model config for evaluation and resume so all 30 layers are
restored; do not select the old all-layer or default middle task for these weights.

## Launch

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_as_copy_grid_all_preserve_mass_mix5.log 2>&1
```

The existing completed middle checkpoint used layers `[6,7,8,9,10,11,12,13,14,15]`.
The source middle config now defaults to `[6,7,8,11,12]`. For a new matched run
against the historical layer range, use the middle task with
`model.as_copy_middle_layers='[6,7,8,9,10,11,12,13,14,15]'`. Keep data, initialization,
seed, training budget and evaluation protocol identical. Historical results may
also reflect code revisions; rerunning the middle control with current code is
the strongest layer-only comparison. This variant inherits middle's original
losses and does not add the newer predicted-clean future anti-loss or EMA loss.

Tests: configuration equality except layer coverage; all 30 layers against an
explicit attention oracle; native spatial mass; unchanged non-action rows;
joint/cached equivalence; alpha-zero native equivalence; Q/K/V gradients. These
small CPU tests do not constitute a full-size GPU training or RoboTwin evaluation.
