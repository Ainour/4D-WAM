# Spatial tokenization ablation

Both variants keep Wan's native VAE plus `Conv3D(1,2,2)` video tokenizer and
the existing spatial-future flow-matching objective. They change only the
tokenizer applied to frozen VGGT-Omega patches. Existing experiment classes
and runtime factories are untouched.

| Task | Current tokens | Future tokens | Spatial tokenizer |
|---|---:|---:|---|
| `..._raw_omega_future` | 768 | 768 | Identity over the `24x32` Omega grid |
| `..._conv_spatial_future` | 192 | 192 | Shared `Conv3D(1,2,2)`, `24x32 -> 12x16` |

The same tokenizer instance encodes current and last-frame future targets.
Action attends current spatial tokens only, while future tokens retain the
existing prediction mask, flow loss, and predicted-clean diversity/variance
regularizers (`0.1` and `0.05`).

The Conv3D tokenizer is initialized as a per-channel `2x2` local average. It is
a full dense convolution and becomes learnable immediately. Its geometric
output-to-input receptive-field map is returned to the existing attention
visualizer. Raw Omega returns an identity token-to-patch map.

## Training

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_raw_omega_future \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline

bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_conv_spatial_future \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline
```

Raw Omega starts with `batch_size=1`, gradient accumulation `4`, and mixed
attention checkpointing because current plus future contribute 1536 spatial
tokens. Conv-Spatial retains `batch_size=4`. A real GPU memory smoke test is
required before committing a long Raw Omega run.

Checkpoint metadata records the tokenizer kind, input grid, and token count.
An exact same-variant resume restores tokenizer and optimizer state. Older or
different variants warm-start MoT weights but intentionally skip incompatible
tokenizer and optimizer states.
