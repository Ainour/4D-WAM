# FastWAM × Seeker / AVA（分开两个变体）

两个独立改动，互不绑定：

| 变体 | 做什么 | 入口 |
|------|--------|------|
| **Seeker** | 用任务文本 + proprio 生成 query，迭代 refine 后再做 Perceiver | `future_seeker` |
| **AVA** | 用历史 recurrent + 语言给 VGGT patch 打软权重，再进标准 Perceiver | `future_ava` |

都挂在 `future_anticollapse` 之上；**没有**物体框 / gaze 标注。

## 新增文件

```
src/fastwam/models/wan22/
  yrc_spatial_focus_seeker.py
  yrc_spatial_focus_ava.py
  yrc_fastwam_vggt_mot_dit_perceiver_future_seeker.py
  yrc_fastwam_vggt_mot_dit_perceiver_future_ava.py

configs/model/
  fastwam_yrc_mot_dit_perceiver_future_seeker.yaml
  fastwam_yrc_mot_dit_perceiver_future_ava.yaml

configs/task/
  robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_seeker.yaml
  robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_ava.yaml

scripts/train_seeker.sh
scripts/train_ava.sh
scripts/eval_seeker_or_ava.sh
```

## 训练

```bash
cd /mnt/data/nas/yangrc/project/FastWAM

# Seeker（8 卡示例）
bash scripts/train_seeker.sh 8

# AVA
bash scripts/train_ava.sh 8

# 可选：改 latent 数 / 从 anticollapse ckpt 热启（新模块 strict=False 加载）
bash scripts/train_seeker.sh 8 model.spatial_perceiver_num_latents=128
bash scripts/train_ava.sh 8 resume=/path/to/anticollapse_or_self.pt
```

等价 Hydra：

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_seeker

bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_ava
```

## 评测

```bash
# Seeker ckpt
bash scripts/eval_seeker_or_ava.sh /path/to/seeker_ckpt.pt seeker

# AVA ckpt
bash scripts/eval_seeker_or_ava.sh /path/to/ava_ckpt.pt ava

# 只跑某几个 task 等，后面跟 hydra override
bash scripts/eval_seeker_or_ava.sh /path/to/ava_ckpt.pt ava \
  MULTIRUN.task_names='[move_stapler_pad,place_can_basket]'
```

AVA 在每个 episode `reset()` 时会清掉 recurrent state（`reset_ava_state`）。

## 指标

训练 log 额外字段：

- Seeker: `metric_seeker_attn_entropy`
- AVA: `metric_ava_weight_mean`, `metric_ava_weight_entropy`
