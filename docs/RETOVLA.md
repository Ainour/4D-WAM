# FastWAM × RetoVLA（独立变体，不改现有 MoT / register_perceiver）

## 做法

- **spatial**：只用 `Perceiver(patches)`（不再把 register 硬拼进 spatial）
- **registers**：经 `RetoVLARegisterInjector` 压成 K 个 scene token，再按层生成  
  `σ(g) · K_reg / V_reg`，只给 **Action** 的 mixed attention 用（无 register query）

## 新增文件

```
src/fastwam/models/wan22/
  yrc_retovla_register_injector.py   # injector + mask helpers
  yrc_mot_retovla.py                 # MoT 子类（可选 register_kv_provider）
  yrc_fastwam_vggt_mot_dit_perceiver_retovla.py
  yrc_retovla_factory.py             # Hydra 入口（不改 yrc_runtime）

configs/model/fastwam_yrc_mot_dit_perceiver_retovla.yaml
configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_retovla.yaml
```

## 训练

```bash
cd /mnt/data/nas/yangrc/project/FastWAM
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_retovla
```

可选 override：

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_retovla \
  model.retovla_num_registers=2 \
  model.retovla_gate_init=0.0 \
  model.spatial_perceiver_num_latents=128
```

log 里多一个 `retovla_gate`（σ(g)）。

## 说明

- 现有 `yrc_mot.py` / `*_register_perceiver.py` **未改**
- 需要 VGGT-Omega（有 camera+register+patch 布局）
- 从旧 register_perceiver ckpt 热启时，injector 是新模块（`strict=False` 可加载 mot/perceiver）
