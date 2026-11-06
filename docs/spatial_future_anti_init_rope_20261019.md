# Spatial expert 初始化 / 位置编码：两个独立消融

基座：`GridPool + predicted-future anti`（`FastWAMFutureAntiCollapseGridPoolFutureAnti`）。
MoT mask、loss、joint 训练、joint 推理、cached action 推理全部继承不变。
video 在该 mask 中不读取 spatial，因此两个改动都不会直接改变 video 流。

| Task | 唯一改动 |
|---|---|
| `robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_wan_init` | SpatialDiT 从 Wan2.2 插值初始化 |
| `robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_head_rope` | spatial token 使用与 head-video 对齐的 3D RoPE |

两个开关都在 `configs/model/fastwam_yrc_spatial_future_anti.yaml`，可通过 override 组合：
`model.spatial_dit_pretrained_path=...`、`model.spatial_rope_mode=head_aligned`。

## 1. 现状（代码核对）

- ActionDiT backbone 来自 Wan2.2 video DiT 插值（3072→1024，alpha=sqrt(3)），
  仅 `action_encoder.`/`head.` 随机；训练日志 `Loaded ActionDiT backbone ... keys=820`。
- SpatialDiT（30 层，hidden 2048）完全随机初始化，`from_pretrained` 被注释。
- SpatialDiT 每个 block 收到的 `t_mod` 恒为 0。
- SpatialDiT RoPE：`precompute_freqs_cis(head_dim, end=1)`，所有 spatial token 都是位置 0；
  `pre_dit` 还把复数表 `.to(tokens.dtype)` 转成实数（仅因为位置 0 的值是 1+0j 才不出错）。
  GridPool 也没有位置 embedding，attention 中 spatial 没有任何显式位置。

## 2. Wan 初始化（`wan_init`）

预处理（一次性）：

```bash
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
PYTHONPATH=src python scripts/preprocess_spatial_dit_backbone.py \
  --model-config configs/model/fastwam_yrc_mot_dit_perceiver_future.yaml \
  --output checkpoints/SpatialDiT_linear_interp_Wan22_alphascale_2048hdim_t0mod.pt \
  --device cpu --dtype bfloat16
```

- 每个 SpatialDiT 参数（`text_embedding.*`、`blocks.*`）取 Wan 同名参数，按 ActionDiT
  同一配方插值：逐维 1-D linear（align_corners=True）；最后一维改变时乘 `sqrt(3072/2048)`。
  测试逐元素核对与 `preprocess_action_dit_backbone.py` 的 resize 一致。
- **t_mod 折叠**：Wan block 从不在无时间调制下运行，而 SpatialDiT 的 `t_mod=0`。
  预处理先算 Wan 在 timestep 0（Wan 对干净条件帧使用的 timestep）的 `t_mod`，
  加到每个 block 的 `modulation` 再插值。宽度相同时，这使 SpatialDiT block 与
  Wan block 在 t=0 下逐元素等价（测试覆盖）。
- 注意：future spatial token 是带噪输入，但原模型对 spatial 本来就没有 timestep 条件，
  这里沿用该设计，没有新增 timestep 输入。
- 随机初始化的部分：无（GridPool 直接输出 2048 维 Omega 特征作为 hidden，没有输入投影）。
  输入分布与 Wan 的 VAE patch embedding 不同，这与 action 的情况类似。
- 加载严格检查 payload kind、结构 meta、key 集合和 shape；相对路径按仓库根目录解析。
  `skip_dit_load_from_pretrain=true`（评测配置）时不加载，权重来自完整 checkpoint。

## 3. Head-aligned RoPE（`head_rope`）

- GridPool token `(r, c)`（row-major 8×10）使用 Wan 3D RoPE 中 head-video token
  `(frame, r, c)` 的频率：current 用 latent frame 0，future 用
  `spatial_rope_future_latent_frame=2`。`robotwin_select_yrc` 的 33 是抽帧前的观测
  时刻数：`action_video_freq_ratio=4` 先取 9 帧，再由 VAE 时间下采样 4 倍得到
  3 个 latent 帧，因此最后一帧索引是 2。若修改视频采样长度/频率，需要同步设置
  此索引；运行时仍严格校验，不能删除校验来绕过错位。
- 头相机 = 12×10 复合网格顶部满宽 8×10；不对 wrist 区域做任何对应。
- 只替换 `pre_dit` 返回的 `freqs`，保持复数 dtype；tokens、`t_mod`、context 不变；
  不新增参数或 buffer（state_dict key 集合不变）。
- 训练/joint 推理时用真实 video 网格校验：每帧 token 数必须为 120，且 latent 帧数减一
  必须等于配置的 future 帧；action-only prefill（只有第一帧）跳过帧数检查——那里 future
  slot 对 action 和 current spatial 都被 mask，不影响 action 输出。
- action 用 1D RoPE、video 用 3D RoPE，两者之间的“相对位置”本来没有统一几何含义；
  本实验改变的是 spatial key 带上与同位置 video key 相同的位置旋转，以及 spatial 内部
  自注意力获得 2D 局部结构。是否被 action 利用由实验回答。

## 4. Checkpoint

- `.pt` 额外保存 `spatial_variant_meta`（spatial_init、RoPE 模式/网格/future 帧）。
- 加载时 RoPE 配置不一致直接报错（RoPE 无参数，否则会静默错配）；spatial_init 不一致只
  warning（加载的权重覆盖初始化）；没有 meta 的旧 GridPool checkpoint 视为 warm-start 并 warning。
- 读取 meta 使用 `torch.load(mmap=True)`，不重复读取整个 checkpoint。

## 5. 训练

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

bash scripts/train_spatial_future_anti.sh wan_init 8 \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_spatial_future_anti_wan_init_mix5.log 2>&1

bash scripts/train_spatial_future_anti.sh head_rope 8 \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_spatial_future_anti_head_rope_mix5.log 2>&1
```

与基座相同：5 epochs、lr 1e-4、batch/GPU 4、cosine、seed 42、从头训练。
直接对照：`GridPool + future anti`（`..._grid_pool_future_anti/2026-10-15_01-21-42`，
step_118005，尚未评测）。

## 6. 验证范围

`tests/test_spatial_future_anti.py`：RoPE 与 Wan `pre_dit` 布局逐元素一致、
rotated query 一致、只替换 freqs、复数 dtype 在 `.to(bf16)` 后保留、训练与 prefill
current freqs 相同、非法几何报错、resize 与 action 配方一致、t_mod 折叠后 block 等价、
插值/alpha 规则、payload 严格加载、mask 与基座一致及帧数校验、checkpoint meta 读写与
拒绝、Hydra compose 与 factory 参数转发。相关回归（GridPool、future anti、VS position）
30 项同时通过。

未验证：完整模型 GPU smoke（显存/吞吐）、多卡 ZeRO、真实 Wan payload 加载到完整模型、
RoboTwin 成功率。

## 7. 2026-10-21 首步失败修复

失败运行：`spatial_future_anti_head_rope/2026-10-21_12-58-27`。
`fastwam_spatial_future_anti_head_rope_mix5.log` 的首个模型异常是：

```text
ValueError: spatial_rope_future_latent_frame=8 but the video has 3 latent frames (last index 2).
```

原因是此前把 `num_frames=33` 当成直接送入 VAE 的视频帧数，漏掉 dataset 的
`action_video_freq_ratio=4` 抽帧。修复仅在 `head_rope` model 配置中显式设为 2；
保留通用模块默认值、`wan_init`、旧 checkpoint 元数据和帧数校验。
新增回归同时 compose 实际 train/val 配置，检查 33→9→3、训练/joint mask、
action-only prefill，以及 current/future spatial RoPE 与对应 video 位置逐元素一致。
旧的索引 8 在此数据配置下仍应报错。

末尾 NCCL Abort/ChildFailedError 是各 rank 因这个 ValueError 退出后的连带信息。
原日志和失败运行目录保留；重新启动可用原命令，建议另存 `_retry` 日志。
