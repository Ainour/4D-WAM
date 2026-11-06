# 同位置 Video–Spatial 交互：Mask / Pair 两个独立实验

## 研究问题与共同基座

当前 Future-Anticollapse 的 video 只读 video，spatial-current 只读自己；
action 同时读第一帧 video 和 spatial-current。新实验检验：让两种当前帧
表示先在对应位置交换信息，能否改善后续 action 对 spatial 的读取。

两版继承 `GridPool + future anti`，不修改任何旧模型、factory、配置或评测脚本。
Omega `24×32 → adaptive average pooling → 8×10`；对应第一帧 video
`12×10` 顶部 head-camera `8×10`。只给这 80 对位置增加直接交互，wrist、
video future 和 spatial future 不参与新增对应分支。future 仍按基础模型训练。

Video hidden 3072、spatial hidden 2048，通过原有专家 Q/K/V 映射到
`24 heads × 128 head_dim = 3072` 的公共 attention 空间，然后通过各自的原有
output projection 回到各自 hidden 维度。没有新增 feature projector 或 FFN。

所有新增对应运算都复用 **native post-RMSNorm/post-RoPE Q/K**。
两版不额外改变位置编码，便于对比归一化方式。但 video/spatial 的原生 RoPE
定义可能不同，这是实验设计的限制，不能宣称已做到精确像素或语义对齐。
GridPool 只提供网格锚点对应，编码器感受野、裁剪和全局上下文仍可能有差别。

## 方案一：`vs_position_mask`

每个启用层只增加以下 mask 元素：

```text
video_head[i] query → spatial_current[i] key
spatial_current[i] query → video_head[i] key
```

其余 mask 不变，原生 softmax 联合归一化所有允许的 key。
没有新增可训练参数；加载基座后立即改变注意力，因此不声称函数等价 warm-start。

本版验证：仅补上直接对应连接，是否已经足够。

## 方案二：`vs_position_pair`

原生 MoT mask/attention 保留，在同一层的相同 Q/K/V 上额外做位置独立的
`2×2` 模态 softmax，行、列顺序均为 `[video, spatial]`：

```text
P_i = softmax([qv_i, qs_i] @ [kv_i, ks_i]^T / sqrt(head_dim))

delta_video_i   = tanh(g_video)   * P_i[v,s] * (value_s_i - value_v_i)
delta_spatial_i = tanh(g_spatial) * P_i[s,v] * (value_v_i - value_s_i)
```

这等于 `gate * (pair_readout - self_value)`，避免在已有 self-attention 外
再无条件叠加一条重复 self-read。delta 加在对应专家的 mixed-attention 输出上，
随后通过原有 output projection、DiT modulation gate、FFN 更新 hidden states。

每层、每个 head、每个方向有一个独立 tanh gate，默认零初始化。
30 层 × 24 heads × 2 方向 = **1,440** 个新增参数。gate 可以为负，因而它是
有符号残差系数，不是概率；只有 `P_i` 是归一化模态权重。

零 gate 时整个新分支严格不改变 **相同 GridPool + future anti 基座** 的函数。
不宣称它等价于 128-latent Perceiver baseline。

此版是共享 Q/K/V 的并行 attention 分支，不是在空间 attention 后重算一套
Q/K/V 的完整串行 ST-Transformer。新增交互在第 l 层更新 V/S hidden states，
**第 l+1 层 action** 才能通过更新后的 K/V 读取变化。最终层交互不直接影响
本次 action 输出，但可影响 video/spatial 的训练输出。

## 训练配置

两个 task 除 mechanism 外保持相同：5 epochs，lr=1e-4，batch/GPU=4，
8 workers，cosine scheduler，gradient_accumulation_steps=1，默认从头训练。
本任务不启动 GPU 训练，也不对比不同 checkpoint step。

默认全部层启用。可显式限制层，例如：

```bash
model.vsp_layers='[6,7,8,11,12]'
```

单方向消融：

```bash
# 只让 spatial 读取 video；video 不接收 spatial。
model.vsp_video_from_spatial=false
model.vsp_spatial_from_video=true
```

默认开启的 future anti-loss 沿用基座：

```text
lambda_spatial_future_diversity = 0.1
lambda_spatial_future_variance  = 0.05
spatial_future_variance_target  = 1.0
use_spatial_future_cosine       = false
```

它们作用于 reconstructed predicted-clean future，新增交互没有引入额外监督 loss。

## 启动命令

在已有 `fastwam-vggt-omega` 环境中执行。以下是两次独立训练命令；不要在同一
组已占满的 8 张 GPU 上同时启动。需要并发时自行指定互不冲突的 GPU 和端口。

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

bash scripts/train_vs_position.sh mask 8 \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_vs_position_mask_mix5.log 2>&1
```

```bash
bash scripts/train_vs_position.sh pair 8 \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_vs_position_pair_mix5.log 2>&1
```

对应的完整 task 名为：

- `robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_vs_position_mask`
- `robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_vs_position_pair`

## Cache、推理和诊断

新增运算同时覆盖 joint forward 和 video/spatial prefill；action-only denoising
继续读取同一套逐层 K/V cache，不额外重复融合，也不改变 A→S/A→V mask。
每次 build_attention_mask 重设布局、清空上一观测的诊断。没有用于计算的
跨 episode feature cache；现有 infer_action 每次仍重新执行 prefill。

`vsp_collect_diagnostics=true` 时记录逐层：

- 两方向跨模态读取权重。
- Attention entropy/top1 mass。mask 版按完整原生 softmax，pair 版按两个模态计算；
  两种 entropy 的候选集合不同，不能直接比较其绝对值。
- mask 版 cross-value contribution RMS；pair 版 gated exchange RMS。
  两者均在原有专家 output projection/DiT gate **之前**统计，不能当作最终 hidden delta。
- pair 版各方向 gate 均值/方差。

mask 版诊断需额外重算选定 query 行的权重，会增加训练开销；可使用
`model.vsp_collect_diagnostics=false` 关闭诊断，不改变模型计算结果。

现有 recorder 返回字典增加 `vsp_attention`、`vsp_gates`、
`vsp_contribution_rms_by_position` 等字段。cached action recorder 附带的是同一
观测 prefill 的模态交互，不冒充每个 denoise step 重算的 attention。

也可在模型推理后取原始可视化数据：

```python
maps = model.position_diagnostics()  # 按 layer，CPU detached tensors
# maps[layer]["vsp_attention"]: [B, heads, 80, 2, 2]
# 可 reshape 80 → 8×10 后画两个方向的 cross-mass map。
```

mask 版上述 2×2 是从 joint softmax 截取的子矩阵，行和通常小于 1；
pair 版是完整的二模态分布，行和为 1。原有网页/heatmap renderer 不会自动
绘制新增字段；没有修改已有可视化脚本。持久化时遵循 NAS staging → OSS 规则。

## Checkpoint 与隔离

新文件使用独立 factory，没有编辑共享 runtime、MoT 或历史 variant。
Checkpoint 中保存可训练 gates 及机制/grid/方向/层的签名。
同 variant 严格 resume；不同 mode 或不同对应布局直接报错。
允许兼容的 GridPool checkpoint warm-start，并明确跳过旧 optimizer state；
拒绝静默丢弃 learned Perceiver 权重。

## 验证范围

测试覆盖：mask 精确对应、未修改输入 mask、零 gate 恒等、多层真实 MoT 的
joint/prefill+cached 一致性、不同 hidden widths、future/action 无泄漏、
梯度与 gradient checkpointing、单方向开关、诊断 reset、严格 checkpoint
resume / warm-start / 拒绝不兼容、Hydra compose 和 future anti-loss 开启。

CPU 小张量测试不等于真实大模型 GPU smoke，更不等于 RoboTwin 成功率。
尚未启动正式训练或评测。

2026-10-18 验证结果：新模块 23 项测试，以及 GridPool、future anti、AS Copy、
VS key alignment 的 21 项相关回归，共 **44 passed**。其中包括完整训练视频
与仅当前帧 prefill 的 action 输出一致性，以及 Hydra factory 参数实际转发。
Python 编译、shell 语法、Hydra compose 和 `git diff --check` 均通过。

使用 `fastwam-vggt-omega` 的 Python/PyTorch；该环境没有 pytest，因此测试进程
仅将已有 `fastwam-eval` 环境的 site-packages 追加到搜索路径以提供测试工具，
并关闭 pytest 插件自动加载。没有安装依赖或修改环境。CUDA 初始化返回 error 304，
所以没有完成真实大模型 GPU smoke；测试计算均在 CPU 上运行。
