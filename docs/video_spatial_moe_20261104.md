# Video / spatial MoE：两个融合顺序实验

## 目的与状态

解决 spatial 有时应使用自己的位置、而不是完全复制 video attention 的问题。
两个独立 task/factory；旧 Preserve-mass、head-MoE、dynamic-α 默认行为不变。
本轮实现并验证 CPU 数值和生命周期；当前环境 NVIDIA 驱动不可用，尚未训练、
尚无 RoboTwin success rate，也不能据此声称优于 Preserve-mass。

这里的“像素”指对应图像区域的 **8×10 token 网格**，不是原始 RGB 像素。
每层使用投影、位置编码后的 K/V；只融合第一帧 head camera 与 current spatial。
Wan 为 12×10，上方 8×10 对应 head；下方 wrist 不与 Ω 做伪对应。

## 1. `vs_pixel_moe`：先在位置上融合，再由 action 读取

对每个原始 head h、每个对应位置 i，建立 2 个 video 专家和 2 个 spatial 专家。
每个专家有独立残差 key/value 投影：

```
K_e(i) = K_modality(i) + K_modality(i) W^K_e
V_e(i) = V_modality(i) + V_modality(i) W^V_e
g(i) = softmax(router([LN(K_video(i)), LN(K_spatial(i))]) / temperature)
K_fused(i) = sum_e g_e(i) K_e(i)
V_fused(i) = sum_e g_e(i) V_e(i)
p_fused = softmax(Q_action K_fused^T / sqrt(head_dim))
read = (m_head_video + m_spatial) * p_fused @ V_fused
```

router 在 action attention 之前融合 K/V，不依赖 action query。
用 read **替换**原 action 的 head-video 和 current-spatial 两部分读出，
保留 wrist、action self 和其他未替换项。没有在融合读出外重复添加 head-video。
质量预算来自原生 joint attention 两路质量之和；因此不是重新学习全部跨模态总质量。

单个 fused memory 要求 action mask 对每对 head-video/spatial 位置的可见性相同；
标准配置满足此条件，不匹配会报错。两路均不可见时输出零、不产生 NaN。
这个实验改变了空间表示和读取位置，其收益不能单独归因于 router。

## 2. `vs_attention_moe`：先各自定位，再路由 attention 专家

每个原始 output head 有 2 个 video 引导 query 专家和 2 个 spatial 自主 query 专家：

```
Q_e = Q_action + Q_action W^Q_e
p_video,e = softmax(Q_e K_head_video^T / sqrt(head_dim))
p_spatial,e = softmax(Q_e K_spatial^T / sqrt(head_dim))
g(action,h) = softmax(router([LN(Q_action), LN(native_video_read),
                             LN(native_spatial_read)]) / temperature)
p = sum_e g_e p_e
read = m_spatial * p @ V_spatial
```

两类专家读取同一 V_spatial，区分的是 **位置从哪里来**。
video 引导专家只在两模态共同可见位置寻址；若没有共同位置，则回退到对应 spatial 专家。
spatial 专家的 softmax 独立计算，不乘 video prior；能选择 video 未关注的位置。
只替换 current spatial 读出，原 video（含 wrist）和 action-self 贡献保留。
每个原始 head 的 spatial 总质量保持原值。

默认每个 head 有 4 个独立 query 投影，不是对两个固定分布换名做 α 插值。
如果设置每模态 1 专家，并固定 query 残差为零，只剩两个候选时，融合公式确实
退化为 headwise dynamic-α；单独设置初始化 std=0 并不会冻结投影。

## 共同设置与训练含义

| 参数 | 默认 | 语义 |
|---|---:|---|
| `vs_moe_experts_per_modality` | 2 | 每个原 head、每模态的专家数，正整数 |
| `vs_moe_temperature` | 1.0 | router softmax 温度，有限正数 |
| `vs_moe_init_std` | 0.01 | 残差投影/router 权重 std 乘 sqrt(输入宽度) 后的值，有限非负 |
| `vs_moe_init_checkpoint` | null | 显式 Preserve-mass 权重热启；不是精确 resume |

本版是 **dense soft MoE**，全部专家参与计算，不宣称稀疏计算提速。
router 初始接近均匀；独立小随机投影打破专家对称性，所有专家均有梯度。
原 action/video/spatial/anticollapse loss 不变，无新增 balance/entropy loss，
不强迫每个模态使用量相等；没有 bbox/gaze 监督或 detach 专家梯度。
这不能保证训练中不会偏向单一模态，需看按层路由与实际读出贡献。

24 heads × 128 head_dim × 30 层、每模态 2 专家时，新增参数：
pixel 95,112,000；attention 48,294,720。不包含原 backbone。
两版参数量不同，不能将比较结果视为严格等容量消融。
像素融合可压缩/丢失模态私有信息，attention 版则保留原 video 路径；两者各有代价。

**两版初始化均不严格等价于 Preserve-mass**，即使残差初始化为零也如此。
第一版从接近均匀的 K/V 融合开始；第二版从接近 video/native spatial 混合开始。
Preserve-mass checkpoint 的 native spatial 条件分布不一定已足够好，需训练自主专家。

## 训练命令

激活项目训练环境后，在仓库根目录：

```bash
# 1. 位置先融合
bash scripts/train_video_spatial_moe.sh pixel 8 42

# 2. attention 专家先独立定位
bash scripts/train_video_spatial_moe.sh attention 8 42
```

热启：将实际的原始 Preserve-mass checkpoint 路径填入下面的变量。

```bash
preserve_ckpt=/path/to/original_run/checkpoints/weights/step.pt
bash scripts/train_video_spatial_moe.sh pixel 8 42 \
  "model.vs_moe_init_checkpoint=$preserve_ckpt"
bash scripts/train_video_spatial_moe.sh attention 8 42 \
  "model.vs_moe_init_checkpoint=$preserve_ckpt"
```

要求原始 `run/config.yaml` 存在，并验证 all-layer grid copy、scale=1 和几何。
所有已有组件的 key/shape 在写入前检查；只允许新专家/signature 缺失。
不加载旧 optimizer/step，日志列出预期缺失键；新专家重新初始化。
两实验使用同一 source、seed、数据和预算以便比较；可同时保留原 Preserve-mass 对照。

同变体加载使用 `resume=/path/to/same_variant.pt`（项目 `.pt` 为权重加载，
完整训练状态恢复沿用 trainer 的既有 resume 流程）。精确加载严格检查专家参数和
配置 signature；不能把 pixel checkpoint 当 attention checkpoint 使用。

仅打印命令、不启动：

```bash
VS_MOE_DRY_RUN=1 bash scripts/train_video_spatial_moe.sh pixel 8 42
VS_MOE_DRY_RUN=1 bash scripts/train_video_spatial_moe.sh attention 8 42
```

## 推理、状态和记录

- 同一个 `_mixed_attention` 实现覆盖 joint 和 cached action；video/spatial prefill 保持原生。
- 两版均在每层从当前 K/V 构造融合结果，没有跨 replan/episode 的新特征缓存。
- training step 重置诊断；`infer_action` 进入时重置、退出或异常时清理 layout/读出/recorder。
- 所有新专家挂在 `mot.as_refiners`，由 `dit.parameters()` 优化并随 mot checkpoint 保存。
- FP32 routing、expert softmax 和融合，输出转回主分支 dtype；已覆盖 BF16。

每层 metric 前缀 `metric_vs_pixel_moe/` 或 `metric_vs_attention_moe/`：
router 均值/标准差、video/spatial 使用量、每专家使用量、router/attention entropy、
top10 mass、质量误差、两专家族实际贡献 RMS 与融合读出 RMS。
attention 版继续记录 spatial 的真实 output projection/modulation 后 RMS。

两种 numeric collector 均额外保存全 batch/head 轴：

- `vs_moe_gates`：pixel `[B,H,N,2E]`；attention `[B,H,A,2E]`。
- `vs_moe_expert_distributions`：pixel 是 fused attention `[B,H,1,A,N]`；
  attention 为所有专家 `[B,H,2E,A,N]`。
- `vs_moe_expert_reads`：`[B,H,2E,A,D]`，已经乘质量和 gate 的真实贡献，sum(experts) 为融合读出。
- `vs_moe_native_action_attention`：融合前原生 joint probabilities。
- `vs_moe_effective_grid_weights`：融合后网格权重。

pixel 通用 heatmap 的 video/spatial 权重是 **对专家投影后 value 的来源系数**，
不能把它与原始 V 相乘来重构输出；NPZ `attention_semantics` 和 `note` 明确说明。
attention 通用 heatmap 则确实为原始 spatial V 上生效的 attention 权重。
关注真实贡献与 action loss，不能把 router 偏好或尖锐 heatmap 当成功证据。

## 实现入口

- `src/fastwam/models/wan22/yrc_video_spatial_moe.py`：两个融合顺序、独立专家与记录。
- `src/fastwam/models/wan22/yrc_fastwam_video_spatial_moe.py`：独立模型/factory、热启与精确加载。
- `configs/model/fastwam_yrc_vs_{pixel,attention}_moe.yaml` 和对应 task。
- `tests/test_video_spatial_moe.py`：位置冲突反例、独立循环数值/梯度 oracle、真实 MoT 缓存、
  future 排除、checkpointed backward、BF16、质量/mask、检查点/optimizer/热启、
  Hydra train/eval compose、factory/lifecycle、numeric exporter 与启动脚本。

本轮验证：新测试与原 head-MoE、Preserve-mass、projection 回归合计
**73 passed, 3 warnings in 43.67s**。执行命令：

```bash
PYTHONPATH=src:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/fastwam_moe_matplotlib \
python -m pytest -q tests/test_video_spatial_moe.py \
  tests/test_as_copy_head_moe.py tests/test_as_copy_grid_all_preserve_mass.py \
  tests/test_attention_projection_v2.py --disable-warnings --maxfail=3
```

GPU smoke、真实训练、RoboTwin clean/randomized 评测仍待有 GPU 的环境执行。
评测沿用 NAS 暂存→OSS 落盘，每个变体独立 ckpt_tag，遵守现有评测约定。
