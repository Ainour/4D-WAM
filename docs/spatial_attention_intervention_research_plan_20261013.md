# Spatial 融入 WAM 与 Attention Intervention：研究现状及论文计划

更新时间：2026-10-13

## 0. 文档目的

本文汇总当前围绕 FastWAM、VGGT-Omega spatial 表示和 image/spatial attention
融合已经完成的实现、评测证据、尚未解决的问题，以及下一阶段论文与实验计划。

最重要的边界是：**目前还没有确定最终的 attention 优化方法。** 已实现的
`as_copy_grid_middle`、multiscale deformable、complementary Omega 等都是候选机制或
对照实验，不能提前写成论文最终方法。

当前已经较明确的研究判断是：

> Spatial 不应仅作为普通 token/expert 直接加入统一 MoT softmax；更值得研究的是让
> spatial 对 action 的信息读取过程进行显式、可控、按层的 attention intervention。

文档中的结论分为三类：

- **已确认事实**：由代码、完整成功率或受控统计直接支持。
- **工作假设**：已有现象支持，但还缺公平训练或充分因果实验。
- **待验证方向**：尚未通过闭环成功率判断的候选方法。

---

## 1. 研究问题

### 1.1 总目标

将 VGGT-Omega 提供的空间/几何表示融入 WAM，使其与 image/video 表示互补，从而改善
机器人操作中的目标定位、空间关系、接触和动作生成。

### 1.2 当前问题不只是“有没有 spatial”

原始 MoT 把 video、spatial 和 action 放进同一套 joint attention。对 action query，
可以简化写为：

```text
P = softmax([Z_video, Z_spatial, Z_action])
Z_m = Q_action K_m^T / sqrt(d)
```

这一个 softmax 同时决定两个不同问题：

1. **Modality routing**：video、spatial、action 各占多少总 attention mass。
2. **Within-modality localization**：已经进入某个模态以后，具体关注哪些 token。

直接使用 MoT 存在以下结构风险：

1. Video 和 spatial 的 token 数、特征尺度、训练来源与语义不同，QK logit 不一定天然
   可比较。
2. Video 表示外观、语义和多视角动态，spatial 表示 head-camera 几何；把它们当作同质
   token 竞争，可能产生模态容量偏置。
3. 不同 Transformer 层的作用不同，但普通 MoT 在所有层使用同一融合规则。
4. Spatial attention 分散可能来自 token 多、QK 未校准或缺少局部归纳偏置；简单增加
   spatial mass 不会自动修复“看哪里”。
5. 在 MoT 输出后叠加 residual fusion 可以改变 action feature，但并没有改变原始模型
   实际如何分配 attention。

因此论文的核心问题应写成：

> How should spatial representations intervene in the attention process of a
> world-action model, rather than being treated as homogeneous tokens in a
> mixture-of-transformers?

---

## 2. 数据、表示和坐标约束

### 2.1 RoboTwin video 布局

Wan 第一帧 composite video 的 token 网格为 `12 x 10 = 120`：

```text
top 8 x 10    : head camera, 80 tokens
bottom 4 x 5  : left wrist, 20 tokens
bottom 4 x 5  : right wrist, 20 tokens
```

### 2.2 Omega spatial 布局

VGGT-Omega 通常只编码 head camera，原始 patch 网格为：

```text
24 x 32 = 768 raw Omega tokens
```

历史基线通常用 Perceiver 压缩为 32、64 或 128 个 latent。Perceiver latent 能控制
序列长度，但没有固定的一一二维位置语义。另一条路线是用二维 pooling 将 `24 x 32`
压到 `8 x 10`，与 head-video grid 显式对应。

### 2.3 必须遵守的对齐约束

- 只能在共享 head-camera 视野内讨论 image/spatial 像素级对应。
- 不得把 head-only Omega 伪装成 left/right wrist 的空间证据。
- 不使用 flat 1-D interpolation 替代二维几何映射。
- 需要区分 raw routing mass 与 modality-conditional attention map。

---

## 3. 已有基线与方案总览

### 3.1 Future-anticollapse baseline

当前主要基线是 `future_anticollapse`：

- current frame Omega 经共享 Perceiver 得到 `spatial_curr`；
- last frame Omega 形成 noisy `spatial_future`，增加空间未来预测目标；
- action 原生读取 first-frame video、spatial current 和 action tokens；
- 使用 spatial diversity/variance anti-collapse loss；
- VGGT-Omega 冻结，MoT 和 Spatial Perceiver 可训练。

目前正式综合成功率最高的仍是该 baseline：`62.0%`。

### 3.2 早期 A→V→S bridge

已有独立变体包括：

- `as_align`：用跨模态一致性 loss 对齐 A→V 与 A→S。
- `as_bias`：将 video attention 映射后作为 spatial attention bias。
- `as_route`：用 video attention 路由 spatial value。
- `as_fuse`：将 spatial 信息投到 video token 后融合。
- `as_shared_k`：让 video/spatial 在 key 表示上共享或关联。

已发现的主要问题：

- 部分早期 `as_*` attention dump 中 spatial map 全零或平铺，包含 mask、记录口径和映射
  方式问题；这些图不能直接当成模型真实使用的最终 attention。
- `A→V→S` 是单向结构，容易把 video 变成 spatial 的无条件 teacher。
- 高 video/spatial agreement 没有表现出稳定的成功率优势。

### 3.3 Complementary Omega

#### V1

- raw Omega `24 x 32` 二维池化为 `8 x 10`；
- action 分别读取 video 与 pooled Omega；
- 用独立 sigmoid gates 融合两个 readout；
- modality dropout 默认 `0.1`；
- 用 raw-grid 路径替换原 Perceiver 表示。

正式综合成功率 `61.1%`，是目前最接近 baseline 的新方案。

#### Sidecar V2

- 保留原 Perceiver + MoT 主路径；
- 增加 head、left wrist、right wrist、raw Omega 和 common 五个 sidecar 分支；
- raw Omega 使用 coarse-to-fine：`8 x 10` 定位、`24 x 32` raw value 读取；
- common 分支用 image/Omega attention overlap；
- 每个分支有独立 gate、dropout 和零初始化 residual。

设计完整但当前综合成功率只有 `54.7%`，说明复杂门控和更高 agreement 不自动带来行为
收益。

### 3.4 五个单机制方案

| 方案 | 核心机制 | 当前状态 |
|---|---|---|
| Prediction-level fusion | 在动作预测末端融合 video/spatial action experts | 有正式成功率，52.7% |
| Common/private | 显式拆分共享与私有表示 | 有正式成功率，54.8% |
| Disagreement refinement | 只在两模态冲突时产生修正 | 有 attention，缺完整正式成功率 |
| Spatial relations | 在 spatial token 间传播局部关系 | 有 attention，缺完整正式成功率 |
| Cross-modal prediction | 用跨模态预测约束表示但不增加推理结构 | 有正式成功率，59.4% |

### 3.5 五个替代 fusion operator

这些方法都先运行原始 MoT，再只向 action output 添加零初始化 correction：

| 方案 | 机制 | 是否真正修改原始 attention |
|---|---|---|
| Fusion tokens | 少量共享 token 依次读取 video/spatial | 否 |
| Bilinear fusion | 显式建模和、差、低秩乘积 | 否 |
| Bidirectional co-attention | image 与 spatial 相互更新后供 action 读取 | 否，属于额外 readout |
| Multiscale deformable | spatial context 指导 head image 多尺度稀疏采样 | 否，属于额外 residual |
| Point-aligned 3D | depth/FoV 形成对齐的 image-cell 3D embedding | 否，属于额外 residual |

它们适合作为“输出级融合”对照，但不能直接回答“修改原始 attention 是否更好”。

### 3.6 Attention-copy 新变体

#### Perceiver copy

- 从真实 joint softmax 取 action→head-video attention；
- 从 `8 x 10` resize 到 Omega `24 x 32`；
- 通过当前样本的 patch→latent 映射转移到 Perceiver latent；
- 用复制后的权重读取 spatial value。

#### Grid all-layer copy

- raw Omega 二维池化为 `8 x 10`；
- head-video 与 spatial token 一一对应；
- 所有层使用 action→head-video 权重读取 spatial value；
- 原生 A→S 被 mask，复制 readout 被额外加入 action output。

这是强干预对照，但可能重复使用 video 信息，并且忽略层级分工。

#### Grid middle-layer copy

默认层：

```text
[6, 7, 8, 11, 12]
```

在指定层中，将 head-video 的条件分布复制给 spatial，同时保留原始 spatial routing
mass。设原生 spatial attention 为 `P_s`，head-video attention 为 `P_h`：

```text
p_h = P_h / sum(P_h)
m_s = sum(P_s)
P_s_target = m_s * p_h
P_s_new = P_s + alpha * (P_s_target - P_s)
```

默认 `alpha=1`。输出通过 correction 实现：

```text
Delta = (P_s_new - P_s) V_s
Y_action = Y_base + Delta
```

非指定层直接使用原生 spatial attention。该方案已经覆盖 joint/cached 路径并通过小 tensor
测试，但尚无训练和成功率结果。它是“层选择是否重要”的关键消融，不应提前当作最终方法。

---

## 4. Multiscale deformable fusion 的准确设置

该方案继承 `future_anticollapse`，每个 MoT 层先完成原始 attention，然后添加 action-only
residual。

```text
s_ctx = Attn(q_action, K_spatial_curr, V_spatial_curr)
u = concat(q_action, s_ctx)

reference = tanh(W_ref u)
offsets = tanh(W_offset u)
weights = softmax(W_weight u)
```

它只在首帧 head-video value 上采样：

| 金字塔尺度 | 网格 | 每尺度采样点 |
|---|---:|---:|
| 原始 | 8 x 10 | 4 |
| 2x pooling | 4 x 5 | 4 |
| 4x pooling | 2 x 3 | 4 |

每个 layer/head/action query 共 12 个采样点：

```text
fused = sum(weight * bilinear_sample(video_pyramid)) + s_ctx
Delta = W_zero(fused)
Y_action = Y_base + Delta
```

关键事实：

- 使用 128 个 Perceiver spatial latents，不是 raw Omega grid；
- spatial latent 没有与 image cell 显式一一对应；
- offset 层零初始化，最终 projection 也零初始化；
- 原始 MoT attention 没有被修改；
- 所有 30 层都有独立 deformable module；
- 训练没有额外 deformable supervision，只依靠原训练 loss；
- 当前已经完成到 `step_118005.pt`，早期文档中“最高 90000”已经过时；
- 尚无完整五任务正式成功率。

因此它验证的是“spatial-conditioned image sampling residual”，不是 attention intervention
本身。

---

## 5. 当前行为结果

正式评测口径为五任务，每个任务 clean 100 episodes、randomized 100 episodes，每个模型
共 1000 episodes。

| 模型 | Clean macro | Randomized macro | 综合 | 相对 baseline |
|---|---:|---:|---:|---:|
| Future-anticollapse | 63.8% | 60.2% | **62.0%** | — |
| Complementary Omega V1 | 62.6% | 59.6% | **61.1%** | -0.9 pp |
| Cross-modal prediction | 59.4% | 59.4% | **59.4%** | -2.6 pp |
| Common/private | 54.6% | 55.0% | **54.8%** | -7.2 pp |
| Sidecar V2 | 54.6% | 54.8% | **54.7%** | -7.3 pp |
| Prediction-level fusion | 54.2% | 51.2% | **52.7%** | -9.3 pp |

### 5.1 当前能确认的结论

1. 当前 checkpoint 中总体最好的是 future-anticollapse baseline。
2. 简单 raw-grid Complementary V1 比复杂多分支 Sidecar 更稳。
3. Cross-modal prediction 是目前正式评测中最好的单机制方案。
4. 更高表达能力、更复杂 gate 或更高跨模态 agreement 没有自动产生更高成功率。
5. 现有结果尚未证明任何 attention intervention 优于普通 MoT，因为新的 copy/intervention
   方案还没有公平闭环结果。

### 5.2 训练混杂因素

多数新增方案从已收敛的 future-anticollapse `step_118005.pt` 加载权重，然后 optimizer、
scheduler 和 global step 从零开始，以 `1e-4` 再全量训练 5 epochs。baseline 本身则只训练
5 epochs。

因此当前结果严格表达的是：

> 从收敛 baseline 继续以原学习率全量 fine-tune 时，简单融合比复杂融合更稳定。

它不能作为公平架构排名。正式论文至少需要以下一种控制：

1. 所有方案从相同初始权重训练相同预算；或
2. 为 baseline 增加相同预算的 continued-training control。

---

## 6. Attention 证据

### 6.1 30 层共同分工

当前 6 个模型、5 个任务、30 层、共 900 个 layer records 显示大致三阶段结构：

1. `0–1` 层：spatial 注入。
2. 约 `6–23` 层：video 主导。
3. 约 `24–29` 层：spatial 与 action 回流。

以 anticollapse 为例：

```text
video-active   : 6, 7, 8, 11, 12
spatial-active : 0, 26, 27, 28, 29
action-active  : 19, 24, 26, 27, 28
co-active      : 1, 25, 26, 27, 29
```

这是进行 layer-aware intervention 的主要动机，但目前仍是观察性证据，不能把 active layer
直接等同于“干预这些层必然提升成功率”。

### 6.2 模型级 attention 指标

以下指标只在对应模态 active layers 上计算：

| 模型 | Video entropy | Spatial entropy | Spatial support80 | Action mass | Co-active cosine |
|---|---:|---:|---:|---:|---:|
| anticollapse | 0.960 | 0.666 | 0.122 | 0.246 | 0.168 |
| common/private | 0.844 | 0.905 | 0.374 | 0.207 | 0.418 |
| cross-modal prediction | 0.845 | 0.845 | 0.286 | 0.219 | 0.351 |
| disagreement refinement | 0.739 | 0.897 | 0.351 | 0.190 | 0.416 |
| prediction-level fusion | 0.795 | 0.904 | 0.362 | 0.213 | 0.475 |
| spatial relations | 0.649 | 0.980 | 0.632 | 0.254 | 0.502 |

重要解释：

- Routing mass 表示“用了多少某模态”。
- Conditional entropy 表示“进入该模态后分布多散”。
- Support80 表示覆盖 80% spatial attention mass 所需 token 比例。
- Co-active cosine 表示共享 head 视野内 video/spatial map 的方向一致性。

这些指标没有形成单调性能规律。例如 anticollapse 成功率最高，但 co-active cosine 最低；
spatial-relations agreement 最高，spatial attention 反而最分散。

### 6.3 成功/失败相关性

探索性样本中：

- 成功轨迹的 spatial 略集中；
- 成功轨迹的单 query video attention 略分散；
- 成功轨迹 action self-attention mass 略高；
- video/spatial agreement 的成功/失败区分力很弱；
- 失败轨迹的 video/action queries 更容易过度分化。

样本量小且模型身份与成功标签混杂，只能用于提出假设，不能写成普遍规律。

### 6.4 因果 pilot

Cross-modal prediction、open_microwave、一个共同 seed 的 top-vs-random 删除实验显示：

| 干预 | Action RMSE | 相对等量 random |
|---|---:|---:|
| remove top video 10% | 0.02337 | 9.68x |
| remove top spatial 10% | 0.01425 | 4.50x |

这证明当前 top attention keys 确实比随机 keys 更能影响动作，但一个任务、一个 seed 不能
证明它们总体上有利，也不能证明更尖 attention 会产生更高成功率。

---

## 7. 当前明确不能写成结论的内容

以下表述目前证据不足：

1. “Attention 越尖锐，成功率越高。”
2. “Video 和 spatial 越一致，效果越好。”
3. “最高成功率 anti 的优势来自最尖 attention。”
4. “Video 只在中间层有用，其他层完全无用。”
5. “Grid copy 已经优于 Perceiver。”
6. “Multiscale deformable 已经有效。”
7. “直接把 spatial 加入 MoT 一定无效。”

更准确的当前表述是：

> 普通 MoT 没有显式区分 modality routing 与模态内定位；现有 attention 统计显示明显的
> 层级异质性，因而 attention-level intervention 是一个有依据但尚未完成验证的方向。

---

## 8. Attention intervention 的设计空间

最终方法尚未确定。下一步应该系统回答四个维度，而不是继续无约束叠加 fusion module。

### 8.1 干预哪个对象

#### A. Spatial 自身集中化

只修改 spatial 条件分布：

```text
p_s' = softmax(z_s / tau_s)
```

候选包括 temperature、top-k、sparsemax/entmax、局部邻域和多尺度 spatial attention。

它回答：spatial 的主要问题是否只是过度分散？

#### B. Video → Spatial

```text
z_s' = z_s + alpha * B(video_attention)
```

或使用强版本的分布替换。它让 video 语义定位指导 spatial 几何读取，但风险是 video
成为无条件 teacher。`grid_middle` 属于该方向的 layer-selective 强干预。

#### C. Spatial → Video

```text
z_head_video' = z_head_video + beta * B(spatial_attention)
```

它让 spatial 充当 WAM visual attention controller，最终仍读取原始 video value；wrist
attention 保持原生。这比“把 spatial 当作第三个 MoT expert”更符合当前论文问题。

#### D. 双向干预

```text
z_v' = z_v + g_sv * B_s_to_v
z_s' = z_s + g_vs * B_v_to_s
```

两个方向由 layer/head/action-query 相关 gate 控制，并保留原生 private attention。

### 8.2 干预 attention 的哪一层结构

建议将 joint softmax 解耦为：

```text
p_v = softmax(z_v / tau_v)
p_s = softmax(z_s / tau_s)
p_a = softmax(z_a / tau_a)

[r_v,r_s,r_a] = softmax(router(q, context))

O_action = r_v p_v V_v + r_s p_s V_s + r_a p_a V_a
```

这样可以独立控制：

- 模态总质量 `r_m`；
- 模态内部位置 `p_m`；
- 跨模态先验；
- layer/head/query-specific gate。

该解耦本身可能成为论文框架，具体 intervention operator 由实验筛选。

### 8.3 在哪些层干预

必须比较：

```text
early              : 0–5
video-active top-5 : 6,7,8,11,12（以 anticollapse 为例）
middle continuous  : 6–23
late               : 24–29
all                : 0–29
inactive control   : 与 active 数量相同的低 routing 层
```

Active layers 应由训练集平均 routing mass 选择，不能使用测试成功标签挑层。

### 8.4 干预强度和可靠性

至少测试：

```text
alpha/beta = 0, 0.25, 0.5, 0.75, 1.0
```

后续 learned gate 可以考虑：

- layer embedding；
- action query；
- head-camera routing mass；
- 跨层一致性；
- video/spatial disagreement；
- denoising timestep。

不建议单独用 entropy 作为可靠性，因为成功轨迹的 video attention 并不一定更尖。

---

## 9. 推荐的实验决策流程

### 9.1 阶段 A：现有 checkpoint 上的 test-time intervention

先不训练，使用相同 observation/action noise 测试：

1. Spatial temperature：`1.0/0.75/0.5/0.25`。
2. Spatial top-k：`10%/20%/40%`。
3. Video→Spatial bias：`alpha=0.25/0.5/1.0`。
4. Spatial→Video bias：`beta=0.25/0.5/1.0`。
5. Early/middle/late/active/inactive layer placement。

筛选指标：

- action normalized RMSE；
- action direction cosine；
- arm/gripper 分项；
- horizon-wise divergence；
- spatial/video mass 是否被意外改变；
- correction RMS；
- 少量共同 seed 闭环结果。

目的不是用 test-time hack 得到最终性能，而是排除明显破坏模型的干预形式。

### 9.2 阶段 B：训练单机制候选

只训练阶段 A 中最稳定的两到三个候选，例如：

- learned spatial temperature/sparsity；
- layer-gated Spatial→Video；
- layer-gated bidirectional intervention。

每个实验一次只改变一个主要假设。

### 9.3 阶段 C：公平闭环评测

推荐正式设置：

- 相同初始化；
- 相同数据与训练 steps；
- 至少 3 个训练 seeds；
- 五任务 clean/randomized；
- 每格 100 episodes；
- 报告 macro、overall、标准差或置信区间；
- 统一 simulator/policy seeds。

若训练资源不足，至少增加 baseline continued-training control。

### 9.4 阶段 D：机制验证

对最终候选进行：

- active vs inactive layer intervention；
- remove-top vs remove-random；
- keep-top vs keep-random；
- 5/10/20/40% 剂量曲线；
- head/left/right camera 分解；
- 目标、末端执行器、接触区域的空间正确性；
- inference latency、显存和参数量。

---

## 10. 最小但充分的核心对照组

为了回答论文问题，至少需要：

| 对照 | 回答的问题 |
|---|---|
| WAM without spatial | spatial 是否总体有增益 |
| Native MoT + spatial | 直接加入 MoT 是否足够 |
| Output-level fusion | 只在 MoT 后加 residual 是否足够 |
| Spatial-only attention intervention | 问题是否只是 spatial 过散 |
| Video→Spatial intervention | video 语义是否能指导几何读取 |
| Spatial→Video intervention | spatial 是否能改善 WAM visual attention |
| Bidirectional/gated intervention | 动态互补是否优于固定单向关系 |
| Active-layer vs all-layer | 层选择是否关键 |

表示和融合需要分开消融：

```text
Perceiver 64 / Perceiver 128 / Grid 8x10 / Raw Omega 24x32
```

否则无法判断收益来自 spatial representation，还是 attention intervention。

---

## 11. 论文建议框架

### 11.1 暂定题目

- `Attention Intervention for Spatially Grounded World-Action Models`
- `Beyond Token Mixing: Spatial Attention Control for World-Action Models`
- `Spatially Grounded World-Action Models with Layer-Adaptive Attention Intervention`

在最终方法未确定前，建议使用第一种工作标题。

### 11.2 Introduction 主线

1. WAM 具有视觉生成和动作建模能力，但显式几何 grounding 不足。
2. VGGT/Omega 能提供 spatial 表示，但把异质 token 直接加入 MoT 不等于有效融合。
3. Attention 分析显示 modality routing、within-modality localization 和 layer role 必须分开
   处理。
4. 本文研究 spatial 如何直接干预 WAM attention，并通过闭环和因果实验筛选有效机制。

### 11.3 预期贡献写法

最终实验完成前，可以暂定为：

1. 系统诊断 spatial token 直接加入 WAM/MoT 时的 attention 行为与失败模式。
2. 提出一个解耦 modality routing 和 within-modality localization 的 attention intervention
   框架。
3. 比较 spatial-only、Video→Spatial、Spatial→Video 和双向 layer-aware intervention。
4. 用闭环成功率、active-layer 分析和 top-vs-random 因果实验联合验证。

最终投稿时应只保留真正被结果支持的贡献，不要预先声称某种 intervention 最好。

### 11.4 推荐章节

1. Introduction
2. Related Work
   - World/action models
   - Geometry-aware robot policies
   - Multimodal attention and routing
   - Sparse/deformable attention
3. Diagnosing Spatial Fusion in WAM
   - MoT formulation
   - routing/localization coupling
   - layer specialization
   - causal attention evidence
4. Attention Intervention Method
   - 由最终实验胜出的机制决定
5. Experiments
   - main results
   - representation ablation
   - intervention direction
   - layer placement
   - causal/semantic validation
6. Limitations and Conclusion

### 11.5 推荐主图

主图不应画成所有实验模块的堆叠，而应表达：

```text
Video tokens ───────┐
                    ├─ Native WAM attention ─┐
Spatial tokens ─────┘                        │
                                             ├─ Action output
Spatial/Image maps ─ Attention Controller ──┘
                         ↑
                layer/query/reliability
```

图中区分：

- native/private attention；
- intervention signal；
- shared head-camera mapping；
- wrist camera 不被伪对齐；
- intervention 发生在 logit/distribution，而不是只在输出后拼接 feature。

---

## 12. 论文结果应如何表述

### 12.1 Primary endpoint

主要结论必须来自闭环成功率：

- 每任务 clean/randomized；
- macro average；
- overall；
- 跨 seed 波动；
- worst-task robustness。

### 12.2 Mechanism evidence

Attention 图和指标只能解释行为结果：

- routing mass；
- conditional entropy/support80；
- query diversity；
- layer/phase stability；
- contribution RMS；
- top-vs-random causal selectivity；
- 目标/接触区域正确性。

不能用“图更漂亮”替代成功率，也不能用 entropy 单独定义正确 attention。

### 12.3 推荐的最终结论形式

若结果支持，论文可以写：

> Structured attention intervention improves the use of spatial representations
> in WAM by controlling where and when geometry affects action-conditioned visual
> retrieval, while preserving modality-specific information.

不建议写：

> Sharper attention is always better.

---

## 13. 当前优先级

### P0：先回答方向问题

1. Native spatial attention sharpening 是否有帮助？
2. Video→Spatial 与 Spatial→Video 哪个方向更稳定？
3. Active-layer 干预是否明显优于 all-layer？
4. 改变 within-spatial distribution 时是否需要保持 spatial routing mass？

### P1：形成论文候选方法

根据 P0 选择一种单向机制，再决定是否增加 learnable gate 或双向干预。

### P2：公平重训和正式评测

没有公平 baseline control 前，不做架构优劣结论。

### P3：论文机制证据

补齐因果剂量曲线、keep-top、语义/几何正确性和推理成本。

---

## 14. 代码、配置和结果索引

### 核心实现

- `src/fastwam/models/wan22/yrc_mot.py`
- `src/fastwam/models/wan22/yrc_fastwam_vggt_mot_dit_perceiver_future.py`
- `src/fastwam/models/wan22/yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse.py`
- `src/fastwam/models/wan22/yrc_image_spatial_fusion_recommendations.py`
- `src/fastwam/models/wan22/yrc_fastwam_image_spatial_fusion_recommendations.py`
- `src/fastwam/models/wan22/yrc_action_spatial_attn_copy.py`
- `src/fastwam/models/wan22/yrc_action_spatial_attn_middle_copy.py`
- `src/fastwam/models/wan22/yrc_fastwam_as_copy_base.py`

### 最新 copy 配置

- `configs/model/fastwam_yrc_mot_dit_perceiver_future_as_copy_perceiver.yaml`
- `configs/model/fastwam_yrc_mot_dit_perceiver_future_as_copy_grid.yaml`
- `configs/model/fastwam_yrc_mot_dit_perceiver_future_as_copy_grid_middle.yaml`

### 分析与协议

- `docs/current_evaluation_conclusions_20261010.md`
- `docs/current_ckpt_diagnostic_test_protocol_20261010.md`
- `docs/attention_evaluation_protocol.md`
- `.result_analys/recent_image_spatial_experiments_20261008.md`
- `attention_all_layers_controlled_20261008_30layer/active_layer_analysis/REPORT.md`

### 主要结果数据

- `.result_analys/success_rates_latest.csv`
- `.result_analys/attention_summary.csv`
- `.result_analys/attention_sample_metrics.csv`
- `/mnt/data/oss/data/evaluate_results/robotwin/attention_counterfactual_20261010_attention_cf_pilot/`

### Multiscale deformable checkpoint

```text
/mnt/data/oss/data/ckpt/fastwam/
robotwin_uncond_3cam_384_1e-4_select_yrc_multiscale_deformable_fusion/
2026-10-06_22-05-06/checkpoints/weights/step_118005.pt
```

---

## 15. 一句话版本

当前论文还不是“我们找到了最好的 spatial fusion”，而是：

> 我们发现把 spatial 当作普通 MoT token 并不能控制其实际作用，因此将研究重点从
> feature-level fusion 转向 attention-level intervention，并系统确定应干预哪个模态、
> 哪些层、何种分布以及多大强度。

