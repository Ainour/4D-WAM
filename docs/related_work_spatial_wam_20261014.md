# Spatial Representation in World Action Models：相关工作整理

更新时间：2026-10-14

## 1. 本文研究定位

本文以 Fast-WAM 为基础，研究如下问题：

> 在已经获得当前帧 spatial representation 的前提下，应该如何将其引入
> video-based World Action Model（WAM），以及如何优化 action-to-spatial
> attention，使 RGB/video 的语义与动态信息和 spatial representation 的几何信息
> 形成互补，而不是简单堆叠 token 或让一种模态无条件支配另一种模态？

这一问题包含两个层次：

1. **表示层面**：是否应当将 spatial foundation model 提取的特征作为独立模态引入
   WAM；应使用 dense grid、Perceiver latent，还是其他压缩表示。
2. **融合层面**：action 应当如何读取 video 和 spatial；是否需要模态隔离、分层融合、
   attention routing、显著性选择或显式 attention intervention。

本文与现有工作的主要区别并非“首次在机器人策略中使用 3D 信息”，而是：

> 将当前帧 spatial foundation representation 引入 video-based WAM，并把
> action-to-spatial attention 的组织方式作为核心研究对象。

建议将 Related Work 分成三个部分：

1. World Action Models；
2. Spatially Grounded Robot Policies；
3. Attention-Aware Multimodal Fusion。

---

## 2. World Action Models

### 2.1 Fast-WAM

**论文**：[Fast-WAM: Do World Action Models Need Test-time Future Imagination?](https://arxiv.org/abs/2603.16666)

**引用优先级**：必引；本文的直接基础。

Fast-WAM 联合训练 video generation 与 action generation，但允许在推理阶段跳过显式
未来视频生成。其核心发现是：WAM 的主要收益可能更多来自训练阶段 video modeling
所带来的表示学习，而不是测试阶段迭代生成未来帧。

与本文的关系：

- 本文继承 Fast-WAM 的 video/action 联合建模框架；
- Fast-WAM 主要依赖 video token 表达语义、外观和动态信息；
- 本文进一步引入 spatial foundation model 的当前帧几何表示；
- 本文关注 action 如何在 MoT 内有效读取 spatial，而不只是 spatial token 是否存在。

可用于论文的承接表述：

> Fast-WAM demonstrates that the primary benefit of world-action co-training may
> arise from the learned video representations rather than explicit future
> imagination at inference time. Building on this finding, we investigate whether
> such representations can be further complemented by spatial foundation priors,
> and how these priors should interact with action tokens inside a WAM.

### 2.2 Motus

**论文**：[Motus: A Unified Latent Action World Model](https://arxiv.org/abs/2512.13030)

**引用优先级**：建议引用。

Motus 使用 Mixture-of-Transformers（MoT）统一 understanding、video generation 和
action 三个 expert，并借助 UniDiffuser-style scheduler 支持 world modeling、VLA、
inverse dynamics、video generation 和 video-action joint prediction 等多种模式。

与本文的关系：

- 共同点是通过多个 modality-specific expert 和共享 attention 联合建模；
- Motus 说明 MoT 是统一理解、生成和控制的有效架构；
- Motus 没有专门研究 spatial foundation representation；
- 它也没有系统分析 action-to-spatial attention 的集中性、层级分工和空间正确性。

### 2.3 InternVLA-A1

**论文**：[InternVLA-A1: Unifying Understanding, Generation and Action for Robotic Manipulation](https://arxiv.org/abs/2601.02456)

**引用优先级**：建议引用。

InternVLA-A1 通过统一 masked self-attention 协调场景理解、视觉预测和动作执行三个
expert，体现了 WAM 从简单 video-action 联合学习向多 expert 统一建模的发展趋势。

与本文的区别是：InternVLA-A1 的重点是统一 semantic understanding、visual foresight
和 action，而本文增加独立的 spatial/geometry expert，并研究其 attention routing。

### 2.4 WSA₁

**论文**：[WSA₁: a 3D-Centric World-Spatial-Action Model for Generalizable Robot Control](https://arxiv.org/abs/2607.03941)

**引用优先级**：必引；与本文最接近的 spatial WAM 工作。

WSA₁ 使用 2D Spatial Expert、3D Spatial Expert 和 3D Action Expert，通过 MoT
进行联合建模。其核心机制是预测未来 3D world latent，并让未来 3D spatial token 与
action token 进行双向 attention，从而同时学习：

- action-conditioned 3D world modeling；
- 3D-grounded visual thinking；
- 3D inverse dynamics。

#### WSA₁ 与本文的共同点

- 二者都属于 WAM，而不是普通 reactive VLA；
- 二者都采用多 expert/MoT 结构；
- 二者都认为仅依赖 2D video representation 难以覆盖精确机器人操作所需的空间信息；
- 二者都尝试在 world/video、spatial 和 action 之间建立联合建模。

#### WSA₁ 与本文的核心差异

| 比较维度 | WSA₁ | 本文 |
|---|---|---|
| Spatial 信息 | 预测的未来 3D world latent | 当前帧 pretrained spatial representation |
| 主要交互 | future 3D spatial 与 action 双向交互 | action 读取 current video 与 current spatial |
| 核心问题 | action 如何改变未来 3D 世界，以及未来世界如何约束 action | 已有 spatial representation 应如何融入 WAM |
| Attention 重点 | world-action bidirectional causality | action-to-spatial 的选择性、集中性和层级组织 |
| 训练目标 | future 2D、future 3D、action 三目标 | WAM 目标加 spatial 表示及相应融合约束 |
| 推理语义 | 依赖未来 world state 表达 | 重点利用当前 observation 的几何信息 |

因此，本文不应被描述为 WSA₁ 的简化版本。更准确的关系是：二者研究 WAM 中
spatial 信息的两个互补问题。

可直接用于论文的对比表述：

> WSA₁ extends WAMs by jointly predicting future 3D world states and actions
> through bidirectional world-action attention. In contrast, our work studies a
> complementary problem: how pretrained spatial representations of the current
> observation should be integrated into a video-based WAM, with particular
> emphasis on action-to-spatial attention.

### 2.5 MotuBrain

**论文**：[MotuBrain: An Advanced World Action Model for Robot Control](https://arxiv.org/abs/2604.27792)

**引用优先级**：可选。

MotuBrain 在 Motus 的基础上采用三流 MoT，并进一步处理多视角建模、语言-action
耦合、跨 embodiment action representation 和高效推理。若 Related Work 篇幅有限，
Motus 与 MotuBrain 可以只保留一篇；若需要说明 WAM 的规模化发展，则可同时引用。

---

## 3. Spatially Grounded Robot Policies

### 3.1 DepthVLA

**论文**：[DepthVLA: Enhancing Vision-Language-Action Models with Depth-Aware Spatial Reasoning](https://arxiv.org/abs/2510.13375)

**引用优先级**：必引；与本文 current-frame fusion topology 最接近。

DepthVLA 将 VLM expert、depth transformer 和 action expert 组织在 MoT 中。其关键
结构可以概括为：

```text
V -> V
S -> S
A -> {V, S, A}
```

即 RGB/semantic 与 depth/spatial 分支保留各自的表示空间，主要由 action token
读取并融合二者。该设计支持以下观点：

- spatial/depth 适合作为独立 expert，而不只是 RGB 的额外 channel；
- video 与 spatial 不一定需要直接相互 attention；
- action-centric fusion 可以在保持模态差异的同时利用语义和几何信息。

与本文的差异：

- DepthVLA 属于 VLA，不包含 WAM 的 video/world modeling；
- DepthVLA 使用 depth-oriented representation，本文使用更丰富的 Omega/VGGT
  spatial feature；
- 本文进一步把 action-to-spatial attention 的分散、集中、层级分工和干预机制作为
  主要问题。

### 3.2 FALCON

**论文**：[From Spatial to Actions: Grounding Vision-Language-Action Model in Spatial Foundation Priors](https://arxiv.org/abs/2510.17439)

**引用优先级**：必引；与“已有 spatial feature 应如何交给 action”高度相关。

FALCON 使用 spatial foundation model 提取空间 token，并让 Spatial-Enhanced Action
Head 消费这些 token，而不是直接将其拼接进 vision-language backbone。这样可以在
引入几何信息的同时减少对原有 language/semantic representation 的破坏。

与本文的共同点：

- 都利用 pretrained spatial foundation prior；
- 都将 spatial 信息主要用于 action generation；
- 都避免把 heterogeneous spatial token 当作普通 RGB token 无差别处理。

差异在于：

- FALCON 是 VLA action-head fusion；
- 本文在 WAM 的逐层 MoT 中联合建模 video、spatial 和 action；
- 本文不仅研究 spatial token 是否有用，还研究 action 在不同层应如何选择 spatial。

### 3.3 SpatialVLA

**论文**：[SpatialVLA: Exploring Spatial Representations for Visual-Language-Action Model](https://arxiv.org/abs/2501.15830)

**引用优先级**：建议引用。

SpatialVLA 通过 Ego3D Position Encoding 向视觉 observation 注入三维位置，并使用
Adaptive Action Grids 表达空间动作。它说明显式的空间归纳偏置能够提升机器人策略的
泛化和迁移能力。

它与本文的主要区别是：SpatialVLA 重点改变 position encoding 和 action
representation；本文关注独立 spatial expert 及其与 video/action 的 attention fusion。

### 3.4 GeoPredict

**论文**：[GeoPredict: Leveraging Predictive Kinematics and 3D Gaussian Geometry for Precise VLA Manipulation](https://arxiv.org/abs/2512.16811)

**引用优先级**：建议引用。

GeoPredict 使用未来机器人关键点轨迹和 3D Gaussian workspace geometry 作为训练监督，
而推理阶段不需要执行完整的 3D decoding。

它与本文构成以下对比：

- GeoPredict 通过 predictive geometry auxiliary supervision 改善 policy；
- 本文在推理阶段直接保留当前 spatial feature，并让其参与 action attention；
- GeoPredict 关注“预测什么几何信息”，本文关注“如何消费已有空间表示”。

### 3.5 DreamVLA

**论文**：[DreamVLA: A Vision-Language-Action Model Dreamed with Comprehensive World Knowledge](https://arxiv.org/abs/2507.04447)

**引用优先级**：可选，但对 attention mask 讨论有价值。

DreamVLA 同时预测 dynamic、spatial 和 semantic world knowledge，并使用 block-wise
structured attention 阻止三类表示无约束地相互干扰。这项工作可以用于支持：

> 多种 world representation 的直接混合可能产生表示干扰，因此 fusion topology 和
> attention mask 本身是重要的模型设计变量。

DreamVLA 仍主要依赖未来 world knowledge prediction，而本文以当前 spatial
representation 为核心。

### 3.6 3D-VLA 与 PointWorld

- [3D-VLA: A 3D Vision-Language-Action Generative World Model](https://arxiv.org/abs/2403.09631)
  将 3D perception、goal image/point-cloud generation 与 action 联系起来。
- [PointWorld: Scaling 3D World Models for In-The-Wild Robotic Manipulation](https://arxiv.org/abs/2601.03782)
  使用 3D point flow 在共享三维空间中表达状态变化与动作影响。

**引用优先级**：可选。

这两篇适合用于扩展 3D world modeling 背景。若论文篇幅有限，不宜展开过多，以免
Related Work 的重点从 current spatial fusion 转移到完整的未来 3D world prediction。

---

## 4. Attention-Aware Multimodal Fusion

### 4.1 Mixture-of-Transformers

**论文**：[Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models](https://arxiv.org/abs/2411.04996)

**引用优先级**：必引；MoT 架构来源。

MoT 为不同模态保留独立的 Q/K/V/O projection、FFN 和 normalization，同时允许
不同模态的 token 参与全局 self-attention。它为 video、spatial 和 action expert 的
统一建模提供了基础。

但是，标准 MoT 只定义了“模态可以交互”，并不能保证：

- action 会关注正确的 spatial token；
- spatial attention 具有空间集中性或局部一致性；
- video 和 spatial 会自然形成互补；
- 不同层会学习到合理的模态分工。

因此，本文的 attention optimization 不是对 MoT 的简单应用，而是在 MoT 中加入适合
机器人空间决策的 attention inductive bias。

### 4.2 DeepVision-VLA

**论文**：[Look Before Acting: Enhancing Vision Foundation Representations for Vision-Language-Action Models](https://arxiv.org/abs/2603.15618)

**引用优先级**：必引；对分层 attention intervention 最有启发。

DeepVision-VLA 观察到 action generation 对 visual token 的敏感性会在深层逐渐降低，
并提出：

- 在选定深层注入 vision expert 的 multi-level feature；
- 通过 Vision-Language MoT 进行 shared attention；
- 利用浅层 action-to-vision attention 进行 Action-Guided Visual Pruning；
- 保留 task-relevant visual token 并抑制无关 token。

它支持本文的两个关键动机：

1. 不同 Transformer 层可能具有不同模态功能，不应默认所有层采用相同融合方式；
2. action attention 可以作为选择 task-relevant token 的依据。

区别是 DeepVision-VLA 主要优化 RGB visual token，而本文研究 video 与 spatial
representation 的互补，以及 action-to-spatial attention 的空间选择。

### 4.3 FocusVLA

**论文**：[FocusVLA: Focused Visual Utilization for Vision-Language-Action Models](https://arxiv.org/abs/2603.28740)

**引用优先级**：建议引用。

FocusVLA 指出，机器人策略的瓶颈不一定来自 visual representation 不够强，也可能来自
action 没有正确利用视觉信息。它通过 Modality Cascaded Attention 和 Focus Attention
选择 task-relevant visual patch，并抑制无关视觉噪声。

这与本文的观察直接相关：Omega/spatial feature 可能已经包含有用的几何信息，但分散、
错误或层级不合适的 action-to-spatial attention 会阻止 action 有效使用这些信息。

FocusVLA 只处理 RGB visual token，而本文进一步研究独立 spatial token 以及
video-spatial complementarity。

### 4.4 AVA-VLA

**论文**：[AVA-VLA: Improving Vision-Language-Action Models with Active Visual Attention](https://arxiv.org/abs/2511.18960)

**引用优先级**：可选。

AVA-VLA 使用由历史决策形成的 recurrent state 动态加权视觉 token。如果最终方法引入
跨 replanning 或轨迹历史，可以重点引用；如果最终方法只处理当前帧，则可在 attention
相关工作中简要提及。

---

## 5. 与本文最相关的论文优先级

### 5.1 最小必引集合

若 Related Work 篇幅有限，建议至少保留以下八篇：

1. **Fast-WAM**：本文的直接 WAM 基础；
2. **Motus**：统一 WAM/MoT 背景；
3. **WSA₁**：最接近的 spatial WAM；
4. **DepthVLA**：当前 RGB/depth/action 的 MoT fusion；
5. **FALCON**：spatial foundation prior 进入 action head；
6. **SpatialVLA**：空间感知机器人策略；
7. **Mixture-of-Transformers**：多模态 expert 架构基础；
8. **DeepVision-VLA**：分层融合与 action-guided token selection。

### 5.2 根据最终方法选择的补充引用

| 最终方法特征 | 建议补充引用 |
|---|---|
| 强调显著性、稀疏化或 attention concentration | FocusVLA |
| 强调模态隔离和 block-wise mask | DreamVLA、DepthVLA |
| 强调未来几何辅助目标 | GeoPredict、WSA₁ |
| 强调完整 3D world modeling | 3D-VLA、PointWorld |
| 强调历史信息驱动 attention | AVA-VLA |
| 强调大规模统一 WAM | InternVLA-A1、MotuBrain |

---

## 6. 推荐的 Related Work 章节结构

```text
2. Related Work

2.1 World Action Models
    Fast-WAM, Motus, InternVLA-A1, WSA₁

2.2 Spatially Grounded Robot Policies
    SpatialVLA, DepthVLA, FALCON, GeoPredict

2.3 Attention-Aware Multimodal Fusion
    Mixture-of-Transformers, DeepVision-VLA, FocusVLA
```

这种组织方式对应一条清晰的逻辑链：

```text
WAM 提供 video/world dynamics
        ↓
spatial policy 证明 geometry prior 有价值
        ↓
但已有工作没有充分回答 current spatial 在 WAM 内应如何被 action 使用
        ↓
本文研究 attention-aware spatial integration
```

---

## 7. 可直接使用的中文 Related Work 草稿

### 7.1 World Action Models

近年来，World Action Model（WAM）通过联合建模视觉动态与机器人动作，为传统
Vision-Language-Action 模型提供了具有预测能力的替代方案。Motus 采用
Mixture-of-Transformers 统一理解、视频生成和动作专家，并支持世界建模、逆动力学与
video-action 联合预测等多种模式。InternVLA-A1 同样通过统一 masked self-attention
协调场景理解、视觉预测和动作执行。Fast-WAM 进一步表明，WAM 的性能收益未必依赖
测试阶段显式生成未来视频，训练阶段的视频建模本身即可显著改善动作表示。与本文最接近
的是 WSA₁，其通过未来 3D world prediction 以及 3D world-action 双向 attention，
联合学习视觉思考、三维世界建模与动作生成。不同于上述方法，本文不以预测未来三维状态
为核心，而是研究如何将空间基础模型提取的当前帧表示引入 video-based WAM，以及
action token 应如何选择性地利用这些空间信息。

### 7.2 Spatially Grounded Robot Policies

另一类工作通过显式空间表示增强机器人策略。SpatialVLA 利用 Ego3D Position
Encoding 和 Adaptive Action Grids 增强空间感知与跨机器人迁移能力。DepthVLA 将
视觉语言、深度与动作 expert 组织在共享 attention 的 MoT 中，使 action 同时利用语义
和几何信息。FALCON 则从 spatial foundation model 提取空间 token，并通过独立的
Spatial-Enhanced Action Head 消费这些表示，以避免直接修改视觉语言 backbone。
GeoPredict 使用未来机器人关键点和三维几何预测作为训练监督，提高精细空间操作能力。
这些工作验证了空间表示对机器人控制的价值，但大多建立在 VLA 架构上，或将空间信息
作为预测式辅助监督。相比之下，本文关注当前帧 spatial representation 在 WAM 中的
逐层融合问题。

### 7.3 Attention-Aware Multimodal Fusion

Mixture-of-Transformers 为不同模态提供独立参数，并通过全局 attention 实现跨模态
交互，但标准 MoT 并不保证 action 能够选择正确的 spatial token。近期工作开始关注
机器人策略中的视觉信息利用问题。DeepVision-VLA 发现深层 action generation 对视觉
token 的敏感性逐渐衰减，并通过深层视觉特征注入和 Action-Guided Visual Pruning
强化任务相关区域。FocusVLA 进一步通过级联 attention 和显式 patch selection 抑制
任务无关视觉信息。这些研究说明，策略性能不仅取决于输入表示的质量，还取决于 action
如何读取这些表示。本文将这一问题扩展到 video-spatial WAM，研究 action-to-spatial
attention 的集中性、层级分工及其对 video-spatial 互补性的影响。

---

## 8. 可直接使用的英文定位段落

> Existing WAMs primarily couple visual dynamics with action generation, while
> spatially enhanced policies are mostly developed under the VLA paradigm. WSA₁
> introduces 3D information into WAMs through future-world prediction and
> bidirectional future-world-action modeling. In contrast, we investigate how
> current-frame spatial foundation representations can be incorporated into a
> video-based WAM. Rather than treating spatial tokens as merely an additional
> modality, we focus on how action-to-spatial attention should be structured to
> preserve complementary semantic and geometric information.

更强调 attention contribution 的版本：

> While prior spatially grounded policies have demonstrated the value of geometric
> representations, directly appending spatial tokens does not ensure that an action
> expert can use them effectively. We therefore study spatial integration from an
> attention perspective. Our goal is to preserve the semantic and dynamic strengths
> of video representations while enabling action tokens to selectively retrieve
> task-relevant geometric evidence from spatial representations.

---

## 9. 写作边界与注意事项

当前不建议在论文中直接声称：

- 本文是第一个将 3D/spatial 信息引入 WAM 的工作；WSA₁ 已经属于 spatial WAM；
- 更尖锐的 attention 必然产生更高成功率；当前证据只能说明 attention 的空间选择方式
  值得优化；
- video attention 可以无条件作为 spatial attention 的正确监督；二者可能关注互补信息；
- spatial token 数量增加必然改善性能；表示长度、压缩方式和 attention 可学习性存在
  明显权衡；
- attention heatmap 本身足以证明因果贡献；仍需要 closed-loop success、反事实干预和
  representation-level 指标共同支持。

更稳妥的贡献表述是：

1. 将 pretrained current-frame spatial representation 系统地引入 video-based WAM；
2. 分析 action-to-video 与 action-to-spatial attention 的层级分工和互补关系；
3. 设计并比较多种 attention-aware spatial fusion/intervention 机制；
4. 通过成功率、attention statistics、空间热力图和因果干预验证融合机制。

