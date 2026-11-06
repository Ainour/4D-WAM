# FastWAM 当前评估结果与 Attention 结论总报告

更新时间：2026-10-10

## 1. 本报告回答什么问题

本报告汇总目前已经完成的成功率评测、多模型多层 attention 分析、video/spatial 投影可视化、表示质量指标，以及最新的 attention 因果反事实实验。目标是回答：

1. 当前哪些模型的任务效果更好？
2. action 在不同层主要读取 video、spatial 还是自身信息？
3. 不同模型训练出的 attention 有什么差异？
4. 哪些 attention 特征与成功轨迹相关？
5. attention 热力图是否真的影响动作，而不只是看起来合理？
6. 下一步应如何用这些指标筛选更可能有效的模型？

当前证据分为三种强度：

- **正式行为证据**：五任务、clean/randomized、每格 100 episodes 的成功率。
- **相关性证据**：6 个模型 × 5 个任务 × 30 层，共 900 个 layer records；每个 model-task 只有一条受控轨迹。
- **因果 pilot**：同 checkpoint、同场景 seed、同初始观测下，删除 top attention key 与删除等量 random key 的成对实验；目前只有一个任务、一个 seed。

因此，成功率可以用于当前 checkpoint 排名；多层 attention 可以形成机制假设；单个因果 pilot 可以证明干预真实生效，但还不能证明跨任务的总体增益。

## 2. 数据与模型范围

### 2.1 正式成功率模型

正式的五任务成功率目前覆盖：

- Future-anticollapse baseline；
- Complementary Omega V1；
- Cross-modal prediction；
- Common/private；
- Complementary Omega Sidecar V2；
- Prediction-level fusion。

任务为：

- `hanging_mug`
- `move_stapler_pad`
- `open_microwave`
- `place_can_basket`
- `turn_switch`

每个任务分别包含 100 次 clean 和 100 次 randomized，共计每个模型 1000 episodes。

### 2.2 多层 attention 模型

受控 30 层 attention 数据覆盖：

- `anticollapse`
- `prediction_level_fusion`
- `common_private`
- `cross_modal_prediction`
- `disagreement_refinement`
- `spatial_relations`

每个模型在上述五个任务各取一条轨迹，并在 denoise step 0、9 保存完整的 action-to-key attention 和投影结果。

### 2.3 最新因果 pilot

- 模型：`cross_modal_prediction/step_118005.pt`
- 任务：`open_microwave`
- simulator seed：`4300000`
- policy seed：`42`
- 干预比例：目标模态 active layers 内 10% keys
- 干预层：video `[8,10,11,12,13]`，spatial `[0,25,27,28,29]`

## 3. 正式成功率结论

### 3.1 五任务总结果

| 模型 | Clean macro | Randomized macro | 综合成功率 | 相对 baseline |
|---|---:|---:|---:|---:|
| Future-anticollapse baseline | 63.8% | 60.2% | **62.0%** | — |
| Complementary Omega V1 | 62.6% | 59.6% | **61.1%** | -0.9 pp |
| Cross-modal prediction | 59.4% | 59.4% | **59.4%** | -2.6 pp |
| Common/private | 54.6% | 55.0% | **54.8%** | -7.2 pp |
| Sidecar V2 | 54.6% | 54.8% | **54.7%** | -7.3 pp |
| Prediction-level fusion | 54.2% | 51.2% | **52.7%** | -9.3 pp |

### 3.2 可以得到的行为结论

1. **当前总体最强的仍是 Future-anticollapse baseline。** 新结构尚未在综合成功率上稳定超过它。
2. **Complementary Omega V1 最接近 baseline。** 只低 0.9 pp，在 hanging mug、open microwave randomized 和 turn switch 上有局部优势。这个差距可能处于一次评测的随机波动范围内，值得公平复测。
3. **Cross-modal prediction 是当前单机制方案中最好的一项。** 它不增加推理结构，randomized macro 只比 baseline 低 0.8 pp，并将 move stapler randomized 从 52% 提高到 60%。主要损失来自 clean 条件。
4. **复杂结构没有自动转化成更高成功率。** Sidecar V2 具有最完整的五分支、多相机和 raw Omega 设计，但当前权重综合只有 54.7%。结构表达力更强，不等于训练更稳定。
5. **Prediction-level 和 common/private 的跨任务稳定性不足。** 它们在个别任务上能够超过 baseline，但整体下降明显，说明可能存在任务依赖的门控、残差强度或融合时机问题。

### 3.3 必须保留的训练混杂因素

这些新增方案大多从已经收敛的 future-anticollapse checkpoint warm-start，再以 `1e-4` 全量训练 5 epochs；baseline 则是从头训练 5 epochs。因此当前结果严格表达的是：

> 在“从收敛 baseline 继续以原学习率全量 fine-tune”的条件下，简单融合比复杂融合更稳。

它不能严格证明某个架构本身优于或劣于 baseline。公平结构结论需要 `resume: null`、相同初始化策略、相同训练预算和共同评测 seeds。

## 4. Attention 的正确解释方式

### 4.1 Entropy 不是相似度

Attention entropy 衡量一个 query 的概率质量在 keys 上有多分散：

- entropy 高：attention 更分散；
- entropy 低：attention 更集中；
- entropy 不直接表示 video 与 spatial 是否相似；
- entropy 低也不代表关注位置正确，模型可能非常自信地看错区域。

Video/spatial 的相似程度应看 shared-view cosine similarity 或 JS divergence：

- cosine 高表示两个投影方向更一致；
- JS 低表示两个概率分布更接近。

Anti-collapse loss 约束的是表示不要坍缩，并不等价于最小化 attention entropy。后续模型即使继承 anti-collapse 主路径或从其 checkpoint warm-start，也不能由 entropy 单独判断是否“还包含 anti loss 的效果”。

### 4.2 Routing mass 与条件 entropy 是两个问题

- routing mass 回答 action 在该层用了多少 video/spatial/action 信息；
- conditional entropy 回答已经进入某个模态后，注意力在该模态内部是否集中。

一个层可以把 95% 的质量分给 video，但在 video 的 120 个位置上仍然非常分散。因此“video 中间层 routing 很高”不自动意味着“video attention 很集中”。

### 4.3 为什么必须在 active layers 上分析

当某层只给 spatial 1% 的 attention mass 时，讨论该层 spatial entropy 的意义很弱。当前采用如下规则：

1. 对每个模型分别计算五任务平均 routing mass；
2. 按 video、spatial、action 独立选择 top-k active layers；
3. 成功/失败标签不参与层选择；
4. video 指标只在 video-active 层比较，spatial 指标只在 spatial-active 层比较；
5. video/spatial agreement 只在二者 co-active 的层、共同 head-camera 视野内计算。

这避免了只看最后一层，或者把一个模态不工作的层拿来评价该模态质量。

## 5. 30 层的共同功能分工

虽然不同模型的具体层号有偏移，但整体形成了稳定的三阶段结构：

1. **第 0–1 层：spatial 注入。** 第 0 层通常由 spatial routing 主导，负责把 VGGT/Omega 几何信息注入 action 表示。
2. **中间层约第 6–23 层：video 主导。** action-to-video mass 通常最高，模型主要从三相机视觉 token 中读取目标、场景和操作信息。
3. **后段约第 24–29 层：spatial 与 action 回流。** spatial mass 和 action self-attention 增强，可能承担几何校正、动作整合与最终输出组织。

因此不应把 layer 0、14、29 当作完全等价的三个样本：它们承担不同功能。正确做法是先根据 routing 找到对应模态的高流量层，再研究其内部 attention。

## 6. 各模型的 active layers

| 模型 | Video-active | Spatial-active | Action-active | Video/Spatial co-active |
|---|---|---|---|---|
| anticollapse | 6,7,8,11,12 | 0,26,27,28,29 | 19,24,26,27,28 | 1,25,26,27,29 |
| common_private | 9,10,11,12,13 | 0,1,20,27,28 | 8,26,27,28,29 | 2,19,20,26,27 |
| cross_modal_prediction | 8,10,11,12,13 | 0,25,27,28,29 | 1,26,27,28,29 | 25,26,27,28,29 |
| disagreement_refinement | 10,11,15,17,18 | 0,1,26,27,28 | 3,25,26,27,28 | 1,25,26,27,29 |
| prediction_level_fusion | 10,11,13,16,17 | 0,26,27,28,29 | 2,24,26,27,28 | 1,25,26,27,29 |
| spatial_relations | 11,12,13,15,23 | 0,26,27,28,29 | 1,26,27,28,29 | 1,26,27,28,29 |

主要差别不是“某个模型有没有 video/spatial”，而是：

- video 主导期出现得早还是晚；
- spatial 是否只在第 0 层注入，还是在第 20–29 层重新参与；
- action self-attention 是否在早期已经很强；
- video 与 spatial 的 co-active 层是否集中在后段。

## 7. 不同模型的 Attention 风格

以下数值均只在相应模态的 active layers 上计算。

| 模型 | Video entropy | Camera balance | Spatial entropy | Spatial support80 | Action mass | Co-active cosine |
|---|---:|---:|---:|---:|---:|---:|
| anticollapse | 0.960 | 0.839 | 0.666 | 0.122 | 0.246 | 0.168 |
| common_private | 0.844 | 0.763 | 0.905 | 0.374 | 0.207 | 0.418 |
| cross_modal_prediction | 0.845 | 0.795 | 0.845 | 0.286 | 0.219 | 0.351 |
| disagreement_refinement | 0.739 | 0.718 | 0.897 | 0.351 | 0.190 | 0.416 |
| prediction_level_fusion | 0.795 | 0.734 | 0.904 | 0.362 | 0.213 | 0.475 |
| spatial_relations | 0.649 | 0.599 | 0.980 | 0.632 | 0.254 | 0.502 |

### 7.1 Anticollapse

- video entropy 最高，三相机分配最均衡，说明 video 读取最广泛、最分散；
- spatial entropy 最低、support80 最小，说明 spatial 路径反而最集中；
- video/spatial co-active cosine 最低，两个路径并未被强迫指向相同位置；
- action mass 较高。

这不是“anti 的相似度最低”这一单一结论，而是：anti 的 video/spatial 共享视野一致性最低，同时它具有最分散的 video 和最集中的 spatial。它可能依靠两条路径互补，而不是显式对齐。

### 7.2 Common/private

- video 和 spatial 都比较分散；
- co-active cosine 明显高于 anticollapse；
- 符合 common/private 结构会增强共享成分的预期；
- 但正式成功率较低，说明更高的跨模态一致性没有自动转化成更好动作。

### 7.3 Cross-modal prediction

- video、spatial 的集中度处于中间水平；
- camera balance 较高；
- co-active cosine 为 0.351，弱于 common/private、prediction-level 和 spatial-relations；
- 正式成功率是单机制模型里最高，说明“适度对齐、保持各模态差异”可能比强行高度一致更稳。

### 7.4 Disagreement refinement

- video 比 common/private 和 cross-modal 更集中；
- spatial 仍较分散；
- co-active cosine 较高，可能来自冲突条件下的互相修正；
- 尚无匹配的完整五任务正式成功率，不能据 attention 直接排序。

### 7.5 Prediction-level fusion

- video 较集中，spatial 较分散；
- co-active cosine 0.475，为已比较模型中的第二高；
- 正式成功率最低，说明晚融合和高 agreement 并未解决跨任务稳定性。

### 7.6 Spatial relations

- video entropy 最低，注意力最集中；
- spatial entropy 最高、support80 最大，spatial 反而最分散；
- co-active cosine 最高；
- 这说明局部 spatial relation 模块没有简单地产生“更集中的 spatial attention”。它可能传播了局部关系，使 spatial 覆盖更广；是否有益仍需正式成功率和因果实验判断。

## 8. 成功与失败轨迹的相关性

### 8.1 基础指标

| 指标 | 成功均值 | 失败均值 | 成功-失败 | Cohen d |
|---|---:|---:|---:|---:|
| Video entropy | 0.8229 | 0.7848 | +0.0380 | +0.379 |
| Video temporal shift | 0.1112 | 0.0971 | +0.0141 | +0.360 |
| Spatial entropy | 0.8543 | 0.8796 | -0.0253 | -0.249 |
| Spatial temporal shift | 0.0008 | 0.0006 | +0.0002 | +0.629 |
| Action mass | 0.2252 | 0.2170 | +0.0082 | +0.263 |
| Co-active cosine | 0.3932 | 0.3829 | +0.0103 | +0.076 |

探索性现象为：

- 成功轨迹的单个 video query 内部略更分散；
- 成功轨迹的 spatial 略更集中；
- 成功轨迹的 action self-attention mass 略高；
- video/spatial agreement 几乎没有成功/失败区分力；
- 除 spatial temporal shift 外，效应量都较小或中等。

### 8.2 更细的表示指标

| 模态/结果 | Query diversity | Phase separation | Early-late JS | Effective rank norm | Denoise JS |
|---|---:|---:|---:|---:|---:|
| Video success | 0.0200 | 6.364 | 0.0676 | 0.0850 | 0.0242 |
| Video fail | 0.0229 | 6.807 | 0.0777 | 0.0881 | 0.0223 |
| Spatial success | 0.0047 | 1.277 | 0.0059 | 0.3826 | 0.0012 |
| Spatial fail | 0.0047 | 1.244 | 0.0055 | 0.4001 | 0.0011 |
| Action success | 0.0586 | 3.702 | 0.1387 | 0.2299 | 0.0113 |
| Action fail | 0.0721 | 4.266 | 0.1830 | 0.2432 | 0.0106 |

这里出现一个重要但不矛盾的组合：

> 成功轨迹的单个 video query 可以更分散，但不同 action queries 之间反而更一致、更低秩、更稳定。

原因是 entropy 测量“一个 query 在多少 keys 上分配质量”，query diversity 测量“不同 query 的分布彼此差多少”。二者是不同维度。

当前更像是：

- 成功不要求每个 video query 极端尖锐；
- 但失败轨迹的 video/action queries 更容易过度分化；
- 失败轨迹的 early/late action pattern 变化更大；
- spatial 的成功/失败结构差异很小，且整体 denoise JS 极低，说明其 attention 随去噪步相对稳定。

由于只有 30 条轨迹且模型身份与成功标签混杂，这些只能作为候选规律，不能训练一个可靠的“attention 成功分类器”。

## 9. Video、Spatial 与 Action 的关系

### 9.1 Video

- 中间层 routing 最强，是 action 获取视觉信息的主要阶段；
- 不同模型的内部集中度差异很大，entropy 从 0.649 到 0.960；
- 三相机分配不能只看总熵，还应分别看 head、left wrist、right wrist；
- camera balance 高不一定更好：具体任务可能只需要一个腕部或 head view；
- 成功轨迹表现出适度覆盖、较低 query 间分化，而不是简单追求最低 entropy。

### 9.2 Spatial

- 第 0 层承担强 spatial 注入，后段重新增强；
- 原始 spatial 网格为 `24×32`，与 video 的 `12×10` 网格和三相机拼图并非天然一一对应；
- spatial attention 在 denoise 过程中很稳定，但模型之间集中度差异极大；
- spatial-relations 具有最高 spatial entropy，说明局部关系模块可能扩大上下文传播，而不是形成稀疏点关注；
- spatial 是否有效，应结合几何/接触区域和因果干预，不能只用低 entropy 判断。

### 9.3 Action self-attention

- 主要在后层增强，用于把视觉和空间读取结果组织成动作序列；
- 成功轨迹 action mass 略高；
- 失败轨迹 action query diversity、阶段分离和 early-late JS 更高；
- 当前假设是：适量 action self-attention 有益，但过度的 query 分化或阶段漂移可能降低稳定性。

### 9.4 Video 与 Spatial 的关系

- 两条路径在早中层通常不是同时主导；
- 真正适合比较 agreement 的是后段 co-active layers；
- 高 agreement 不是充分条件：prediction-level 和 spatial-relations 的 agreement 很高，但没有证据表明成功率更好；
- 低 agreement 也不一定不好：baseline 可能依靠两个模态提供互补信息；
- 更合理的目标不是“让两张图完全一样”，而是在共同对象/接触区域上有必要的一致性，同时保留 video 语义与 spatial 几何的私有信息。

## 10. 新投影可视化能够说明什么

当前投影方式明确保存：

- action-to-key 原始矩阵；
- video 的 `12×10` 三相机拼图布局；
- spatial 的 `24×32` VGGT patch 网格；
- early/middle/late action-query 聚合；
- raw mass 与 modality-conditional map；
- head、left wrist、right wrist 的 camera allocation；
- centroid、peak、entropy、support80；
- shared head view 的 video/spatial cosine 与 JS；
- denoise step 0 与 9。

可视化的正确用途是：

1. 检查模型是否持续盯住背景、桌面边缘或错误相机；
2. 检查 early/middle/late 动作阶段是否发生合理换挡；
3. 检查 video 与 spatial 是否在共同视野内支持相同操作区域；
4. 为 top-key 因果删除提供具体位置解释。

可视化不能单独证明：

- 热区对应真实目标或接触点；
- attention 是动作变化的原因；
- 更集中或更一致一定产生更高成功率。

因此可视化应保持可选，只对代表性成功/失败样本、关键模型和 active layers 生成；大批量评估保存数值即可。

## 11. Attention 因果反事实结果

### 11.1 实验定义

在同一初始观测下比较：

- `remove_top`：删除目标模态内最高 attention 的 10% keys；
- `remove_random`：删除同样数量的随机 keys；
- 删除后对剩余 keys 重新归一化；
- 只干预该模型相应模态的 active layers。

严格因果比较使用第一个 replan 产生的 24-step action chunk。执行第一步之后环境状态开始分叉，因此后续整条 rollout 只作为闭环结果，不能视为相同输入下的动作差。

### 11.2 Cross-modal prediction pilot

| 条件 | Action RMSE | 归一化 RMSE | Arm RMSE | Gripper RMSE | 最大绝对变化 | 成功 |
|---|---:|---:|---:|---:|---:|---:|
| remove random video | 0.00242 | 0.45% | 0.00255 | 0.00135 | 0.01633 | 否 |
| remove top video | 0.02337 | 4.34% | 0.02523 | 0.00211 | 0.08571 | 是 |
| remove random spatial | 0.00317 | 0.59% | 0.00331 | 0.00211 | 0.01241 | 否 |
| remove top spatial | 0.01425 | 2.64% | 0.01403 | 0.01550 | 0.06122 | 否 |

主要结论：

1. **当前 attention 不是 no-op。** Top-video 删除的动作影响是 random-video 的 9.68 倍；top-spatial 是 random-spatial 的 4.50 倍。
2. **高权重 keys 比同数量随机 keys 更能控制动作。** 这为 attention 可视化提供了初步因果忠实性证据。
3. **该样本对 video 更敏感。** Top-video 的动作变化大于 top-spatial。
4. **Video 主要改变 arm trajectory。** Top-video 的 arm RMSE 很高，但 gripper RMSE 与随机对照接近。
5. **Spatial 同时影响 arm 和 gripper。** Top-spatial 的 arm、gripper RMSE 接近，符合几何/接触信息可能参与抓取开合的解释。
6. **只有 top-video 条件成功。** 这可能表示该场景原有高权重 video keys 存在误导，也可能只是闭环系统被小扰动推入了另一条成功轨迹。一个 seed 不足以支持“删除 video attention 能提升成功率”。

## 12. 什么样的 Attention 更可能产生更好效果

当前结果不支持“entropy 越低越好”“模态越一致越好”或“effective rank 越高越好”这类单调规则。更有希望的 attention 应同时具备：

1. **正确的层级路由**：早层 spatial 注入，中层充分读取 video，后层 spatial/action 完成几何校正与动作整合。
2. **适度而非极端的集中度**：能覆盖目标和操作上下文，但不把质量平均铺满全图，也不自信地锁死在单个错误点。
3. **较低的 query 间无序分化**：不同 action queries 可以分工，但不应形成过高的随机多样性和有效秩。
4. **合理的阶段变化**：early/middle/late 应随接近、接触、操作而换挡，但阶段内需要稳定，early-late 差异不能只是漂移。
5. **去噪稳定性**：step 0→9 可以逐步收敛，但不应大幅跳动；当前 spatial 很稳定，video 更动态。
6. **按任务分配相机**：head 用于全局目标，wrist 用于局部接触；不追求固定的三相机均匀分配。
7. **有限的一致性与明确的互补性**：video/spatial 应在关键操作区域形成共识，同时保留语义和几何各自的私有信息。
8. **因果选择性**：删除 top keys 的影响应稳定大于删除 random keys；保留 top keys 应比保留 random keys 更能保持原动作。
9. **跨任务稳定性**：单任务上漂亮的 attention 或局部成功率提升不能弥补其他任务的大幅退化。

可以将理想模式概括为：

> 模态在正确的层进入，关注覆盖足够但不过度分散，动作阶段之间有结构化变化、阶段内部稳定，高权重区域对动作具有高于随机区域的因果作用。

## 13. 当前模型选择判断

### 13.1 如果目标是当前可用成功率

优先级为：

1. Future-anticollapse baseline；
2. Complementary Omega V1；
3. Cross-modal prediction。

### 13.2 如果目标是低风险继续研究

Cross-modal prediction 最适合继续：

- 推理零新增结构；
- 单机制中成功率最好；
- attention 风格不过度集中也不过度一致；
- 因果 pilot 表明其 top video/spatial keys 确实影响动作。

### 13.3 如果目标是研究完整多模态机制

Sidecar V2 的诊断能力最完整，但当前成功率不足。下一步不应立刻增加更多分支，而应先检查：

- 五分支 gate 是否塌缩；
- 实际 contribution norm 是否过弱或过强；
- modality dropout 是否导致训练不稳；
- common branch 是否只提高 agreement 而没有提供动作增益。

### 13.4 暂不建议依据 attention 单独排名的模型

- Disagreement refinement 和 spatial relations 缺少完整正式成功率；
- Fusion tokens、bilinear、bidirectional、deformable、point-aligned 3D 的正式结果不完整；
- 这些模型可以继续采集诊断，但不应仅凭热力图或 entropy 判断优劣。

## 14. 下一阶段评估计划

### 14.1 因果必要性

对 baseline、Complementary V1、Cross-modal prediction 做：

- 5 个任务；
- 至少 3 个共同 seeds 用于初筛，正式结论建议每格至少 10 个 seeds；
- video/spatial/action 三种模态；
- `remove_top` 与 `remove_random`；
- 5%、10%、20%、40% 删除剂量；
- active layers 与 inactive layers 对照。

核心指标：

```text
necessity_selectivity = effect(remove_top) - effect(remove_random)
```

### 14.2 因果充分性

补充：

- `keep_top`：目标模态内只保留 top keys；
- `keep_random`：只保留等量随机 keys。

若 top attention 真正概括了关键信息，则 keep-top 应比 keep-random 更接近 baseline 动作：

```text
sufficiency_selectivity = effect(keep_random) - effect(keep_top)
```

### 14.3 语义与几何正确性

后续应加入：

- 目标物体 mask 内 attention mass；
- 末端执行器、接触点附近 attention mass；
- attention centroid 到目标/接触点的距离；
- wrist camera 在接触阶段的增益；
- spatial attention 与 depth、表面边界、可达区域的一致性。

这一步能够区分“集中但看错”和“真正关注任务相关区域”。

### 14.4 轨迹级时间分析

当前多层 atlas 主要分析第一次 replan。正式轨迹分析需要沿 rollout 记录：

- 每次 replan 的 active-layer attention；
- 视觉/空间路由随接近、接触、操作、释放阶段的变化；
- attention 突变是否先于动作错误；
- 成功/失败轨迹从哪个阶段开始分叉。

### 14.5 公平训练

最终结构判断必须满足：

- 相同初始化或都从头训练；
- 相同训练数据、step 数和学习率预算；
- 相同 checkpoint 选择规则；
- 共同任务、共同 seeds、相同 clean/randomized 设置；
- 报告置信区间，而非只给单个成功率。

## 15. 目前结论的可信度分级

### 高可信度

- baseline 当前综合成功率最高；
- V1 和 Cross-modal prediction 是当前最接近 baseline 的新方案；
- 30 层存在早期 spatial、中期 video、后期 spatial/action 的共同功能分工；
- 不同模型确实形成了显著不同的 attention 集中度和跨模态一致性；
- 最新因果实现真实改变推理输出，top-key 的影响显著大于等量 random-key。

### 中等可信度

- 成功轨迹倾向于更稳定、更低 query diversity 的 video/action 表示；
- spatial 略集中可能有益；
- 高 agreement 不是成功率的充分条件；
- Cross-modal prediction 的适度对齐可能比强融合更稳。

### 低可信度、需要更多实验

- 删除 top video attention 能普遍提高成功率；
- 某个固定 entropy 区间可以直接预测模型优劣；
- spatial-relations 的高 spatial entropy 一定有害；
- 某个模型在一条成功/失败轨迹上的热区可以代表其总体行为。

## 16. 最终总结

当前最重要的认识有五点：

1. **成功率仍是最终标准，但不能解释为什么成功。** 当前 baseline 最强，V1 最接近，Cross-modal prediction 是最稳的单机制候选。
2. **Attention 必须按模态 active layers 分析。** 早层、中层、后层承担不同功能，只看 layer 29 或固定三层会遗漏主要机制。
3. **Entropy 不是相似度，也不存在越低越好的简单关系。** 成功轨迹可能在单 query 内保持适度覆盖，同时在 query 之间更稳定。
4. **高 agreement 不等于更高成功率。** Video 与 spatial 的有效关系应是关键位置上的共识加模态私有信息，而不是整张图强制相同。
5. **Top attention 已有初步因果意义。** 在最新 Cross-modal prediction pilot 中，top-video 和 top-spatial 删除分别比随机删除产生 9.68 倍和 4.50 倍的动作影响。但是否能预测总体成功率，仍需多任务、多 seed、剂量曲线和 keep-top 充分性实验。

因此，后续模型筛选不应寻找一个单独的“最好 entropy”，而应联合使用：正式成功率、active-layer routing、模态内结构、阶段稳定性、语义/几何正确性，以及 top-vs-random 因果选择性。

## 17. 结果与实现索引

- 成功率与架构复核：`.result_analys/recent_image_spatial_experiments_20261008.md`
- Active-layer 总结：`attention_all_layers_controlled_20261008_30layer/active_layer_analysis/REPORT.md`
- 结构指标总结：`attention_all_layers_controlled_20261008_30layer/representation_analysis/REPORT.md`
- 每模型/任务 atlas：`attention_all_layers_controlled_20261008_30layer/active_layer_analysis/atlases/`
- Co-active atlas：`attention_all_layers_controlled_20261008_30layer/active_layer_analysis/coactive_atlases/`
- 因果 pilot：`/mnt/data/oss/data/evaluate_results/robotwin/attention_counterfactual_20261010_attention_cf_pilot/`
- 评估协议：`docs/attention_evaluation_protocol.md`
- 表示分析脚本：`scripts/analyze_attention_representation.py`
- 因果运行脚本：`scripts/run_attention_counterfactual_eval.sh`
- 因果汇总脚本：`scripts/analyze_attention_counterfactual.py`
