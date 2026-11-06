# FastWAM Spatial / Attention 实验总账

更新时间：2026-10-13  
范围：当前仓库中的实现、OSS checkpoint、RoboTwin 闭环结果、attention 诊断与因果实验。

---

## 0. 如何阅读这份文档

这份文档不按代码提交时间排列，而按研究问题分层：

1. **基础 spatial 表示**：Omega 应该如何变成 WAM 可用的 token；
2. **时序与 anti-collapse**：怎样让 spatial representation 更可用；
3. **直接干预 Action→Spatial attention**：怎样改变 action 读取 spatial 的位置；
4. **Image/Spatial 互补架构**：怎样让两种模态独立贡献，而不是单向复制；
5. **训练目标与模态内建模**：不直接重写 attention，而是改善表示；
6. **替代融合算子**：在原 MoT 外增加 action residual；
7. **论文启发的新实现**：已有代码但尚未形成正式结果的方向；
8. **Attention 诊断与因果验证**：现有结果究竟支持到哪里。

### 0.1 状态标记

| 标记 | 含义 |
|---|---|
| **正式结果** | 五任务或十六任务闭环评测，clean/randomized 各有明确成功率 |
| **部分结果** | 任务未跑齐、某个 setting 缺失，不能进入完整排名 |
| **诊断结果** | 有 attention、表示指标或反事实动作差，但不等于成功率提升 |
| **有 checkpoint** | 已训练出权重，但没有完整有效闭环结果 |
| **仅实现** | 有代码/config，尚未发现对应 checkpoint 或正式结果 |
| **复现风险** | 历史 checkpoint/结果存在，但当前关键源码为空或缺失 |

### 0.2 评测口径

- 核心五任务：`hanging_mug`、`move_stapler_pad`、`open_microwave`、`place_can_basket`、`turn_switch`。
- 正式五任务结果：每个任务 clean 100 episodes、randomized 100 episodes，共 1000 episodes/模型。
- 十六任务结果来自另一组完整评测；可以在该组内部比较，但不能把其 78% 直接与五任务组的 62% 当作同一难度下的差距。
- 本文不比较同一方法的不同 step，也不据 checkpoint step 挑选最优结果；每个方法只报告既有固定评测所对应的 checkpoint。
- 多数近期融合变体从已收敛的 anti-collapse checkpoint warm-start，再以 `1e-4` 全量训练 5 epochs；因此它们不是严格的同初始化架构比较。

---

## 1. 一页结论

### 1.1 当前最重要的行为结果

1. **十六任务上，Future-128 与原 baseline 基本持平。** Future-128 为 78.09%，baseline 为 78.03%，差异仅 +0.06 pp；普通 Perceiver-64 为 77.13%。
2. **核心五任务上目前有两个 62.0%：Future-anticollapse 与 Multiscale deformable fusion。** 后者不是全面提升：clean 低 3.0 pp、randomized 高 3.0 pp，综合恰好持平。
3. **Complementary Omega V1 是最接近基线的简单显式互补结构，综合 61.1%。** 它明显优于更复杂的 Sidecar V2（54.7%）。
4. **旧 A→V→S bridge 中，route 最好（60.2%），shared-k 为 56.3%，bias 为 55.2%。** 但 bias/route 存在采集错误、推理 stale L2P 和几何映射问题，不能把现有热图或差距干净归因于算法思想。
5. **只增加复杂融合并不会自动更好。** Bilinear 为 57.6%，bidirectional co-attention 为 55.6%，fusion tokens 为 55.0%，disagreement refinement 为 47.6%。
6. **“attention 越尖越好”与“video/spatial 越一致越好”都没有被现有结果支持。** 最强 anti-collapse 的 spatial attention 很集中，但 video/spatial cosine 反而最低；高 agreement 的模型并没有更高成功率。
7. **Attention 不是纯可视化幻觉。** 一个严格的 top-vs-random pilot 中，删除 top video/spatial keys 对动作的影响分别是删除等量随机 keys 的 9.68 倍和 4.50 倍；但样本只有一个任务、一个 seed。

### 1.2 当前最值得继续的三条线

| 优先级 | 方向 | 原因 |
|---|---|---|
| P0 | Multiscale deformable fusion | 唯一达到 62.0% 的新融合算子，randomized 为当前最高 63.2%；需要复测与公平训练确认 |
| P0 | Grid middle-layer attention copy | 最直接回答“只在 video 主导中层借用 A→V 的位置分布是否有效”，且保留其他层的原生 A→S |
| P1 | Complementary V1 / Cross-modal prediction | 前者显式互补且仅低 0.9 pp，后者推理零新增结构且是较稳的单机制方案 |

---

## 2. 正式成功率总表

### 2.1 十六任务完整评测

| 方法 | Clean | Randomized | 综合 | 相对十六任务 baseline | 任务数 |
|---|---:|---:|---:|---:|---:|
| Perceiver Future-128, step 290215 | 76.50% | **79.69%** | **78.09%** | +0.06 pp | 16 |
| 原 baseline, step 072555 | **77.19%** | 78.88% | 78.03% | — | 16 |
| Perceiver-64, step 290215 | 76.56% | 77.69% | 77.13% | -0.91 pp | 16 |

解释：Future-128 的收益主要来自 randomized（+0.81 pp），clean 反而下降 0.69 pp；当前只能说两者总体持平，不能宣称 future objective 已稳定提升十六任务表现。

### 2.2 核心五任务完整评测

下表将当前磁盘上已完成的正式五任务结果与历史聚合结果合并。`Δ` 均相对 Future-anticollapse 的 62.0%。

| 排名 | 方法 | 实验方向 | Clean | Randomized | 综合 | Δ |
|---:|---|---|---:|---:|---:|---:|
| 1 | Future-anticollapse | 时序 + 防坍缩 | **63.8%** | 60.2% | **62.0%** | — |
| 1 | Multiscale deformable fusion | 稀疏多尺度融合 | 60.8% | **63.2%** | **62.0%** | 0.0 pp |
| 3 | Complementary Omega V1 | 双专家 + 独立 gate | 62.6% | 59.6% | **61.1%** | -0.9 pp |
| 4 | AS route | A→V→S 硬路由 | 60.4% | 60.0% | **60.2%** | -1.8 pp |
| 5 | Cross-modal prediction | 训练期跨模态预测 | 59.4% | 59.4% | **59.4%** | -2.6 pp |
| 6 | Future-64 | spatial future objective | 60.4% | 58.2% | **59.3%** | -2.7 pp |
| 7 | Omega register | register token | 56.4% | 62.0% | **59.2%** | -2.8 pp |
| 8 | Perceiver-64 | spatial 压缩 | 57.4% | 59.4% | **58.4%** | -3.6 pp |
| 9 | VGDP | 历史 attention 变体 | 55.8% | 59.8% | **57.8%** | -4.2 pp |
| 10 | Low-rank bilinear fusion | 和/差/低秩乘积 | 56.8% | 58.4% | **57.6%** | -4.4 pp |
| 11 | Omega MoT-DiT | 直接 spatial token | 58.4% | 54.4% | **56.4%** | -5.6 pp |
| 12 | AS shared-k | 共享 key 空间 | 57.6% | 55.0% | **56.3%** | -5.7 pp |
| 13 | Bidirectional co-attention | 双向 dense cross-attn | 55.2% | 56.0% | **55.6%** | -6.4 pp |
| 14 | Spatial relations | spatial 局部关系 | 58.2% | 52.8% | **55.5%** | -6.5 pp |
| 15 | AS bias | video prior 注入 A→S logits | 54.0% | 56.4% | **55.2%** | -6.8 pp |
| 16 | Fusion tokens | 8-token 融合瓶颈 | 54.0% | 56.0% | **55.0%** | -7.0 pp |
| 17 | Common/private | 共享/私有分解 | 54.6% | 55.0% | **54.8%** | -7.2 pp |
| 18 | Complementary Sidecar V2 | 五分支 sidecar | 54.6% | 54.8% | **54.7%** | -7.3 pp |
| 19 | Perceiver-256 | 更长 spatial latent | 53.8% | 55.4% | **54.6%** | -7.4 pp |
| 20 | Perceiver-128 | 更长 spatial latent | 54.8% | 53.2% | **54.0%** | -8.0 pp |
| 21 | Prediction-level fusion | 最晚期动作专家融合 | 54.2% | 51.2% | **52.7%** | -9.3 pp |
| 22 | Disagreement refinement | 冲突触发双向修正 | 47.6% | 47.6% | **47.6%** | -14.4 pp |

注意：这是一张“结果总账”，不是完全公平的架构排行榜。尤其 warm-start、继续训练预算与旧实验初始化不同，正式论文结论需要相同初始化或 continued-training baseline。

### 2.3 关键方法的任务级结果

每格为 `clean / randomized`。

| 方法 | hanging mug | move stapler | open microwave | place can | turn switch |
|---|---:|---:|---:|---:|---:|
| Future-anticollapse | 64 / 53 | 52 / 52 | 70 / 56 | **72 / 73** | 61 / 67 |
| Multiscale deformable | 58 / 52 | 53 / 56 | **70 / 70** | 64 / 65 | 59 / **73** |
| Complementary V1 | **69 / 56** | 47 / 51 | 67 / 59 | 67 / 64 | **63 / 68** |
| Cross-modal prediction | 57 / 55 | 45 / **60** | 64 / 56 | **73** / 62 | 58 / 64 |
| Bilinear fusion | 57 / 55 | **59 / 60** | 56 / 61 | 51 / 54 | 61 / 62 |
| Bidirectional co-attn | 58 / 53 | 46 / 54 | 46 / 37 | 70 / 73 | 56 / 63 |
| Spatial relations | 52 / 44 | 59 / 61 | 61 / 42 | 65 / 51 | 54 / 66 |
| Disagreement refinement | 55 / 39 | 38 / 55 | 44 / 32 | 49 / 50 | 52 / 62 |

最明显的模式是：

- Deformable 的优势主要来自 `open_microwave randomized`（+14 pp）与 `turn_switch randomized`（+6 pp），但 `place_can_basket` 两个 setting 均下降 8 pp。
- Complementary V1 在 hanging mug 和 turn switch 更强，但 move stapler 和 place can 的损失抵消了收益。
- Bilinear 比 fusion tokens、bidirectional 更稳，但没有任何宏平均上的突破。
- Disagreement refinement 并没有表现出“冲突时修正”的预期收益，尤其 clean 明显退化。

### 2.4 部分或无效结果

| 方法 | 当前结果 | 为什么不能进入完整排名 |
|---|---|---|
| GeoHAT | clean 仅 4 个有效任务；randomized 5 个任务为 60.2% | `place_can_basket clean` 缺失；当前主实现文件为空，存在复现风险 |
| Point-aligned 3D | 截至核对时仅 `hanging_mug=58/55`，综合 56.5% | 其余四任务尚未发现完成结果 |
| Spotlight | 找到 checkpoint/结果目录，但未发现有效成功率 | summary 为 null 或任务未完成；当前主实现文件为空 |
| Fusion tokens 的早期批次 | 五个 summary 均为 null | 后续有效批次已得到 55.0%，早期空结果不计入 |

---

## 3. 实验方向一：基础 Spatial 表示

### 3.1 直接 Omega / MoT

**做法**：把 VGGT-Omega spatial token 作为 MoT 中的新模态，让 action 与 video、spatial 共同建模。

**效果**：五任务综合 56.4%，比早期原始 FastWAM 结果高，但低于 Perceiver/Future/anti-collapse 主线。

**分析**：直接加入 spatial 证明了几何表征可被模型使用，但 token 长、空间尺度不同、attention 难学，使它不足以成为最终结构。

### 3.2 Register

**做法**：利用 Omega register 作为紧凑场景 token。

**效果**：综合 59.2%，randomized 62.0%，但 clean 56.4%。

**分析**：紧凑全局 token 对 randomized 有帮助，但 register 的 attention 定义与 patch/Perceiver 不同，不能用其极尖 patch 图直接宣称空间定位更准确。

### 3.3 Perceiver 压缩

**做法**：用固定 learnable latent cross-attend 768 个 Omega patch，将长 spatial 序列压为 64/128/256 tokens。

**效果**：普通五任务结果中，64 latent 为 58.4%，128 为 54.0%，256 为 54.6%。十六任务上的 Perceiver-64 为 77.13%。

**分析**：增加 latent 数没有形成单调收益；固定 latent→patch attention 又很容易相似、分散，使 action→latent 的差异在投影回 patch 后被抹平。

---

## 4. 实验方向二：Future 与 Anti-collapse

### 4.1 Spatial future objective

**做法**：训练时预测最后一帧 spatial，使当前表示包含动作相关的未来几何变化；推理 action 不读取 future token。

**效果**：Future-64 五任务 59.3%；Future-128 十六任务 78.09%，与十六任务 baseline 的 78.03% 持平。

**分析**：future objective 在 randomized 上更有希望，但现有十六任务结果只是近似等价，不足以证明稳定增益。

### 4.2 Anti-collapse

**做法**：在 future 主线上增加 diversity/variance 约束，避免 Perceiver latent 退化为相似表示。

**效果**：核心五任务 62.0%，是长期主 baseline，也是已正式评测方法中的最高结果之一。

**Attention 效果**：action→latent 明显更集中，归一化熵约 0.85–0.87；普通 Perceiver 通常约 0.99。但其 patch-level 熵仍约 0.89，与普通 Perceiver-64 的约 0.884 很接近。

**结论**：anti-collapse 的收益更可能来自“latent 可区分、action 能选择 latent”，而不是已经解决了原图空间注意力聚焦问题。

---

## 5. 实验方向三：直接干预 Action→Spatial Attention

### 5.1 五个早期 AS bridge

| 方法 | 做法 | 当前状态 | 行为结果 |
|---|---|---|---:|
| AS align | 用 KL/JS 让 A→S 对齐 stop-gradient 的 A→V→S target | 仅实现；checkpoint 目录无有效权重 | — |
| AS bias | mask 自由 A→S，把 A→V→S 作为 logit prior | 正式五任务 | 55.2% |
| AS route | mask 自由 A→S，直接用 A→V→S 权重读取 spatial value | 正式五任务 | 60.2% |
| AS fuse | 先将 spatial 绑定到 video token，再弱化自由 A→S | 仅实现；未发现标准 checkpoint | — |
| AS shared-k | 将 spatial key 映到可与 video key 比较的空间 | 正式五任务 | 56.3% |

#### 已确认的问题

1. **Bias/route 的旧 spatial 热图抓错了分支。** recorder 保存的是已经被 mask 的原生 A→S，所以全部为零；真实 bridge attention 当时没有落盘。
2. **推理存在 stale L2P bug。** `_as_l2p` 在后续 replan/episode 没有及时更新，bias/route 可能使用第一次观测的 latent→patch 映射。训练每 step 会清理，因此该生命周期 bug 主要出现在测试推理。
3. **旧映射几何不正确。** 它把 head-only Omega `24×32` 以一维插值映射到包含 head/双腕相机的 Wan `12×10` 拼图，既混淆视野又破坏二维位置。

因此：AS route 的 60.2% 是真实闭环行为结果，但不能把它解释成“正确的 A→V→S 几何投影得到 60.2%”；旧 bias/route attention 图也不能用于评价 bridge 是否集中。

### 5.2 严格 Attention Copy

| 变体 | Spatial value | 干预层 | 关键约束 | 当前状态 |
|---|---|---|---|---|
| Copy-perceiver | Perceiver latent | 全层 | head A→V 经二维 resize，再通过 L2P 转到 latent | 已训练到 step 030000；无正式成功率 |
| Copy-grid | `24×32→8×10` Omega grid | 全层 | 80 个 head-video 权重逐位置复制给 80 个 Omega token | 已训练到 step 090000；无正式成功率 |
| Copy-grid-middle | 同上 | 默认 `[6,7,8,11,12]` | 中层复制；其他层保持原生 A→S | 已训练到 step 030000；无正式成功率 |

Copy-grid 的数学/可视化验证已经通过：在 layer 0、14、29，denoise step 0/9，以及 early/middle/late/all action query 组上，复制前后的 head mass 误差和 conditional-map 最大误差均为 **0**。

但这一验证只说明“复制实现正确”，不说明策略更好。三个训练目前处于不同 step，不能直接横向比较；应在预先固定的共同终点分别做一次正式评测，而不是挑不同 step 的最佳结果。

### 5.3 这一方向目前支持什么

- 硬 route 明显好于 bias/shared-k，但尚未超过 anti-collapse。
- 几何正确、只取 head camera 的复制已经实现并通过数值验证。
- 中层复制比全层复制更符合已观察到的层级分工，但尚无闭环结果，因此仍是待验证假设。
- “让 spatial 完全复制 video”可能丢掉互补性；middle-layer copy 的价值正是将强约束限制在 video 主导期。

---

## 6. 实验方向四：Image / Spatial 显式互补架构

### 6.1 Complementary Omega V1

**做法**：

- 将 raw Omega 从 `24×32` 二维池化为 `8×10`；
- action 分别读取 video 与 spatial；
- 每层、每 head、每 action token 用两个独立 sigmoid gate 控制两支；
- 两支可以同时开或同时关；
- 使用 modality dropout 与零初始化 correction。

**效果**：clean 62.6%、randomized 59.6%、综合 61.1%，仅比 anti-collapse 低 0.9 pp。

**分析**：这是目前最稳定的显式双专家方案。简单、位置明确的 raw grid 比强制对齐或复杂 common/private 分解更稳。局限是它替换了原 Perceiver spatial 路径，warm-start 时并非严格函数等价。

### 6.2 Complementary Sidecar V2

**做法**：保留原 Perceiver+MoT 主路径，再增加 head/left wrist/right wrist/raw Omega/common 五个 sidecar 分支；Omega 用 coarse-to-fine 读取，gate 同时查看 entropy、peak 与跨模态 agreement。

**效果**：综合 54.7%，比 V1 低 6.4 pp。

**分析**：更完整的分支、更丰富的 gate 输入没有转化为性能。可能原因包括 gate 塌缩、实际 correction 过弱/过强、modality dropout 不稳、共同分支提升 agreement 却不提升动作。现阶段不应继续堆更多分支，应先审计 gate 与 contribution norm。

---

## 7. 实验方向五：训练目标与模态内建模

### 7.1 Cross-modal prediction

**做法**：训练时让 video summary 预测 stop-gradient spatial summary，反向也预测；加 variance anti-collapse。推理时不增加模块。

**效果**：59.4%，其中 clean/randomized 都为 59.4%。

**分析**：它是推理零额外开销的最佳单机制方案，attention 风格也处于不过度集中、不过度一致的中间区域。但综合仍低于基线 2.6 pp。

### 7.2 Common/private

**做法**：把 action 从 video/spatial 的 readout 拆成 common、video-private、spatial-private，并用 decorrelation loss 分离共同与私有成分。

**效果**：54.8%。

**分析**：跨模态 cosine 提高到 0.418，但成功率下降 7.2 pp，说明“更一致”不是目标本身；分解约束可能损伤了任务需要的模态特有信息。

### 7.3 Disagreement refinement

**做法**：用两模态 readout 的 cosine disagreement 控制双向 MLP correction，只在冲突大时增强修正。

**效果**：47.6%，当前完整新方案中最低。

**分析**：feature-level cosine 冲突不是可靠性或“谁错了”的充分指标；当两模态表达空间不同，天然 disagreement 可能触发错误修正。

### 7.4 Spatial local relations

**做法**：raw Omega 进入 Perceiver 前，以 `3×3` 邻域均值、中心-邻域差和二维坐标生成局部 residual。

**效果**：55.5%。

**Attention 效果**：spatial entropy 最高、support80 最大，即 spatial 覆盖反而最广。

**分析**：局部关系传播扩大了上下文，而没有让 spatial 聚焦；它在 clean 上尚可，但 randomized 明显下降。不能把“有局部几何”直接等同于“有任务相关聚焦”。

---

## 8. 实验方向六：替代融合算子

这些方法保留 stock MoT，再只向 action token 添加零初始化 residual。

| 方法 | 核心机制 | Clean | Randomized | 综合 | 当前判断 |
|---|---|---:|---:|---:|---|
| Multiscale deformable | spatial context 预测 reference/offset，在 head video 的 `8×10/4×5/2×3` 每尺度采 4 点 | 60.8% | **63.2%** | **62.0%** | 当前最有价值的新结果；提升集中在 randomized |
| Low-rank bilinear | 两支 readout 的和、差与 rank-32 乘积 | 56.8% | 58.4% | 57.6% | 比多数复杂融合稳，但无整体突破 |
| Bidirectional co-attn | image↔spatial dense 双向更新，再供 action 读取 | 55.2% | 56.0% | 55.6% | 易过早同质化；open microwave 明显退化 |
| Fusion tokens | 8 个 bottleneck token 先读 image 再读 spatial，action 再读取 | 54.0% | 56.0% | 55.0% | 瓶颈过强或读取次序带来信息损失 |
| Point-aligned 3D | depth/FoV 对齐 image cell 与 3D embedding | 仅一任务 | 仅一任务 | 56.5%* | 正在形成结果，不能排名 |

`*` Point-aligned 3D 的 56.5% 只来自 `hanging_mug=58/55`。

### 8.1 为什么 Deformable 值得重视

- 它不是让 video 全面控制 spatial，而是用 spatial context 决定从 video 哪些局部、多尺度位置取信息；
- 它保留原 MoT 主路径，新分支只做 residual，优化风险比替换主干低；
- 稀疏采样为“关注关键区域”提供了结构先验，又不像硬 top-k 那样不可恢复地删 token；
- 结果显示它更偏向提升 randomized robustness，而不是 clean 精度。

同时必须保留限制：当前它只是与 anti-collapse 综合持平，而且训练流程存在 warm-start/continued-training 混杂，尚不能写成“显著优于 baseline”。

---

## 9. 实验方向七：论文启发与新实现

| 方法 | 借鉴点 / 本地实现 | 代码状态 | Checkpoint | 正式结果 |
|---|---|---|---|---|
| 3D-Mix | semantic/global video 与 Perceiver geometry 通过 gate 混合 | 已实现、独立 config | step 118005 | 未发现匹配五任务结果 |
| RetoVLA-style | Omega register 经 injector 变成只供 action 使用的 gated K/V | 已实现、独立 factory | 未发现 | 无 |
| Seeker-style | task text + proprio 条件 query，迭代 refine spatial patches | 已实现、独立 config | 未发现 | 无 |
| AVA-style | language + recurrent state 对 patch 软加权，episode reset 清状态 | 已实现、独立 config | 未发现 | 无 |
| Attention sharpen | temperature/top-k 的直接锐化 | 当前相关主文件为空 | 不应新启实验 | 无可信结果 |
| GeoHAT / Spotlight / VGDP | 历史 spatial-attention 方案 | checkpoint/部分结果仍在，但当前主实现文件为空 | 有 | GeoHAT 部分、VGDP 57.8%、Spotlight 无有效值 |

这一组必须区分“论文思想已接入”和“方法已经验证”。目前只有 3D-Mix 发现标准 step 118005 checkpoint；RetoVLA、Seeker、AVA 仍应视为代码候选，而不是实验结论。

GeoHAT、Spotlight、VGDP 的 checkpoint 和结果可以作为历史记录保留，但关键 Python 文件当前只有 1 byte。若要写进论文方法或重跑，必须先从 git 历史/备份恢复并验证源码，不能仅凭 config 和旧权重描述实现。

---

## 10. Attention 结果总整理

### 10.1 30 层共同分工

六模型、五任务、30 层共 900 个 layer records 显示：

1. **0–1 层：spatial 注入**；
2. **约 6–23 层：video 主导**；
3. **约 24–29 层：spatial 与 action 回流**。

以 anti-collapse 为例：

| 功能 | Active layers |
|---|---|
| Video-active | 6, 7, 8, 11, 12 |
| Spatial-active | 0, 26, 27, 28, 29 |
| Action-active | 19, 24, 26, 27, 28 |
| Video/Spatial co-active | 1, 25, 26, 27, 29 |

这支持“干预应 layer-aware”，也正是 middle-layer copy 的动机；但它还没有证明复制这些层一定提高成功率。

### 10.2 模型级 attention 指标

| 模型 | Video entropy | Spatial entropy | Spatial support80 | Action mass | Co-active cosine | 五任务成功率 |
|---|---:|---:|---:|---:|---:|---:|
| Anti-collapse | 0.960 | **0.666** | **0.122** | 0.246 | 0.168 | **62.0%** |
| Cross-modal prediction | 0.845 | 0.845 | 0.286 | 0.219 | 0.351 | 59.4% |
| Common/private | 0.844 | 0.905 | 0.374 | 0.207 | 0.418 | 54.8% |
| Prediction-level fusion | 0.795 | 0.904 | 0.362 | 0.213 | 0.475 | 52.7% |
| Disagreement refinement | 0.739 | 0.897 | 0.351 | 0.190 | 0.416 | 47.6% |
| Spatial relations | **0.649** | 0.980 | 0.632 | 0.254 | **0.502** | 55.5% |

指标定义：

- **Video/Spatial entropy**：进入该模态后，attention 在 token 内部有多分散；不是模态使用量。
- **Spatial support80**：覆盖 80% spatial attention mass 所需的 token 比例，越小越集中。
- **Action mass**：action query 分给 action keys 的 routing mass。
- **Co-active cosine**：video 与 spatial 都活跃的层中，共享 head-camera 视野内两张 attention map 的方向一致性。

现有数据最明确的反例是：anti-collapse 的 spatial 最集中、成功率最高，但 video/spatial 一致性最低；spatial-relations 的一致性最高、video 最集中，却没有更高成功率。因此不能把单个 entropy/cosine 指标当作模型选择目标。

### 10.3 成功/失败相关性

探索性样本中，成功轨迹表现为：spatial 略集中、单 query video 略分散、action self-attention 略高、video/action query 间分化更小。多数效应量很小或中等，且模型身份与成功标签混杂。

这部分只能提出候选规律，不能形成“达到某个 entropy 就会成功”的判断器。

### 10.4 因果 pilot

Cross-modal prediction、`open_microwave`、同一 seed、同一初始观测：

| 干预 | Action RMSE | 对应 random RMSE | Top/Random |
|---|---:|---:|---:|
| 删除 top 10% video keys | 0.02337 | 0.00242 | **9.68×** |
| 删除 top 10% spatial keys | 0.01425 | 0.00317 | **4.50×** |

它证明高 attention keys 对动作确实更有影响，但没有证明这些 keys 一定“正确”，也没有证明删除/锐化它们会普遍提高成功率。

---

## 11. 当前结论的证据等级

### 高可信度

- Future-anticollapse 与 Multiscale deformable 在当前五任务结果中并列 62.0%。
- Deformable 的收益主要来自 randomized，尤其 open microwave；它不是所有任务普遍提升。
- Complementary V1 明显比复杂 Sidecar V2 稳。
- MoT 具有早期 spatial、中期 video、后期 spatial/action 的层级分工。
- Bias/route 旧热图记录了被 mask 的分支；stale L2P 与一维跨视野映射是真实问题。
- Copy-grid 的 attention 权重复制在已检查样本上数值完全一致。

### 中等可信度

- Anti-collapse 改善了 latent 可选择性，但没有解决 patch-level 聚焦。
- Cross-modal prediction 的弱约束比强制 common/private 或 disagreement correction 更稳。
- 中层干预比全层强制复制更符合模型自身的功能分工。
- Deformable 的稀疏、多尺度、soft sampling 是当前更有希望的 attention 优化形式。

### 尚未得到支持

- attention 越尖，成功率就越高；
- video/spatial attention 越相似，成功率就越高；
- A→V 始终比 A→S 正确，因此 spatial 应在所有层复制 video；
- Seeker、AVA、RetoVLA、3D-Mix 已经优于 baseline；
- 一个任务或一条漂亮热图能够代表整体模型；
- 当前 warm-start 排名等价于架构的公平排名。

---

## 12. 实现、训练与评测状态矩阵

| 实验组 | 代码/config | Checkpoint | 正式闭环 | Attention/机制诊断 | 下一缺口 |
|---|---|---|---|---|---|
| Baseline / Perceiver / Future / Anti | 完整 | 有 | 5/16 任务 | 完整 | 公平 continued-training control |
| AS bias/route/shared-k | 完整 | step 118005 | 5 任务 | 旧 bias/route 采集无效 | 用修复后的 recorder 复核 |
| AS align/fuse | 完整 | 无有效标准权重 | 无 | 无 | 先决定是否仍值得训练 |
| Copy-perceiver | 完整 | step 030000 | 无 | 实现级验证 | 等共同固定终点再评测 |
| Copy-grid | 完整 | step 090000 | 无 | 数值复制已验证 | 正式五任务评测 |
| Copy-grid-middle | 完整 | step 030000 | 无 | 小 tensor/joint-cached 验证 | 正式五任务评测 |
| Complementary V1/V2 | 完整 | step 118005 | 5 任务 | 部分完整 | 审计 gate/contribution |
| 单机制五方案 | 完整 | step 118005 | 5 个均已有完整五任务结果 | 六模型 atlas | 公平重训 |
| 五个替代融合算子 | 完整 | step 118005 | 4 个完整，Point3D 部分 | 不齐 | 补 Point3D 其余任务 |
| 3D-Mix | 完整 | step 118005 | 无 | 无 | 固定 checkpoint 五任务评测 |
| RetoVLA / Seeker / AVA | 完整 | 未发现 | 无 | 无 | 训练前先做最小 smoke |
| GeoHAT / Spotlight / VGDP | 当前源码缺失 | 有历史权重 | 部分/完整不一 | 不齐 | 恢复源码后才能复现 |

注：表中“单机制五方案”均已有当前闭环结果；旧 2026-10-10 报告把 disagreement 与 spatial-relations 写成缺少正式结果，现已被 10 月 10–11 日的新结果更新。

---

## 13. 建议的实验收敛顺序

### 第一优先级：把已有强信号变成可靠结论

1. 对 **anti-collapse 与 deformable** 使用共同 seeds 复测；报告任务级 bootstrap 置信区间。
2. 增加相同额外训练预算的 anti-collapse continued-training control，排除“新方案只是多训了 5 epochs”。
3. 不做 checkpoint step sweep；每种方法预先固定一个终点，避免选择偏差。

### 第二优先级：回答 attention 干预问题

1. 等 Copy-grid、Copy-grid-middle、Copy-perceiver 到共同预定终点；
2. 先做五任务小规模共同 seeds 筛选，再对候选做正式 100-episode clean/randomized；
3. 同时保存原生 A→S、复制目标、最终生效 A→S，验证“复制正确”和“行为有效”两件不同的事；
4. 核心比较是：全层复制 vs 中层复制 vs 原生 attention，而不是比较不同训练 step。

### 第三优先级：机制验证

对 anti-collapse、deformable、V1 和最佳 copy 方案做多 seed：

- `remove_top` vs `remove_random`；
- `keep_top` vs `keep_random`；
- 5/10/20/40% 剂量曲线；
- active vs inactive layer 对照；
- 轨迹中接近、接触、搬运、释放阶段的 attention 变化。

---

## 14. 数据来源与过期提醒

### 当前使用的主要来源

- `.result_analys/experiment_summary_latest.csv`：截至 2026-09-29 的基础/AS/Perceiver 聚合；
- `.result_analys/matched_comparisons.csv`：十六任务与早期五任务 matched comparison；
- `docs/current_evaluation_conclusions_20261010.md`：V1/V2/单机制与 30 层 attention 总结；
- `.result_analys/recent_image_spatial_experiments_20261008.md`：12 个 image/spatial 方案的实现细节；
- `.result_analys/as_spatial_attn_diagnosis.md`：AS 平铺、recorder、stale L2P 与几何映射诊断；
- `.result_analys/attention_findings.md`：Perceiver/AS 的分层 attention 汇总；
- `.result_analys/as_copy_grid_validation_step118005/validation.json`：严格 copy 的数值验证；
- `/mnt/data/oss/data/evaluate_results/robotwin/mix5_*`：截至 2026-10-13 直接核对的最新闭环 summary；
- `/mnt/data/oss/data/ckpt/fastwam/`：checkpoint 实际存在性与最新文件核对。

### 已过期内容

- 2026-10-08 文档中“Fusion tokens/Bilinear summary 全为 null、Deformable/Point3D 无结果”的状态已经部分过期；Fusion tokens、Bilinear、Bidirectional、Deformable 均已有完整有效结果，Point3D 已有一个任务。
- 2026-10-10 总报告中“Disagreement refinement 与 Spatial relations 缺正式成功率”的状态已经过期；二者现已完成五任务。
- `success_rates_latest.csv` 与 `experiment_summary_latest.csv` 的生成时间是 2026-09-29，尚未纳入 10 月的新融合结果；因此本文对新结果直接读取各实验 `summary.json`，而不是只依赖旧 CSV。

---

## 15. 最终判断

当前工作已经从“spatial 是否有用”推进到更具体的问题：

> **如何在不抹掉 video 语义与 spatial 几何私有信息的前提下，让 action 在正确层、正确位置读取两种模态。**

已有结果最支持的不是“强制两张 attention 图一致”，而是两类更克制的设计：

1. **保留独立表示，只在 action readout 时自适应融合**，代表是 Complementary V1；
2. **使用 spatial context 对 image 做局部、稀疏、多尺度采样**，代表是 Multiscale deformable。

Attention copy 则是下一组关键机制实验：它能直接验证 A→V 的位置分布是否可以帮助 A→S，但最有意义的版本应是 **中层、head-only、二维对齐、保留原 spatial mass**，而不是在所有层让 spatial 无条件复制 video。
