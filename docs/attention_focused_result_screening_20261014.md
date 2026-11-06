# FastWAM 现有结果筛选：以 Action→Spatial Attention Intervention 为主线

更新时间：2026-10-14

## 0. 筛选后的研究问题

当前论文不再试图同时回答“哪种 spatial 表示、future objective、融合算子和辅助 loss 最好”，
而只回答：

> 在当前帧 video 与当前帧 spatial representation 都已经存在的条件下，如何修改
> action 读取 spatial 的 attention，使 spatial 信息更可选择、位置更可信，并最终提高动作成功率？

因此本文中的 `spatial` 默认指当前帧 spatial。`spatial_future↔action` 不属于当前主问题，
future objective 也不再作为论文方法贡献；它只因为已有最强 checkpoint 使用了该训练方式，
而作为实验基座保留。

## 1. 纳入标准

一个既有结果只有满足下面至少一项，才继续服务于 attention 主线：

1. 定义当前最强且可复用的 baseline；
2. 直接修改原生 `A→S` 的 logits、概率、mask、key 或 value readout；
3. 揭示应该在哪些层修改 attention；
4. 验证保存的 attention 是否是模型真正使用的分支；
5. 证明高 attention token 对 action 有因果影响；
6. 作为“非 attention 融合”的必要对照，帮助判断收益是否确实来自 attention intervention。

不满足这些条件的结果不一定错误，但不再进入论文主结果表。

## 2. 最终筛选结论

### 2.1 正文必须保留的核心证据

| 证据 | 已有结果 | 对 attention 主线的作用 | 使用边界 |
|---|---|---|---|
| 最强基座 | Future-anticollapse：五任务综合 **62.0%** | 作为所有新 intervention 的初始化与行为 baseline | 不能把 future objective 写成本文贡献 |
| 层级分工 | 早层 spatial 注入，中层 video 主导，后层 spatial/action 回流 | 证明 intervention 必须 layer-aware | 这是观察规律，不代表某组层一定适合某种具体干预 |
| Spatial latent 可选择性 | Anti-collapse spatial entropy **0.666**、support80 **0.122**，在已分析模型中最集中 | 表明 action 能选择 latent，集中度与强 baseline 可以共存 | 不能推出“越尖越好” |
| Latent-to-patch 瓶颈 | Anti-collapse action→latent 已集中，但 patch entropy 仍约 **0.89**，与普通 Perceiver 接近 | 指出真正未解决的是原图空间定位，而不只是 latent attention | latent heatmap 与 patch heatmap必须分开报告 |
| Attention 因果忠实性 pilot | 删除 top video/spatial keys 的 action 影响分别为随机删除的 **9.68× / 4.50×** | 证明 attention intervention 不是只改可视化，权重确实控制 action | 只有一个任务、一个 seed、一个 checkpoint，不能据此声称提高成功率 |
| 直接 intervention 历史结果 | AS route **60.2%**，shared-k **56.3%**，bias **55.2%** | 说明强 route 比 soft bias/shared-k 更有希望，但均未超过 62.0% baseline | 三者不是干净比较，见第 4 节的 bug 与混杂因素 |
| Copy 数值验证 | Grid copy 在已测 layer/denoise/query group 上条件分布误差为 **0** | 只证明复制实现正确，可作为强干预 sanity control | 不证明复制 video attention 是合理方法，也没有正式成功率 |

### 2.2 只保留为关键对照，不再作为论文方法候选

| 方法 | 成功率 | 保留原因 | 新定位 |
|---|---:|---|---|
| Multiscale deformable fusion | 62.0% | 是目前最强的非原生-attention融合结果 | 外部 residual / sparse sampling 对照 |
| Complementary Omega V1 | 61.1% | 简单独立 video/spatial readout 很强 | 模态分离双专家对照 |
| Cross-modal prediction | 59.4% | 推理时不新增融合结构 | 表示学习/辅助 loss 对照 |
| 原始 Omega MoT | 56.4% | 表示“只把 spatial 当普通 token”不充分 | naive token-fusion baseline |

这四项仍有价值，但它们不能证明“修改原生 A→S attention 有效”。正文中最多放入一张
对照表，不再展开成四条并列方法主线。

### 2.3 降为附录或历史分析

下面结果只用于解释研究是怎样收敛到 attention intervention，不应占据正文主要篇幅：

- Perceiver 64/128/256、register、future-64/future-128：属于 representation/tokenization/
  training objective 选择；只保留一句“更长 token 或 future objective 没有稳定单调收益”。
- Bilinear、fusion tokens、bidirectional co-attention、prediction-level fusion：改变的是
  MoT 后的 residual/readout，不是原 attention。
- Common/private、disagreement refinement、spatial relations：可作为“更强对齐、关系传播或
  冲突修正不自动提升成功率”的负结果，详细任务级数字移到附录。
- Sidecar V2：保留“复杂五分支门控低于简单 V1”的负结果，不再继续扩充分支。
- 3D-Mix、RetoVLA-style、Seeker、AVA：只有实现或 checkpoint，没有正式闭环证据；只能在
  related work / implementation exploration 中提及。
- 成功/失败 attention 均值差：现有样本太少且混有模型身份，只用于提出假设，不用于证明方法。

### 2.4 从当前论文实验中剔除

- `S_future↔A`：与“当前帧 video/spatial 如何服务 action”的研究问题不一致。
- AS align、AS fuse：没有有效标准 checkpoint 或正式结果，且仍依赖 `A→V→S` 假设；不补训。
- GeoHAT、Spotlight：关键源码缺失/为空且结果不完整；不作为可复现论文结果。
- Point-aligned 3D：只有单任务部分结果，且主要回答几何对齐而不是原生 attention 修改；暂不补齐。
- 不同 checkpoint step 的横向比较：继续禁止，不能通过挑 step 选择最好结果。
- 单张“更尖/更好看”的热力图、单独的 cosine/agreement：不能作为效果结论。

## 3. 筛选后的论文证据链

筛选后，已有结果只支持以下逻辑：

1. **Naive spatial token fusion 不是最终答案。** 原始 Omega MoT 为 56.4%，低于当前强基座。
2. **模型内部存在明确层级分工。** Spatial 主要在早层和后层参与，video 主要在中层参与；
   所有层采用同一种 intervention 不合理。
3. **Action 已能选择 spatial latent，但空间解释仍被 L2P 平滑。** Anti-collapse 在 latent
   上最集中，却没有同步获得更集中的 patch map。
4. **Attention 对 action 有真实控制作用。** Top-key removal 比 random removal 引起更大动作变化。
5. **旧的强制 video→spatial 路由不是最终方法。** Route 虽比 bias/shared-k 好，但仍低于基座，
   且旧实现有映射与推理状态问题。
6. **因此下一步应直接优化当前帧 `A→S` 自身，而不是引入 future spatial，也不是让
   spatial 无条件复制 video。**

现有结果尚未支持以下更强结论：

- 集中的 spatial attention 会导致更高成功率；
- video attention 是 spatial attention 的可靠 teacher；
- 某一种 attention intervention 已经优于 62.0% baseline；
- attention 图落在任务目标或接触区域；
- 改善 latent attention 就等价于改善原图空间定位。

## 4. 旧 AS 结果应该怎样使用

### 4.1 可以保留的内容

- `AS route=60.2%`、`shared-k=56.3%`、`bias=55.2%` 是真实闭环行为统计，可作为历史探索结果。
- Route 高于 bias/shared-k 可以形成一个弱假设：直接改变实际 value readout 可能比只加 soft prior
  或 key alignment 更有效。

### 4.2 不能继续使用的解释

1. Bias/route 的旧 spatial 热图记录的是被 mask 的原生 A→S 分支，不是真正 bridge attention；
   不能用这些平铺/全零图解释模型行为。
2. Bias/route 推理存在 stale L2P：后续 replan/episode 可能继续使用第一次观测的映射；
   因此成功率不能干净归因于设计本身。
3. 旧实现把 head-only Omega 的 `24×32` 以一维方式映射到三相机复合 video token，
   破坏了视野与二维几何对应。
4. 因此旧 AS 数字不进入最终主结果排名；若要作为正式 baseline，应使用修复后的几何、状态生命周期
   和 recorder 重新训练/评测，而不是只重画旧 attention。

## 5. Attention 主线仍然需要的实验

### 5.1 主结果最小矩阵

最终正文主表只需要围绕同一个固定训练终点比较：

| 组别 | 作用 | 是否已有可信结果 |
|---|---|---|
| Anti-collapse baseline | 原生 A→S | 有，62.0% |
| Baseline continued-training control | 排除新模型只是多训练的收益 | 无 |
| Identity intervention (`strength=0`) | 验证新代码路径不改变模型 | 无 |
| 全层直接 intervention | 检验强干预是否破坏层级分工 | Copy 实现正确，无行为结果 |
| Layer-aware intervention | 核心方法候选 | 无正式行为结果 |
| Non-attention control：V1 或 deformable | 判断收益是否真的来自原生 attention 修改 | 有，61.1% / 62.0% |

不需要重新评测全部历史二十多个方法。

### 5.2 每个新 intervention 必须保存的 attention

对同一 action query、layer、denoise step 同时保存：

1. 原始 `A→S` logits/probability；
2. intervention target/prior；
3. 最终实际参与 value readout 的 `A→S`；
4. spatial routing mass；
5. modality-conditional spatial distribution；
6. latent map 与投影回 Omega patch/grid 的 map；
7. intervention 前后 contribution norm 和 action delta。

这样能够分开回答：是否改变了 attention、改变在哪里、是否改变了 action，以及是否提高成功率。

### 5.3 保留的评价指标

正文核心指标：

- 五任务 clean/randomized 成功率、episode 数、共同 seeds；
- 每层 spatial routing mass；
- spatial conditional entropy、support80、top-k mass；
- 原始与最终 attention 的 JS/TV distance；
- intervention 引起的 attention-output norm 和 action RMSE；
- top-vs-random remove/keep 的必要性与充分性；
- 若能获得目标/接触标注：目标区域 mass、峰值/质心到目标或接触点距离。

降为附录的指标：

- co-active cosine/agreement；
- query effective rank、phase separation、denoise JS；
- success/fail 小样本均值差；
- 大量逐层 atlas。

原因不是这些指标无意义，而是它们不能直接回答新 intervention 是否让 spatial attention
更正确并提高行为效果。

## 6. 当前最合理的实验收敛顺序

1. 冻结论文 baseline：Future-anticollapse 的固定 checkpoint/训练终点，只把它称为
   `attention baseline`，不扩展 future 叙事。
2. 先完成 baseline continued-training 和 identity intervention，建立公平下界。
3. 把 all-layer copy 仅作为强制干预 sanity/negative control；不再把“复制 video attention”
   当作默认最终方向。
4. 新方法集中在 current-frame `A→S` 自身：保留 spatial routing mass，只重分配模态内部位置，
   并采用 layer-aware、soft/残差式 intervention。
5. 先用共同 seeds 做小规模行为筛选，同时检查 recorder 保存的是最终生效 attention；通过后再做
   五任务正式 100-episode clean/randomized。
6. 只对 baseline、最佳 intervention 和一个非-attention control 做完整因果/语义定位分析。

## 7. 筛选后的正文结构建议

1. **Problem diagnosis**：普通 MoT 混合 routing 与定位；Perceiver L2P 造成 patch-level 平滑。
2. **Method**：current-frame、action-centric、layer-aware spatial attention intervention。
3. **Main comparison**：baseline、continued baseline、identity、全层干预、layer-aware 干预。
4. **Architecture controls**：V1/deformable 各保留一个，说明额外融合不等于原生 attention 优化。
5. **Mechanism study**：pre/post attention、latent/patch 区别、top-vs-random 因果实验。
6. **Appendix**：历史 representation、future、辅助 loss、复杂融合和失败方案。

最终应让正文围绕一个清晰问题展开，而不是继续展示所有已实现模块。历史结果的主要价值是帮助
排除方向、建立对照和形成问题诊断；它们不需要全部成为论文的“方法”。
