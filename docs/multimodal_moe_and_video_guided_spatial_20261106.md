# 多模态 MoE 的使用方法：从通用分类到 Video 条件引导 Spatial 位置

更新时间：2026-11-06

状态：设计参考文档，不是实验结果。文中不包含 success rate、训练收益或“优于某 baseline”的结论。
文献条目只作方向性索引，正式写入论文前必须核对 primary source。

## 0. 结论摘要

1. 多模态 MoE 按作用层次可分为四类：
   - **A. 模态内 MoE**：在视觉 encoder 或 LLM FFN 内扩容量；
   - **B. 模态间 MoE**：用模态专家 / 共享专家做 specialization；
   - **C. 跨模态交互 MoE**：在 attention、Q/K/V、head 或读出层控制融合；
   - **D. 任务/阶段 MoE**：按 task、embodiment、timestep/SNR 切换整专家。
2. “让 video 在某些时候指导 spatial 的位置”属于 **C 类**，具体是
   **attention-distribution-level conditional cross-modal guidance**：
   作用对象是 spatial 的位置分布，而不是 value 内容；引导是条件性的，而不是无条件替换。
3. 现有实现中最贴近的是 `vs_attention_moe`（query-expert 路由）；
   `vs_pixel_moe` 属于 K/V 级融合，语义不同，更适合作为对照；
   `as_copy_head_moe` 属于更粗粒度的 head 输出门控。
4. 推荐路线：
   - 先用 **per-head / per-action-token 的连续 gate α** 建立可解释的“sometimes”；
   - 再过渡到 **video-guided vs spatial-autonomous 的 query experts + router**；
   - 最后再考虑 top-k 稀疏路由。
5. 必须保留 spatial 的私有信息：gate 要能到 0；只在 video 与 spatial 共同可见的
   head-camera 区域做引导；wrist 不做伪对齐。

---

## 1. MoE 的基本形式

对输入 token 或特征 \(x\)：

\[
y=\sum_{e\in \mathrm{TopK}(x)} g_e(x)\,E_e(x),
\qquad
g(x)=\mathrm{softmax}\big(Wx/\tau\big)
\]

其中：

- \(E_e\)：第 \(e\) 个专家；
- \(W\)：router 参数；
- \(\tau\)：温度；
- TopK：每个 token 激活的专家数。

多模态 MoE 的差异主要来自三件事：

| 维度 | 可选设计 | 典型含义 |
|---|---|---|
| 专家是什么 | FFN、attention head、Q/K/V 投影、connector、整个模态编码器、整个 denoiser | 决定“扩的是哪部分容量” |
| router 看什么 | token 内容、模态 id、action query、task id、timestep/SNR | 决定“按什么条件分工” |
| 稀疏性 | top-k 稀疏、dense soft、shared + routed | 决定“是否真的省算力” |

需要特别区分：

- **稀疏 MoE**：只计算被选中的专家，有实际计算/显存收益；
- **dense soft MoE**：所有专家都计算，再做加权求和，参数量和 FLOPs 都增加，
  不能声称推理加速；
- **shared + routed**：共享专家处理公共知识，路由专家处理特化知识。

---

## 2. 多模态 MoE 的四类用法

### A. 模态内 MoE：扩容量

在单个模态内部放 MoE，输入仍是该模态的 token。

- 视觉侧：V-MoE、CuMo 的 vision encoder；
- 语言侧：MoE-LLaVA、DeepSeek-VL2 的 MoE LLM；
- 路由粒度：patch/token 级 top-k；
- 主要目的：用更少的激活参数换更大的总容量；
- 多模态风险：视觉 token 数通常远多于文本 token，router 容易被视觉 token 主导。

### B. 模态间 MoE：做 specialization

给不同模态分配不同专家，或“共享专家 + 模态专家”。

- **VLMo**：每层使用 vision / language / fusion experts，按输入类型切换；
- **LIMoE**：图像和文本 token 共用一组专家，由 router 学出模态专属路径；
- **Uni-MoE / MoME**：显式设计 modality-specific experts 与 shared experts；
- 路由信号：常带 modality embedding，或直接按模态选择；
- 主要目的：减少负迁移，避免一个模态无条件支配另一个模态。

### C. 跨模态交互 MoE：控制融合

把 MoE 放进 attention 或读出路径，让 router 决定“看哪一路、如何融合”。

- **MoH / MoA**：把 attention head 当 expert，token 选择 top-k 个 head；
- **Head 输出门控**：先算完整 head 输出，再对 head 做 gate；
- **Query-expert 路由**：不同 expert 用不同 query 投影，读取同一份 memory；
- **K/V 融合路由**：在 attention 之前，对 K/V 做多专家加权融合；
- **Distribution 门控**：对多个 attention 分布或位置先验做条件混合；
- 主要目的：控制跨模态证据如何进入读出，而不只是增加容量。

### D. 任务/阶段 MoE：整专家切换

不是 token-level，而是按样本级条件选择整个 expert。

- **Wan2.2**：按 SNR / denoising timestep 选 high-noise expert 或 low-noise expert；
- **MoDE**：多任务 diffusion policy 使用 mixture of expert denoisers；
- **AdaMoE-VLA / HiMoE-VLA**：按 action/task 选择或分层选择 action experts；
- 特点：通常是硬切换或阶段切换，没有 token router；
- 适用：任务差异大、数据分布多峰、不同 denoising 阶段职责不同。

### 四类对比

| 类别 | 路由单位 | 主要目的 | 典型多模态问题 |
|---|---|---|---|
| A 模态内 | token/patch | 扩容量 | 视觉 token 主导路由 |
| B 模态间 | modality/token | 模态 specialization | 路由按模态坍塌 |
| C 跨模态交互 | head/query/position/KV | 控制融合与读出 | 模态私有信息被覆盖 |
| D 任务/阶段 | sample/task/timestep | 整专家专精 | 专家数受显存限制 |

---

## 3. 插入位置速查表

| 插入位置 | 路由粒度 | 代表工作 | 主要作用 | 主要代价 |
|---|---|---|---|---|
| 视觉 encoder | patch/token | V-MoE、CuMo | 扩视觉容量 | 视觉 token 多，负载不均 |
| 模态输入层 | modality/token | VLMo、LIMoE | 模态 specialization | 路由易按模态坍塌 |
| Connector / projector | visual token | CuMo | 对齐 + 扩容 | 连接器参数膨胀 |
| LLM FFN | token | MoE-LLaVA、DeepSeek-VL2 | 主流扩容方式 | 需要 balance loss |
| Attention head | token/head | MoH、MoA | 动态选 head | 稀疏实现复杂 |
| Attention Q/K/V | position/query | `vs_pixel_moe`、`vs_attention_moe` | 控制跨模态融合 | 语义变化需单独解释 |
| 输出投影前 | action token/head | `as_copy_head_moe` | 调各模态有效贡献 | dense attention，无加速 |
| 整个 denoiser | sample/timestep | Wan2.2、MoDE | 阶段/任务专精 | 专家数受显存限制 |

---

## 4. 路由设计的六个维度

设计多模态 MoE 时，建议把以下六点显式写清楚，避免“MoE”成为模糊标签。

### 4.1 路由单位

- token / patch；
- position / grid cell；
- attention head；
- action query；
- 整层或整个 backbone；
- 整个 denoiser / policy expert。

粒度越细，表达越灵活，但路由噪声、负载不均和实现复杂度也越高。

### 4.2 路由输入

- 内容：\(x\)、\(\mathrm{LN}(x)\)；
- 模态：modality embedding / modality id；
- 交互：action query、native video read、native spatial read；
- 阶段：timestep、SNR、denoising step；
- 任务：task id、embodiment id、camera id。

多模态场景中，**只用 token 内容做 router** 往往会让路由退化为“按模态分”。
如果希望“按当前任务/动作决定是否引导”，应把 action query 或交互 read 纳入 router。

### 4.3 专家形式

- 完整 FFN；
- 低秩 residual projection；
- 单个 attention head；
- 单个 query / K / V 投影；
- LoRA expert；
- 整个 backbone 副本。

专家越大，单次激活越贵；专家越小，越容易做细粒度路由，但特化能力越弱。

### 4.4 稀疏性

- top-k 稀疏：省算力，但有 dispatch/combine、容量因子和负载问题；
- dense soft：所有专家都算，稳定但无推理加速；
- shared + routed：共享专家保底，路由专家特化；
- expert-choice：由专家选 token，负载更均衡，但因果性较弱。

### 4.5 融合顺序

- **先融合 K/V，再算 attention**：改变位置表示和内容；
- **先各自算 attention，再融合分布/读出**：保留各模态的定位过程；
- **先算完整 head 输出，再 gate**：粒度最粗，工程最简单。

同样的 router，放在不同位置会得到完全不同的语义，不能只写“用了 MoE”。

### 4.6 监督信号

- 只有主任务 loss；
- + load balance loss；
- + router z-loss / entropy regularization；
- + 模态均衡或 agreement 辅助项。

辅助 loss 默认从小权重开始，并记录未加权 metric。

---

## 5. 训练与工程要点

### 5.1 负载均衡与路由坍塌

多模态 MoE 最常见的问题：

- 视觉 token 多，router 把绝大多数 token 送给少数视觉专家；
- 文本 token 少，文本专家欠训练；
- 某些 head 永远不被选；
- 某个模态的专家在训练早期被“饿死”。

常见做法：

\[
L_{\mathrm{bal}} \propto \sum_e f_e \cdot \bar p_e
\]

其中 \(f_e\) 是专家被选频率，\(\bar p_e\) 是平均路由概率。

其他手段：

- 按模态分别归一化负载；
- capacity factor + token dropping；
- shared expert 保底；
- router z-loss 稳定 logits；
- 监控每层/每模态的专家使用率。

### 5.2 初始化与 warm start

- router 初始接近均匀，避免一开始锁死专家；
- 新专家用近零残差初始化，使初始行为接近原模型；
- 从 dense checkpoint warm start 时，必须明确：
  **“新分支零初始化”不等于“整个新模型与旧模型函数一致”**；
- 分阶段解冻：先冻结 backbone 只训 router/新专家，再全量微调；
- 精确 resume 要检查专家参数和配置签名，不能把不同 variant 的 checkpoint 混用。

### 5.3 稀疏 vs 稠密

- 只有稀疏 top-k 才有实际计算/显存收益；
- dense soft MoE 的参数量和 FLOPs 都增加；
- 如果论文声称效率收益，必须报告：
  - 总参数量；
  - 激活参数量；
  - 实际吞吐；
  - 显存占用。

### 5.4 推理与缓存

自回归 / 扩散模型要特别检查：

- KV cache 是否按 expert 分开存；
- 每个 denoise step 是否重新路由；
- cached inference 与 joint training 的 router 输入是否一致；
- episode / replan 边界是否重置路由状态；
- attention recorder 记录的是否为实际生效的融合分支。

### 5.5 评价

不要只看 router 偏好或 heatmap。至少同时报告：

- 每层/每模态 expert 使用率；
- gate 均值、方差、entropy；
- top-k mass；
- 各分支实际 contribution RMS；
- 主任务 loss / success rate；
- 反事实移除某个 expert 后的性能。

---

## 6. 代表工作索引

以下条目只用于定位“可以借鉴什么”，不是完整综述；正式引用前需核对原文。

| 工作 | MoE 位置 | 路由方式 | 可借鉴点 |
|---|---|---|---|
| VLMo | 每层 vision/language/fusion experts | 按输入模态切换 | 早期 modality-specific 专家设计 |
| LIMoE | 图像/文本共享专家 | token-level sparse router | 模态无关专家可自发分化 |
| MoE-LLaVA | LLM FFN | 稀疏 top-k | 多模态 LLM 的 MoE 化与训练流程 |
| CuMo | vision encoder + MLP connector | co-upcycled top-k | 视觉侧与连接器同时扩容量 |
| MoME | vision encoder + LLM | modality-specific + shared | 通用 MLLM 的专家组织 |
| Uni-MoE | 多模态 LLM | 模态专家 + 共享专家 | 多模态输入的渐进训练 |
| DeepSeek-VL2 | MoE LLM | fine-grained + shared experts | 共享/细粒度专家的工程实现 |
| MoH | attention heads | token 选 top-k heads | head 当 expert、shared heads |
| MoA | attention heads | per-token head routing | 多头注意力的 MoE 化 |
| AdaMoE-VLA | VLA action experts | 解耦选择与权重 | action-conditioned 专家路由 |
| HiMoE-VLA | 分层 VLA experts | 层级路由 | 通用 VLA 的分层专家 |
| MoDE | diffusion policy denoisers | 多任务 expert denoiser | 多任务机器人策略 |
| Wan2.2 | 整个 denoiser | 按 SNR/timestep 切换 | high-noise / low-noise 两专家 |

辅助阅读方向：

- **Gated cross-attention / conditional cross-modal attention**：Flamingo 式的
  tanh gate，用可学习 gate 控制视觉信息进入语言侧；
- **Prior-guided / prior-fusion attention**：用先验分布 bias 或 reweight attention；
- **Token-choice MoE 的 router 设计**：shared + routed、balance loss、capacity factor；
- **Action/task-conditioned routing**：AdaMoE-VLA、HiMoE-VLA；
- **本项目的 preserve-mass 基线**：无条件引导版本，是条件引导的对照。

---

## 7. Video 条件引导 Spatial 位置：问题归类

### 7.1 问题定义

目标不是让 video 替代 spatial，而是：

\[
p_s(\text{position}) \rightarrow \text{受 } p_v(\text{position}) \text{ 条件性影响}
\]

其中：

- \(p_s\)：spatial 当前的条件位置分布；
- \(p_v\)：video 在 head-camera 区域上的 attention 先验，映射到 spatial 网格后归一化；
- “条件性”意味着：某些层、某些 head、某些 action token 可以听 video，
  其他情况保持 spatial 自主。

### 7.2 为什么属于 C 类

- 作用对象是 **位置分布**，不是 value 内容；
- 引导是 **有条件的**，不是永远替换；
- 需要保留 spatial 的自主性，避免 video 无条件成为 teacher。

因此它是 **attention-distribution-level conditional cross-modal guidance**，
属于跨模态交互 MoE，而不是：

- A 类：只是在视觉 encoder/FFN 里扩容量；
- B 类：只是按模态分配专家；
- D 类：只是按 task/timestep 切换整专家。

### 7.3 与相近类别的区别

| 方法 | 改什么 | 能否表达“sometimes” | 是否保留 spatial 私有信息 |
|---|---|---|---|
| Native spatial | 不改 | — | 是 |
| Preserve-mass 替换 | spatial 条件分布换成 video prior | 否，永远替换 | 部分，mass 保留但内容被覆盖 |
| Distribution gate | 在 \(p_s\) 与 \(p_0\) 间插值 | 是，连续 α | 是，α 可到 0 |
| Query experts | 不同 expert 用不同 query 定位 | 是，router 选择 | 是，autonomous expert 保留 |
| Head 输出 gate | 对完整 head 输出加权 | 是，但粒度粗 | 是 |
| K/V 融合 | 改 K/V 表示 | 弱，所有位置都融合 | 可能压缩私有信息 |

---

## 8. 三种实现粒度

### 8.1 分布级门控：最直接表达“sometimes”

先算 native spatial 分布 \(p_s\) 和映射后的 video prior \(p_0\)，再用 gate 混合：

\[
\alpha=\sigma\Big(\mathrm{MLP}\big([\mathrm{LN}(Q_A),\ \mathrm{LN}(r_v),\ \mathrm{LN}(r_s)]\big)\Big)
\]

\[
p_g=\mathrm{normalize}\big((1-\alpha)p_s+\alpha p_0\big)
\]

\[
\mathrm{read}=m_s\cdot p_g V_s
\]

其中：

- \(Q_A\)：当前 action query；
- \(r_v\)：native video read；
- \(r_s\)：native spatial read；
- \(m_s\)：native spatial mass。

特点：

- \(\alpha=0\) 完全自主，\(\alpha=1\) 完全跟随 video；
- gate 可按 layer / head / action token 变化；
- 最容易解释“什么时候被引导”；
- 但本质是两个固定分布的插值，表达能力强于全局标量，弱于独立 query experts。

这也是 **preserve-mass 无条件替换** 与 **完全自主 spatial** 之间的连续插值。

### 8.2 Query-expert 路由：现有 `vs_attention_moe` 的方向

每个 head 有两类 query 专家：

- video-guided expert：只在 video 与 spatial 共同可见的位置寻址；
- spatial-autonomous expert：独立 softmax，可以选择 video 未关注的位置。

\[
Q_e=Q_A+Q_A W_e
\]

\[
g=\mathrm{softmax}\Big(\mathrm{router}\big([\mathrm{LN}(Q_A),\mathrm{LN}(r_v),\mathrm{LN}(r_s)]\big)/\tau\Big)
\]

\[
p=\sum_e g_e p_e
\]

特点：

- 比标量 \(\alpha\) 更能表达“位置从哪里来”；
- 两个专家可以学到不同定位策略，而不是简单插值；
- 天然支持“某些 head 听 video，某些 head 自主”；
- 代价是参数量更大，且收益不能单独归因于 router。

**这是最符合“video 有时指导 spatial 位置”的类别。**

### 8.3 Head 级输出门控：现有 `as_copy_head_moe` 的思路

先分别算出“video-guided spatial head 输出”和“native spatial head 输出”，
再在输出投影前 gate。

特点：

- 工程上最容易接；
- 但 credit assignment 较粗，难以区分“位置引导”与“内容/幅值调整”；
- 更适合作为对比 baseline，而不是主方法。

### 8.4 为什么 K/V 融合不作为主路线

`vs_pixel_moe` 的形式是：

\[
K_{\text{fused}}=\sum_e g_e K_e,\qquad
V_{\text{fused}}=\sum_e g_e V_e
\]

问题在于：

- 融合发生在 attention 之前，**所有位置都被融合**，很难表达“某些位置/某些时候才让 video 指导”；
- 改变的是 K/V 表示，位置选择和内容选择纠缠在一起；
- 会压缩 spatial 的私有信息；
- 更适合回答“video 和 spatial 的 K/V 应该如何合成”，
  而不是“spatial 应该看哪里”。

因此，如果核心变量是 **位置分布**，优先做 query/distribution 级，而不是 K/V 级。

---

## 9. 推荐方案

### 9.1 最小可行版本

在现有 preserve-mass 路径上增加一个 per-head、per-action-token 的连续 gate：

1. 从当前层 video attention 中取 head-camera 区域，映射到 spatial 网格；
2. 只保留 video 与 spatial 共同可见的位置，归一化得到 \(p_0\)；
3. 计算 native spatial 分布 \(p_s\) 和 mass \(m_s\)；
4. 用 action query、native video read、native spatial read 计算 \(\alpha\)；
5. 在共同可见位置混合 \(p_g=(1-\alpha)p_s+\alpha p_0\)；
6. 输出 \(m_s p_g V_s\)；
7. 没有共同可见位置时，\(\alpha=0\)，回退 native spatial；
8. spatial 不可见时，读出为零，不产生 NaN。

### 9.2 进阶版本

把连续 gate 替换为 query experts：

- video-guided expert：\(Q_v=Q_A+\Delta Q_v\)，只在共同可见位置寻址；
- spatial-autonomous expert：\(Q_s=Q_A+\Delta Q_s\)，独立 softmax；
- router 输入：\([Q_A, r_v, r_s]\)；
- 输出：按 gate 加权两个 expert 的 attention 分布；
- 保留原 video 路径和 action-self 贡献，只替换 current spatial 读出。

### 9.3 初始化建议

- \(\Delta Q\) 近零初始化，初始行为接近原 spatial 路径；
- router 初始接近均匀；
- \(\alpha\) 的 bias 初始化为较小的负值，使训练初期偏向 autonomous；
- 若从 preserve-mass warm start，明确哪些参数是新初始化的；
- 精确 resume 严格检查专家参数和配置签名。

### 9.4 可见性与 mass 规则

- 只在 head camera 与 spatial 的共同可见区域做引导；
- wrist 不做伪像素对齐；
- 引导后 spatial 总质量仍为 \(m_s\)；
- 记录引导前后 mass 误差；
- 引导分布与原生分布的 mask 必须来自同一 layout，不能凭长度推断。

---

## 10. 实验阶梯与消融

为了把“引导”与“路由容量”分开，建议按顺序做：

| 步骤 | 变体 | 回答的问题 |
|---|---|---|
| 1 | Native spatial | 完全不引导的基线 |
| 2 | Unconditional preserve-mass | 永远用 video prior 是否有效 |
| 3 | Global scalar α | 引导本身是否有效 |
| 4 | Per-head α | 是否需要 head 级条件 |
| 5 | Per-action-token + per-head α | 是否需要 token 级条件 |
| 6 | Query experts + router | 独立专家是否优于插值 |
| 7 | Top-k sparse routing | 稀疏是否必要 |

每步只改一个轴，并尽量保持：

- 相同数据、seed、训练预算；
- 可比的参数量与激活参数量；
- 相同评测协议和 checkpoint step。

推荐额外对照：

- 固定 \(\alpha=0\) / \(\alpha=1\) / 固定 schedule；
- 无 balance loss；
- 只有 shared expert、不路由；
- router 输入去掉 action query（看是否退化为模态路由）。

---

## 11. 评价与记录

### 11.1 必须记录的指标

- 每层 \(\alpha\) 均值/方差；
- 每层/每 head 的 guided vs autonomous 使用率；
- router entropy、top-k mass；
- guided read 与 autonomous read 的 contribution RMS；
- 引导前后 spatial mass 误差；
- 主任务 action loss；
- clean / randomized success rate（有 GPU 评测后）。

### 11.2 避免的误读

- router 偏好某个模态 ≠ 该模态更重要；
- gate 尖锐 ≠ 定位正确；
- dense soft MoE ≠ 稀疏加速；
- 参数量不等 ≠ 等容量比较；
- heatmap 好看 ≠ 性能提升；
- 训练路径改了但 cached inference 没改 ≠ 方法成立。

---

## 12. 硬约束与常见误区

- 保护已有实验：新机制用独立 variant，不改旧 factory 默认行为。
- 一次实验只验证一个主要假设：表示、融合、loss、路由尽量拆开。
- 保留 spatial 私有信息：gate 必须能到 0，不能无条件对齐。
- 只在真实共享视野内计算引导：head 与 wrist 不做伪对应。
- 明确训练/推理一致性：joint、cached、replan、episode reset 都要覆盖。
- 明确 mass 语义：gate 后 spatial 权重和是否仍等于 \(m_s\)。
- 区分“路由偏好”与“实际贡献”：记录 contribution，而不只是 gate。
- 不引入 bbox、gaze、检测框等直接标注重要物体的监督，除非研究约束改变。

---

## 13. 待办与待核实

1. 核对本文档第 6 节所有文献的题目、 venue、具体机制描述；
2. 决定“sometimes”的监督方式：
   - 纯 learned gate；
   - 用 agreement/confidence 辅助；
   - 固定 schedule 作为对照；
3. 确认 query expert 版本与连续 gate 版本的参数量、FLOPs、显存可比性；
4. 确认 cached inference 下 router 的输入与训练一致；
5. 在真实 GPU 环境执行 smoke test 后再讨论训练收益；
6. 若写入论文，按 claim-evidence 流程补充证据条目，不把设计文档当结果。

---

## 附录：与本项目现有实现/文档的对应

| 现有资产 | 对应本文档位置 | 说明 |
|---|---|---|
| `docs/video_spatial_moe_20261104.md` | 8.2、8.4 | `vs_pixel_moe` / `vs_attention_moe` 的实现说明 |
| `docs/as_copy_head_moe_20261102.md` | 8.3 | head 输出门控 |
| `docs/related_work_spatial_wam_20261014.md` | 第 6、7 节 | spatial WAM 相关工作定位 |
| `src/fastwam/models/wan22/yrc_video_spatial_moe.py` | 8.2、8.4 | 两种融合顺序的实现入口 |
| `src/fastwam/models/wan22/yrc_as_copy_head_moe.py` | 8.3 | head router 与门控实现入口 |

本文档只讨论方法类别与设计选择，不替代代码审计、单元测试和真实评测。
