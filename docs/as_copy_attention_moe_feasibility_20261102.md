# Preserve-mass 上加入 attention MoE 的可行性

后续决定：用户选择了 attention-head routing，已另行实现为 [as_copy_head_moe](as_copy_head_moe_20261102.md)。本文件保留此前分布专家方案的分析，不代表当前选择的实验结构。

日期：2026-11-02。范围：代码审查、结构建议和 CPU 小张量算子验证。尚未接入正式训练 variant，没有新的成功率结果。历史成功率引用 2026-10-30 汇总，本次未刷新 OSS 评测或检查训练进程。

## 判断

可以接入。优先在 action→current-spatial 的条件位置分布上做专家混合，每个 batch/head/action query 保留原生 spatial mass。先验证多个可学习读取专家是否比单个读取专家有用。

现有 MoT 按模态配置 video/spatial/action 模块；这里的 expert 名称本身不意味着已经存在 token-dependent top-k MoE。新的 router 应当决定 action 如何读取当前 spatial，而非直接删掉一个模态。

## 代码和实验依据

- `yrc_action_spatial_attn_middle_copy.py:138` 从原生 joint attention 得到 native spatial weights 和 head-video weights。
- 同文件 `:151` 将 head-video 条件分布乘以 native spatial mass，`:163` 通过 `(effective-native) @ V_S` 替换 spatial 贡献。
- `fastwam_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass.yaml` 将这一算子覆盖到全部 30 层。
- `yrc_action_spatial_dynamic_alpha.py` 已经实现 `m_S[(1-alpha)p_S + alpha p_V]`。从数学上看，它属于两个候选 attention readout 的软混合；单纯换成两项 softmax gate 不会增加这种混合的表达能力。
- Dynamic-alpha 默认 alpha 初值 0.9、范围 0.05–0.95；`yrc_fastwam_as_copy_dynamic_alpha.py:43` 起显式拒绝旧 preserve-mass checkpoint warm-start。这些设置没有验证从完整 preserve-mass 函数出发的继续训练。
- `docs/fastwam_as_copy_experiments_by_approach_20261030.md` 记录 Preserve-mass 63.1%、Layer-alpha 60.3%、Dynamic-alpha 58.9%。这些是历史训练运行的五任务结果，含 seed 等比较边界，不能将差值直接归因于门控。

因此，可验证的新假设是：保留已有 video 定位先验，让多个独立参数化的 spatial 内容读取专家学习不同修正，再由 action 条件选择。仅增加更复杂的 alpha 网络，与已有实验高度重合。

## 最小建议结构

采用三个分布专家：一个原始 copy 专家、两个可学习的内容修正专家。专家不预先命名为“抓取”“接触”等语义功能；是否形成分工要由实验判断。

对每层、每个 attention head、每个 action query，记：

```text
m_S = sum(native_A_to_S)
p_0 = normalize(head_video_attention mapped to visible current-S grid)
p_1 = normalize(p_0 * exp(delta_1))
p_2 = normalize(p_0 * exp(delta_2))
g = softmax(router(action, head-video readout, spatial readouts))
P_effective = m_S * (g_0*p_0 + g_1*p_1 + g_2*p_2)
output = native_joint_output + (P_effective-native_A_to_S) @ V_S
```

每个可学习专家有自己的 query mapping，例如：

```text
delta_e = c * tanh((LN(Q_A) W_e) LN(K_S)^T / sqrt(D_head))
```

初版令 `c=1`，所有 `W_e=0`。这复用现有 spatial-rescore 的算子族，便于以单专家作为直接对照。各专家共享当前 spatial K/V，拥有独立 Q 变换，额外参数主要是小型 query maps 和 router。

video 在这里提供位置先验及 router 的观测特征，spatial 提供内容修正与 spatial values。原生 video readout 仍参与 action 的输出。只在真实共享的 head-camera 8×10 网格内建立对应，wrist 不映射到 head-only spatial。

对全部可见空间行，由 `sum(g)=1`、`sum(p_e)=1` 可得 `sum(P_effective)=m_S`。对无可见 spatial 的行，全部分布和 mass 置零；head source 为空时明确退回可见 native spatial 条件分布。

## 初始化与学习

所有专家初始都输出 `p_0`，所以任意归一化 router 都得到 `m_S*p_0`，误差限于浮点数值。对于原始实验的正常可见布局、非退化 head source，这就是 preserve-mass 的读取函数。原实现对 head 总量使用 `clamp_min(1e-8)`；本建议在空/极小 source 行使用显式 native 回退，因此不能声称这些边界行也与旧实现完全相同。这个初始化性质不依赖 router 将 copy 权重推到 1，也不需要先关闭整个新分支。

router 应初始化为小幅、输入相关的不同权重，可给 copy 专家较高偏置。若多个相同的零初始化专家再配完全均匀且对称的 router，会存在专家梯度相同、一直难以分化的问题。

初始专家输出相同，action loss 对 router 的梯度理论上为零；专家参数仍可获得非零且不同的梯度。专家开始分化后，router 才获得选择它们的任务梯度。这是预期的学习顺序，不能把首步 router 零梯度当作实现错误。

第一版采用 dense soft routing，三个专家都计算。它是软 MoE，不提供稀疏计算收益。等专家具有互补性后，再独立测试 top-k，避免同时改变专家能力、路由可微性和计算路径。首先记录使用率；是否增加负载均衡损失应作为后续单独消融，不能强迫每个任务平均使用各专家。

## 接入位置与工程工作

建议新增独立 `as_copy_attention_moe` variant，通过 `MoTASCopyRefinement._refine_distribution` 返回混合后的条件分布。现有 refinement 框架已经包含 joint/cached action 入口、mask、mass 恢复、reset 和 effective-attention recorder，适合作为接线基础，但新 variant 仍须验证每条路径。

正式实现需新增模型、factory、model/task config，并显式支持两种 checkpoint 行为：

1. 同 variant 严格 resume，保存专家/router 参数及结构签名。
2. 从匹配的 all-layer preserve-mass checkpoint 初始化已有模块，新增专家按上述规则初始化；新 optimizer/step 单独开始。现有 `FastWAMASCopyRefinementBase` 只允许严格同结构加载，不能直接拿来做这种 warm-start。

router 只使用当前观测及当前 action query，不读 future spatial。每个 denoise step 重新计算 router；缓存可复用 K/V，不能缓存旧 action query 对应的路由。应验证 joint/cached 数值一致、replan/reset、attention collection 和 checkpoint round-trip。

记录每层/每头的 gate 均值与方差、各专家分布差异、加权 readout RMS、最终 spatial mass 误差，以及动作输出投影后的 spatial 贡献。不同 gate 值不等于专家具有不同能力。

## 实验顺序

统一同一 preserve-mass checkpoint、数据、更新步数和优化器设置，比较：

| 对照 | 目的 |
| --- | --- |
| Preserve-mass 继续训练 | 排除额外训练预算带来的收益 |
| 单个 spatial-rescore 专家 | 检查内容修正本身是否有效 |
| 相同专家集合、固定混合权重 | 区分多专家容量与动态选择 |
| 相同专家集合、可学习 router | 检验 MoE 路由是否提供额外收益 |

另可做参数量匹配的较宽单专家，以进一步区分容量收益。先用同预算小规模训练筛选，再按既有五任务 clean/randomized 各100 episodes的口径完整评测并复现训练 seed。

重点同时观察 hanging_mug 和 open_microwave：历史 Layer-alpha 改善前者部分条件，却明显丢失 preserve-mass 在后者的优势。最终以五任务完整结果判断，不能只选有改善的任务。

## 已做的小张量验证

脚本：`/tmp/fastwam_moe_feasibility_20261102.py`，使用项目 `fastwam-vggt-omega` Python 环境，CPU fp32，随机输入。它是独立算子原型，未导入或替换生产模型，也未测试完整训练/cache生命周期。

| 检查 | 结果 |
| --- | --- |
| 初始 effective weights 对数学参考 `m_S*p_0` 的最大误差（含所定义的回退） | 3.73e-9 |
| 一次参数更新后的 spatial mass 最大误差 | 8.94e-8 |
| 两个内容专家初始梯度范数 | 0.00425 / 0.00440，均非零 |
| 两专家梯度差的范数 | 0.000817，已打破梯度对称 |
| 初始 router 梯度范数 | 1.50e-9，接近理论零值 |
| 一次专家更新后的 router 梯度范数 | 7.03e-6 |
| mask 位置 | 保持精确零权重 |
| 空 spatial / 空 head 行 | 无 NaN，执行明确的零行/回退规则 |

这些结果只支持结构可实现与初始化/梯度性质，不支持成功率提升。

## 风险和参考

有界 rescore 保留 `p_0` 的支持集：先验中精确为零的位置仍不可访问，极小概率位置的提升也受 `c` 限制。若失败来自 video 完全漏掉关键位置，需要另做允许扩大支持集的消融。它不会因增加专家数量自动解决。

现有 spatial-rescore 已经是上述专家族的单专家版本，必须纳入直接对照。若多个专家最终学到相同分布，或 router 固定选择一个专家，复杂度可能没有收益。

- [MoA, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.278/) 使用独立参数的 attention heads 和逐 token 的 top-k 选择，说明 MoE 可以放到 attention 计算中。
- [MoH, ICML 2025](https://arxiv.org/abs/2410.11842) 将 attention heads 作为可路由专家，并评估了 ViT、DiT 和语言模型。它支持 attention 路由的架构可行性，不能直接证明 FastWAM 的 video/spatial 融合会获益。

本建议的目标是学习 spatial 条件读取的多个修正函数；与直接裁剪现有 heads 的 MoH 不同，是否值得采用需要上述对照实验确定。
