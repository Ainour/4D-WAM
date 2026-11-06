# FastWAM attention 评估协议

目标不是寻找一个单独的“漂亮 attention 分数”，而是依次回答四个问题：模型看了哪一类信息、该表示是否有结构、这种结构是否真的影响动作、影响是否能转化为稳定成功率。

## 1. 层选择

- 先用 action query 到 `video / spatial / action` 的 routing mass，在所有任务上为每个模型独立选 top-k active layers。
- video 指标只在 video-active 层计算；spatial、action 同理。避免在该模态几乎没有流量的层上解释 entropy。
- 层选择只使用 routing mass，不使用成功/失败标签，防止结果泄漏。

## 2. 观察性指标

所有形状指标先在目标模态内部重新归一化，即度量 `p(key | modality, action_query)`。

| 指标 | 回答的问题 | 解释 |
|---|---|---|
| routing mass | 模型使用该模态多少 | 跨模态分配，不代表模态内部质量 |
| entropy / support80 | 是否集中 | 高值更分散；没有单调的好坏关系 |
| query JS-to-mean | 不同动作 query 是否分工 | 太低可能塌缩，太高可能不稳定 |
| effective rank | action×key 映射有多少独立模式 | 与 query diversity 互补 |
| between/within phase JS | early/middle/late 是否形成稳定阶段 | 比值高表示阶段差异超过阶段内噪声 |
| early-late top10 Jaccard | 关键区域是否换挡 | 低值表示显著换挡 |
| denoise step0-step9 JS | 去噪过程中 attention 是否稳定 | 过高可能表示采样不稳 |
| camera allocation | head/left/right wrist 如何分配 | 应按任务和执行阶段解释 |
| cross-path agreement | video 与 spatial 是否指向一致区域 | 一致不一定更好，互补路径可能故意不同 |

成功/失败比较应报告均值差、效应量和 bootstrap 置信区间；当前每模型每任务只有一条轨迹时，只作为候选假设，不能作为显著性结论。

## 3. 因果反事实

在相同 checkpoint、场景 seed、policy seed、初始观测下成对运行：

1. `remove_top`: 删除该模态每个 action query 的 top-p keys；检验必要性。
2. `remove_random`: 删除同样数量的随机 keys；作为等预算扰动对照。
3. `keep_top`: 只保留 top-p keys；检验充分性。
4. `keep_random`: 只保留等量随机 keys；作为充分性对照。

首个 replan 的 24 步 action chunk 是严格成对结果。执行第一步后环境轨迹已经分叉，后续动作差只能作为 rollout 效应，不能再当作相同输入下的 action 因果差。

核心统计：

- `necessity_selectivity = effect(remove_top) - effect(remove_random)`；越大表示高权重 token 比随机 token 更必要。
- `sufficiency_selectivity = effect(keep_random) - effect(keep_top)`；越大表示 top token 更能保留原动作。
- effect 同时用 action RMSE、归一化 RMSE、arm/gripper RMSE 和任务成功率变化表示。
- 对 `p = 5%, 10%, 20%, 40%` 画剂量曲线；可信 attention 应有相对平滑的剂量响应。
- 在 active layers 与 inactive layers 做相同干预；active 层效应应更大，否则层选择或 attention 解释不可信。

## 4. 行为验证与模型选择

- 最小筛选：5 个任务 × 至少 3 个共同 seeds × baseline/top/random；正式结论建议每格至少 10 个 seeds。
- 成功率报告 paired seed 差值与置信区间，不只报告总成功率。
- 不建议立即合成单一总分。先要求候选模型同时满足：成功率不下降、top-vs-random 选择性为正、跨任务方差较低、表示指标没有明显塌缩。
- 若必须排序，可在验证集上用成功率学习指标权重；不要手工假设“entropy 越低越好”。

## 当前实现

- `scripts/analyze_attention_representation.py`：active-layer 条件下的 query diversity、phase separation、effective rank、denoise stability。
- `scripts/run_attention_counterfactual_eval.sh`：可配置 top/random、remove/keep 的真实推理干预。
- `scripts/analyze_attention_counterfactual.py`：严格比较首个 action chunk，并保留 rollout success。
- 干预是显式 opt-in；未设置诊断环境变量时仍走原 FlashAttention 路径。
