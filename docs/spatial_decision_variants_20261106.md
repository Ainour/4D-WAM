# Spatial 自主定位：三个独立实现

状态：实现及 CPU 小模型验证；没有 GPU 吞吐、完整训练或 RoboTwin 成功率结论。
旧 preserve-mass、dynamic-α、Head-MoE、Pixel/Attention MoE 默认行为不变。

## 方法和评价

| 启动名称 | 机制 | 主要假设 | 主要代价/风险 |
|---|---|---|---|
| `position` | 每 action/head/网格位置一个 gate，混合原生 spatial 和 video 条件分布 | 同一张图的不同区域应分别相信两模态 | 归一化会耦合共享区域位置；尖锐 gate 不等于正确 |
| `strategy` | native/copy/local-transport 三种定位策略专家，按 action/head 路由 | video 正确、video 偏移、spatial 更好是三种不同情况 | transport 只能修正局部偏移；专家可能冗余 |
| `counterfactual` | 同样的三专家，定期增加反事实 action-loss 路由监督 | 主任务反传不足以教会 router 选择 | 每个校准 microbatch 额外 E 次无梯度完整前向；仅为 batch 级弱标签 |

位置 gate 是分布门控；后两者是 dense soft MoE，所有候选均计算，不宣称稀疏加速。
优先比较 `position` 与 headwise dynamic-α，再比较两专家/三专家 `strategy`，最后比较
`strategy` 与 `counterfactual`。相同 checkpoint、seed、数据和训练步数，另报 wall time。

## 共同不变量

- 只改变 action→current spatial 位置权重，读取原始 spatial V；video/wrist/action-self 保持原路径。
- 明确使用第一帧 head-camera 对应的 8×10 网格；共同可见性取实际 query/key mask。
- `p_s` 是 native spatial 条件分布，`C` 是共同可见位置，`M_C=sum(p_s[C])`。
  任意候选 `u` 最终变为：`p[~C]=p_s[~C]`、`p[C]=M_C*normalize(u[C])`。
  spatial 私有位置的每一项概率不变，spatial 总质量仍为 native `m_s`。
- 空共同区域回退 native；video 源质量小于等于 1e-8 时 guided 分支回退 native；
  spatial 全不可见时读出为零。全无可见 key 的行安全返回零，不在每层 `.item()` 检查。
- FP32 attention/route，输出回到原 dtype。joint、video/spatial prefill、cached action 共用生命周期。

## 1. Position gate

`g[B,H,A,N]` 的 logits 来自低维 `Q_A` 与位置内容的乘积，以及两路分布的线性证据：

```
position_features = [LN(K_s), LN(V_v), LN(V_s)]
logits = project(Q_A) @ project(position_features)^T / sqrt(rank)
       + linear([p_s_conditional_on_C, p_v])
g = sigmoid(logits)
u = (1-g) * p_s_conditional_on_C + g * p_v
p = restore_private(p_s, u, C)
read = m_s * p @ V_s
```

使用 V 提供 video 内容证据，避免对两个不同 RoPE 坐标系下的 K 直接做相似度比较。
每层参数共享于 heads，但每个 head 的输入与 gate 不同。
位置投影和概率证据权重零初始化，query 投影小随机初始化；初始 gate 恒为 0.9。
第一步 query 投影梯度可为零，位置投影具有梯度，后续可共同学习。
没有 alpha_min；sigmoid 在有限 logits 下只能逼近 0/1，mask fallback 则精确回退 native。

## 2. Strategy MoE

候选顺序固定为 native、copy、transport：

```
E0 = p_s
E1 = restore_private(p_s, p_v, C)
E2 = restore_private(p_s, p_v @ T_masked, C)
g = softmax(linear([LN(Q_A), LN(p_v @ V_v), LN(p_s @ V_s)]))
p = sum_e g_e * E_e
```

`T` 复用现有 local transport，radius=1，中心概率=0.95，内容 logit 修正界=2。
每个 action 在其可见目标范围内重新归一化 transport 的每个源行，源不越过局部半径。
实现通过行质量与矩阵乘法完成，避免物化 `[B,H,A,N,N]`。
默认 gate 初始 `[0.05,0.9,0.05]`。关闭 transport 后为 `[0.1,0.9]`，
即两固定分布的 dynamic-α 消融，但 router 参数结构不同，不能声称严格等容量。

## 3. Counterfactual calibration

默认每 20 个训练 microbatch 校准一次，复用同一模型参数，在所有层分别强制
native/copy/transport，运行无梯度前向。三次对照与主前向均重放相同 Python、NumPy、
PyTorch CPU/CUDA RNG，保持噪声、timestep 和随机层相同；外部 RNG 只推进一次主前向。
不切换 train/eval 模式。异常时还原 RNG 并清除 forced expert。

```
target = softmax(-batch_mean_weighted_action_losses / temperature)
pooled_gate = mean_{layer,batch,head,action}(router(detached_features))
aux = -sum(target.detach() * log(pooled_gate))
loss = original_task_loss + cf_weight * aux
```

默认 temperature=0.1，weight=0.01。这里的 action loss 是现有接口返回的、含 action
loss 权重和 scheduler 权重的 batch 均值；temperature 的单位也是此损失单位。
辅助权重只在采样到的校准调用生效，没有乘以采样周期补偿；修改周期会改变平均辅助强度。
没有按样本/位置的 oracle 标签。该弱监督只约束本 batch 总体专家偏好，无法证明
router 逐位置选择正确；分歧较大的 batch 可能冲淡偏好。loss 接近时目标自然接近均匀。
辅助梯度只进入 router，目标、router 输入和 transport 均不接收辅助梯度；主任务仍正常训练全部路径。
不使用 balance loss 强迫不同模态长期等量。

每个校准调用额外 E 次完整 no-grad training_loss（会重复 encoder/video 等计算，尚未共享预编码）。
每 20 次、3 专家约增加 0.15 次额外前向/训练调用；这不是 wall-time 增长比例。
评估 training_loss 和推理不运行校准。支持 `decision_cf_weight=0` 辅助 loss 消融。

## 配置与命令

```bash
bash scripts/train_spatial_decision.sh position 8 42
bash scripts/train_spatial_decision.sh strategy 8 42
bash scripts/train_spatial_decision.sh counterfactual 8 42

# 两专家消融
bash scripts/train_spatial_decision.sh strategy 8 42 model.decision_transport_enabled=false

# 显式从原始 all-layer Preserve-mass 热启
bash scripts/train_spatial_decision.sh strategy 8 42 \
  model.decision_init_checkpoint=/path/to/run/checkpoints/weights/step.pt

# 只打印命令
SPATIAL_DECISION_DRY_RUN=1 bash scripts/train_spatial_decision.sh position 8 42
```

数据与模型路径继承原 preserve-mass task/model；脚本透传所有 Hydra overrides。
热启要求原始 `run/config.yaml`，核对 all-layer、scale=1 和所有几何，再加载原组件，
只初始化新模块。不加载原 optimizer/step。默认初始行为偏向复制，但不等价于 preserve-mass。
同 variant resume 严格检查参数、配置签名，不能跨 position/strategy/counterfactual 加载。
microbatch 计数存入 mot checkpoint；不同 interval/温度/weight 也属于精确 resume 签名。
沿用项目的权重加载与完整训练状态恢复入口，不能把权重加载当作完整 optimizer/RNG resume。

| 参数 | 默认 | 含义 |
|---|---:|---|
| decision_rank | 16 | position gate 低维投影宽度 |
| decision_copy_init | 0.9 | 初始复制偏好，严格在 (0,1) |
| decision_transport_enabled | true | strategy/CF 是否包含第三专家；position 不使用 |
| decision_radius | 1 | transport 的二维 Chebyshev 半径 |
| decision_center_probability | 0.95 | transport 初始同位置概率 |
| decision_logit_bound | 2.0 | transport 内容修正界，范围 (0,5] |
| decision_metrics_every | 20 | 诊断采样周期，训练 microbatch 单位 |
| decision_cf_every | 20 | CF 校准周期，训练 microbatch 单位 |
| decision_cf_weight | 0.01 | CF 辅助 loss 权重，可设 0 |
| decision_cf_temperature | 0.1 | CF 目标 softmax 温度，正数 |

## 诊断与性能

新版本的 mask 检查不逐层读回 GPU scalar；诊断只在采样 microbatch 计算，
逐层 GPU 指标汇总后一次转 CPU。沿用的 trainer 仍会逐项 gather，但新增指标不再扩展成
数百项。旧变体的性能问题本次不改。调整 metrics 周期时应与 trainer.log_every 和
gradient accumulation 对齐，确保采样发生在会被打印的优化步最后一个 microbatch。

开启 attention recorder 时，`attn_weights` 就是真实生效权重；
`as_refinement_details` 包含位置 gate，或 gates/experts/transport/expert_reads。
expert_reads 已乘 gate 与 spatial mass，其 sum 可重构 spatial 读出。
逐层统计留在 `_as_refinement_metrics`，常规训练日志是跨层平均。
现有通用可视化可展示最终 attention；完整新诊断字段应从原始 recorder 读取，
本次没有修改旧 NPZ 导出器去增加这些字段。

## 验证入口

```bash
PYTHONPATH=src:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest -q tests/test_spatial_decision.py
```

覆盖独立 transport oracle、位置冲突、私有质量、空 mask、原 V 重构、真实 MoT cache、
checkpointed backward、BF16、checkpoint/热启、配置 compose、脚本、反事实 RNG/梯度/异常恢复。
GPU smoke、真实吞吐和成功率仍需在有 GPU 的训练服务器执行。

本轮在 `fastwam-vggt-omega` 环境执行上述新测试，以及
`test_video_spatial_moe.py`、`test_as_copy_refinement.py`、
`test_as_copy_grid_all_preserve_mass.py`，合计 **116 passed, 2 warnings**。
Python 编译、shell 语法、train/sim_robotwin Hydra compose 和工厂导入均通过。
