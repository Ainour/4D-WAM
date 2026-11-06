# FastWAM：as_copy 以来实验按做法分类汇总（2026-10-30）

> 范围：以 `as_copy_grid`（2026-10-12）为起点，包含同代基座、对照和之后所有变体；不包含 10-07 前历史方法。
> 历史数字来自 `.opencode/EXPERIMENT_LEDGER.md`、`.opencode/PROJECT_STATE_20261026.md` 和各评测 `summary.csv`，本次只增量补充。

## 0. 统一口径

- 五任务：`hanging_mug`、`move_stapler_pad`、`open_microwave`、`place_can_basket`、`turn_switch`。
- 每任务 `demo_clean` / `demo_randomized` 各 100 episodes。
- 训练终点统一 `step_118005`；除注明外训练 seed 42。
- 推理：10 denoise steps、replan 24、unseen instruction。
- **综合 = 10 个 task/domain 成功率等权平均**，不是按 episode 加权。
- 所有结果均为单 seed、非配对 rollout；5 pp 以内的差异不能当稳定结论。

## 1. 本次新增结果（2026-10-29 → 10-30）

| 方法 | Clean | Randomized | 综合 | 状态 |
|---|---:|---:|---:|---|
| **Layer-α（seed43）** | 61.2 | 59.4 | **60.3** | 五任务完成；本次最高新结果 |
| **Dynamic-α（seed43）** | 60.0 | 57.8 | **58.9** | 五任务完成 |
| **Direct + future-anti** | 57.4 | 57.2 | **57.3** | 五任务完成 |
| Fixed-half（seed43） | 54.0* | 48.0* | — | 仅 hanging_mug；配置口径待核对 |
| Preserve-mass seed43 复现 | — | — | — | 正在评测 hanging_mug，尚无完整结果 |

`*` 仅单任务，不可当五任务均值。Fixed-half 的 checkpoint `config.yaml` 和当前评测命令都出现 `model.as_copy_scale=0.75`，而任务 YAML/文档写的是 `0.5`，在核对前不要把 54/48 当作“固定 α=0.5”的结论。

## 2. 总排名（完整五任务结果）

| 方法 | 做法类别 | Clean | Rand | 综合 |
|---|---|---:|---:|---:|
| **Preserve-mass（全 30 层）** | AS-copy 分布替换 | **64.2** | **62.0** | **63.1** |
| Future-anticollapse 128 | 空间表示（旧参考） | 63.8 | 60.2 | 62.0 |
| GridPool native | 空间表示 | 61.8 | 61.6 | 61.7 |
| Direct | raw-Ω 读取 | 62.4 | 60.0 | 61.2 |
| **Layer-α（新）** | α 混合 | 61.2 | 59.4 | **60.3** |
| **Dynamic-α（新）** | α 混合 | 60.0 | 57.8 | **58.9** |
| AS-copy Grid（all-layer） | AS-copy 分布替换 | 56.2 | 60.0 | 58.1 |
| Soft Video Prior | spatial readout | 59.6 | 56.4 | 58.0 |
| Raw-Ω Future | 空间表示 | 61.6 | 54.0 | 57.8 |
| Raw-Ω Sidecar | raw-Ω 读取 | 56.8 | 58.4 | 57.6 |
| Spatial Wan init | 空间表示 | 57.0 | 58.0 | 57.5 |
| VS position mask | V/S 对应 | 57.2 | 57.6 | 57.4 |
| **Direct + future-anti（新）** | raw-Ω 读取 | 57.4 | 57.2 | **57.3** |
| Spatial head RoPE | 空间表示 | 57.8 | 55.8 | 56.8 |
| 纯 V/A MoT control | raw-Ω 对照 | 58.6 | 54.8 | 56.7 |
| AS-copy Perceiver | AS-copy 分布替换 | 53.2 | 60.0 | 56.6 |
| Spatial Query | spatial readout | 55.2 | 57.4 | 56.3 |
| Raw-Ω Future No-VS | 空间表示 | 57.0 | 55.6 | 56.3 |
| Conv-Spatial Future | 空间表示 | 59.0 | 53.2 | 56.1 |
| Candidate EMA | 空间表示 | 54.2 | 57.4 | 55.8 |
| VS position pair | V/S 对应 | 57.6 | 53.6 | 55.6 |
| VS key alignment | V/S 对应 | 55.2 | 55.6 | 55.4 |
| Raw-Ω Current | 空间表示 | 52.2 | 54.4 | 53.3 |

## 3. 按做法分类

### 3.1 改空间表示 / tokenizer

先改变 spatial 输入的表示，再让 action 读取。核心对比是：Perceiver、GridPool、Conv3D、raw-Ω identity token、Wan 初始化、位置编码、EMA 约束。

| 方法 | 做法 | Clean | Rand | 综合 | 状态 |
|---|---|---:|---:|---:|---|
| Future-anticollapse 128 | learned Perceiver 128 + future spatial + anti | 63.8 | 60.2 | 62.0 | 旧参考，不同基座 |
| GridPool native | 24×32 → 8×10 固定池化，保留 native A→S | 61.8 | 61.6 | 61.7 | 本代主对照 |
| GridPool + predicted-future anti | GridPool 加 predicted-clean anti-loss | — | — | — | 无正式五任务结果 |
| Conv-Spatial Future | 共享 Conv3D 得到 192 tokens | 59.0 | 53.2 | 56.1 | 完成 |
| Raw-Ω Future | identity tokenizer，current/future 各 768 | 61.6 | 54.0 | 57.8 | 完成 |
| Raw-Ω Current | 768 current + 独立 SpatialDiT，禁 V↔S | 52.2 | 54.4 | 53.3 | 完成，本代最低 |
| Raw-Ω Future No-VS | 768 future，只读 current/future S | 57.0 | 55.6 | 56.3 | 完成 |
| Spatial Wan init | Wan 权重插值到 SpatialDiT，折叠 t=0 | 57.0 | 58.0 | 57.5 | 完成 |
| Spatial head RoPE | spatial 8×10 用 head-video 对应 3D RoPE | 57.8 | 55.8 | 56.8 | 完成 |
| Candidate EMA | EMA video 候选集约束 native A→S 概率 | 54.2 | 57.4 | 55.8 | scheduler 与基线不同 |

**小结**：表示层没有超过 GridPool 61.7。Raw-Ω 的 current/future 组合没有带来收益；Conv3D、Wan init、head RoPE、EMA 都在 55.8–57.8 区间。

### 3.2 改 action→spatial 分布：AS-copy / 保留 mass

核心是让 action 读取 spatial 的条件分布不再完全由 native A→S 决定，而是复制 head-video 的位置分布；Preserve-mass 保留每层 spatial 总质量 `m_S`。

| 方法 | 做法 | Clean | Rand | 综合 | 状态 |
|---|---|---:|---:|---:|---|
| AS-copy Grid（all-layer） | mask native A→S，全 30 层复制 `P_h` 读 S value | 56.2 | 60.0 | 58.1 | 完成 |
| AS-copy Perceiver | `P_h` 插值到 768 patches，再 L2P 反投 128 latents | 53.2 | 60.0 | 56.6 | 完成 |
| AS-copy middle（旧） | 选中层替换 native `P_s` | 57.4 | 53.8 | 55.6 | 层错配，不能引用 |
| middle，正确 6–15 层 | 同上，显式覆盖训练层范围 | 55.0* | 50.7* | — | 仅 3/5 任务 |
| **Preserve-mass** | 全 30 层替换条件分布，保留 `m_s` | **64.2** | **62.0** | **63.1** | 当前最高 |
| Preserve-mass seed43 复现 | 同 Preserve-mass，只换训练 seed | — | — | — | 评测中 |
| AS-copy spatial rescore | 保留 `p0`，用 action/spatial QK 做有界内容修正 | — | — | — | 训练中（约 59k/118k） |
| AS-copy local transport | 在 3×3 邻域内学习 head-video → spatial 的位置对应 | — | — | — | 训练中（约 47k/118k） |

**小结**：AS-copy 家族里只有 Preserve-mass（63.1%）明显超过 GridPool 61.7%。但不能把它简单归因成“copy 本身有效”：all-layer copy 只有 58.1%，差异还包含 mass 规则、层范围和 seed。

### 3.3 改 action→spatial 的混合系数 α

在 Preserve-mass 的两种 spatial 分布之间加入混合系数：固定值、每层一个值，或每层由特征预测。

| 方法 | 做法 | Clean | Rand | 综合 | 状态 |
|---|---|---:|---:|---:|---|
| Fixed-half（α=0.5） | 全层固定 α=0.5，从训练开始混合 | 54.0* | 48.0* | — | 仅 hanging_mug；配置需核对 |
| **Layer-α** | 30 个可学习 logit，初始 α=0.9 | 61.2 | 59.4 | **60.3** | 完成 |
| **Dynamic-α** | 每层用完整 4D 特征预测 α | 60.0 | 57.8 | **58.9** | 完成 |
| Dynamic-α headwise | 输出每 head 一个 α | — | — | — | 训练中（约 55k） |
| α-aware | 额外输入两种位置分布和候选幅度 | — | — | — | 训练中（约 60k） |
| α-bounded | 静态偏好 + 有界动态 logit 修正 | — | — | — | 训练中（约 67k） |

**小结**：Layer-α 60.3% 是 α 系列最好的，但仍低于 Preserve-mass 63.1%；Dynamic-α 58.9% 没有超过 Layer-α。α 变体的收益目前不足以证明“逐层/动态选择比简单的统一混合更好”。

### 3.4 改 action→spatial 的打分 / 读取方式

不改 spatial 表示，也不整体复制分布，只改 current-S 的条件分布或 query。

| 方法 | 做法 | Clean | Rand | 综合 | 状态 |
|---|---|---:|---:|---:|---|
| **Soft Video Prior** | `softmax(Z_AS + α·log(p_v_smooth))`，α 初值 0 | 59.6 | 56.4 | **58.0** | 完成 |
| **Spatial Query** | `Q_AS = Q_A + W_up·SiLU(W_down·Q_A)`，零初始化 | 55.2 | 57.4 | **56.3** | 完成；open_microwave 来自 `_result_*.txt` |

**小结**：两者都低于 GridPool 61.7%。Soft Video Prior 在 open_microwave 72/64、place_can_basket 65/55，但 move_stapler_pad 只有 42/47；Spatial Query 没有显示出稳定收益。两者缺少严格的 `GridPool + future-anti` 同设置基线。

### 3.5 raw-Ω 读取路径 / Direct

保留 raw-Ω 表示，直接学习 action 如何读 Ω，或用 residual/sidecar 方式接入。

| 方法 | 做法 | Clean | Rand | 综合 | 状态 |
|---|---|---:|---:|---:|---|
| **Direct** | 固定 `p_h@T` 读 raw-Ω，5 层 scalar tanh gate，无 SpatialDiT | 62.4 | 60.0 | 61.2 | 完成 |
| **Direct + future-anti** | Direct 加 768 current/future SpatialDiT 流和 future anti | 57.4 | 57.2 | 57.3 | 完成 |
| Raw-Ω Sidecar | 保留 Perceiver/SpatialDiT，再补 raw-Ω residual | 56.8 | 58.4 | 57.6 | 完成 |
| 纯 V/A MoT control | 同 Direct 配方去掉 Ω 分支 | 58.6 | 54.8 | 56.7 | 关键对照 |

**小结**：Direct 61.2% 比同配方纯 V/A control 56.7% 高 4.5 pp，但仍低于 Preserve-mass。给 Direct 再加 future-anti 后掉到 57.3%，没有复现 Direct 的水平。

### 3.6 显式建模 V/S 对应关系

在 joint attention 中增加 video 与 spatial 的位置对应边、key 对齐或 value 交换。

| 方法 | 做法 | Clean | Rand | 综合 | 状态 |
|---|---|---:|---:|---:|---|
| VS position mask | joint softmax 增加 V_head[i] ↔ S_curr[i] 双向边 | 57.2 | 57.6 | 57.4 | 完成 |
| VS position pair | 对应位置 2×2 softmax，交换 V/S value | 57.6 | 53.6 | 55.6 | 完成 |
| VS key alignment | 80×80 key cosine 双向 soft CE，action 用插值 S key | 55.2 | 55.6 | 55.4 | 完成 |

**小结**：三条都低于 GridPool 61.7%。position mask 最好，但也只有 57.4%；显式位置约束没有转化为闭环收益。

## 4. 分类后的总体判断

1. **当前最优仍是 Preserve-mass 63.1%**，比 GridPool 高 1.4 pp；单 seed，不能宣称稳定超过 62.0% 的旧参考。
2. **第二条线是 GridPool 61.7% / Direct 61.2%**，属于“不改分布、只改表示或 raw-Ω 读取”的强基线。
3. **α 系列目前最好的是 Layer-α 60.3%**；Dynamic-α 58.9%，没有超过固定混合，说明“动态门控”不是免费收益。
4. **AS-copy 内部分化很大**：all-layer copy 58.1%，Preserve-mass 63.1%。关键差异是 mass 规则/层范围，不能把整个 AS-copy 家族一概而论。
5. **Spatial readout 和 V/S 对应系列没有超过 58%**：Soft Video Prior 58.0 最好，Spatial Query 56.3，VS mask 57.4。
6. **Raw-Ω 方向只有 Direct 站住**（61.2），Raw-Ω Current 53.3、No-VS 56.3、Direct+future-anti 57.3 都没有超过 Direct。

## 5. 新方法逐任务细节

### Layer-α（seed43）

| 任务 | Clean | Random |
|---|---:|---:|
| hanging_mug | 69 | 57 |
| move_stapler_pad | 54 | 61 |
| open_microwave | 57 | 50 |
| place_can_basket | 63 | 63 |
| turn_switch | 63 | 66 |
| **均值** | **61.2** | **59.4** |

### Dynamic-α（seed43）

| 任务 | Clean | Random |
|---|---:|---:|
| hanging_mug | 63 | 58 |
| move_stapler_pad | 55 | 50 |
| open_microwave | 61 | 65 |
| place_can_basket | 66 | 51 |
| turn_switch | 55 | 65 |
| **均值** | **60.0** | **57.8** |

### Direct + future-anti

| 任务 | Clean | Random |
|---|---:|---:|
| hanging_mug | 59 | 46 |
| move_stapler_pad | 54 | 52 |
| open_microwave | 59 | 68 |
| place_can_basket | 59 | 58 |
| turn_switch | 56 | 62 |
| **均值** | **57.4** | **57.2** |

### Soft Video Prior

| 任务 | Clean | Random |
|---|---:|---:|
| hanging_mug | 66 | 52 |
| move_stapler_pad | 42 | 47 |
| open_microwave | 72 | 64 |
| place_can_basket | 65 | 55 |
| turn_switch | 53 | 64 |
| **均值** | **59.6** | **56.4** |

### Spatial Query

| 任务 | Clean | Random |
|---|---:|---:|
| hanging_mug | 62 | 57 |
| move_stapler_pad | 49 | 48 |
| open_microwave | 52* | 59* |
| place_can_basket | 57 | 52 |
| turn_switch | 56 | 71 |
| **均值** | **55.2** | **57.4** |

`*` 来自 `_result_clean.txt` / `_result_random.txt`；该任务 `summary.csv` 缺失，但两个域各 100 episodes。

## 5.5 与“直接增加 spatial”的逐任务对比

这里把“直接增加 spatial”按旧台账理解为 **Omega MoT-DiT / Native MoT + spatial**（把 Omega token 直接作为新模态加入 MoT）。同时列出同代的 GridPool native 和 raw-Ω Direct，避免口径混淆。每格为 `clean / randomized`。

| 方法 | hanging_mug | move_stapler_pad | open_microwave | place_can_basket | turn_switch | Clean | Rand | 综合 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 直接增加 spatial（Omega MoT-DiT，旧基线） | 75 / 55 | 49 / 49 | 54 / 45 | 57 / 58 | 57 / 65 | 58.4 | 54.4 | 56.4 |
| GridPool native（同代直接 spatial 对照） | 70 / 62 | 56 / 55 | 66 / 57 | 61 / 69 | 56 / 65 | 61.8 | 61.6 | 61.7 |
| Direct（raw-Ω 直接读取） | 57 / 54 | 67 / 65 | 58 / 56 | 72 / 63 | 58 / 62 | 62.4 | 60.0 | 61.2 |
| **Preserve-mass（α=1）** | 53 / 55 | 53 / 46 | 82 / 77 | 71 / 66 | 62 / 66 | **64.2** | **62.0** | **63.1** |
| **Layer-α（α 相关）** | 69 / 57 | 54 / 61 | 57 / 50 | 63 / 63 | 63 / 66 | 61.2 | 59.4 | **60.3** |
| **Dynamic-α（α 相关）** | 63 / 58 | 55 / 50 | 61 / 65 | 66 / 51 | 55 / 65 | 60.0 | 57.8 | **58.9** |
| Fixed-half（α 相关，部分） | 54 / 48 | — | — | — | — | 部分 | — | — |

关键逐任务差异：

- **Layer-α vs Preserve-mass**：hanging_mug 提升到 69/57（Preserve 53/55），move_stapler_pad random 提升到 61（Preserve 46）；但 open_microwave 从 82/77 掉到 57/50，是总体下降的主要原因。
- **Dynamic-α vs Preserve-mass**：open_microwave 61/65、place_can_basket clean 66 尚可，但 place random 只有 51（Preserve 66），turn_switch 也下降到 55/65。
- **Layer-α vs 直接增加 spatial（56.4）**：综合 +3.9 pp，除 hanging_mug clean 外，其余任务大多更高。
- **Layer-α vs GridPool（61.7）**：综合 -1.4 pp；赢在 hanging_mug、place/turn 的部分设置，输在 open_microwave 的 clean/random 两个域。
- **Dynamic-α vs GridPool**：综合 -2.8 pp；open_microwave random +8，但 place_can_basket random -18，波动更大。

## 6. 运行中 / 待评

| 实验 | 状态 |
|---|---|
| Preserve-mass seed43 复现 | 五任务评测运行中；当前只开始 hanging_mug |
| Fixed-half | 仅 hanging_mug 54/48；`as_copy_scale` 配置 0.5 vs 0.75 需核对 |
| α headwise / aware / bounded | 训练中，约 55k–67k / 118k |
| AS-copy spatial rescore | 训练中，约 59k / 118k |
| AS-copy local transport | 训练中，约 47k / 118k |
| GridPool + predicted-future anti | 仍无正式五任务结果 |

## 7. 数据路径

- 台账：`.opencode/EXPERIMENT_LEDGER.md`
- 方法说明：`docs/as_copy_layer_alpha_20261025.md`、`docs/as_copy_dynamic_alpha_20261025.md`、`docs/as_copy_refinement_20261027.md`、`docs/dynamic_alpha_variants_20261027.md`
- 成功率根目录：`/mnt/data/oss/data/evaluate_results/robotwin`
- 本次新 tag：
  - `mix5_as_copy_layer_alpha_step118005`
  - `mix5_as_copy_dynamic_alpha_step118005`
  - `mix5_video_guided_raw_omega_direct_future_anti_step118005`
  - `mix5_as_copy_fixed_alpha_half_step118005`（部分）
  - `mix5_as_copy_grid_all_preserve_mass_20261027_step118005`（运行中）

## 8. 引用边界

- 不把 Future-anticollapse 128 的 62.0% 与 Preserve-mass 63.1% 当作严格同基座对比。
- 不把 Soft Video Prior / Spatial Query 与 GridPool 61.7% 当作严格同设置对比；它们缺 `GridPool + future-anti` 基线。
- 不把 Fixed-half 的单任务 54/48 当五任务结果。
- 不把单 seed 的 1–2 pp 差异写成稳定提升；目前没有多 seed、配对 rollout 或置信区间。
- 不把 attention 热图、α 数值或分支 RMS 当作成功率证据。
