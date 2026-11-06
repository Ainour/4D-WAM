# FastWAM 现有 Checkpoint 诊断测试协议

更新时间：2026-10-10

## 1. 目标与边界

本文档定义后续 Image/Video-Spatial 研究所需的诊断测试。所有测试均使用**现有最终 checkpoint**，不训练主体模型，也不比较同一实验的不同 step。

固定原则：

- 每个模型只使用当前正式评测对应的 `step_118005.pt`。
- 不进行 `10k/20k/40k/90k/118005` checkpoint 曲线比较。
- 不通过更多 entropy、agreement 或 attention 热力图直接决定模型优劣。
- 同一因果比较必须使用相同 checkpoint、任务、domain、simulator seed、policy seed、初始观测和 diffusion noise。
- 第一段 24-step action chunk 用于严格的同输入动作比较；执行动作后环境已经分叉，后续只作为 closed-loop 行为结果。

测试要回答四个问题：

1. 新增模块本身是在帮助还是破坏原模型？
2. 原 MoT 中 video 与 spatial 是否提供不可互相替代的动作信息？
3. Spatial 的有效信息来自二维几何结构、feature 内容，还是只是全局场景偏置？
4. Attention mass 最终是否形成了实际写入 action hidden state 的有效 message？

## 2. 固定模型与 checkpoint

### 2.1 Future-anticollapse baseline

```text
task config:
robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse

run directory:
/mnt/data/oss/data/ckpt/fastwam/
robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/
2026-09-08_14-56-47

checkpoint:
step_118005.pt

video-active layers:
6,7,8,11,12

spatial-active layers:
0,26,27,28,29
```

### 2.2 Cross-modal prediction

```text
task config:
robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction

run directory:
/mnt/data/oss/data/ckpt/fastwam/
robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/
2026-10-02_14-51-02

checkpoint:
step_118005.pt

video-active layers:
8,10,11,12,13

spatial-active layers:
0,25,27,28,29
```

### 2.3 Complementary Omega V1

```text
task config:
robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega

run directory:
/mnt/data/oss/data/ckpt/fastwam/
robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega/
2026-09-30_11-30-46

checkpoint:
step_118005.pt
```

V1 没有纳入当前受控 30 层 active-layer atlas。正式做 layer-specific intervention 前，应先为该 checkpoint 单独计算 routing mass 和 active layers，不能直接套用 baseline 层号。

### 2.4 Complementary Omega Sidecar V2

```text
task config:
robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar

run directory:
/mnt/data/oss/data/ckpt/fastwam/
robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/
2026-09-30_04-27-21

checkpoint:
step_118005.pt
```

Sidecar V2 主要作为复杂融合结构的机制对照，不作为当前成功率主候选。

## 3. 测试阶段与样本量

### 3.0 当前执行口径：每任务一成功一失败

本轮先采用低成本的 outcome-paired 口径：baseline、Cross-modal prediction、V1、Sidecar V2 在每个 mix5 任务的 `demo_randomized` 中，各保留一条成功和一条失败的完整轨迹。达到两个 outcome quota 后立即停止该 model-task，不保留额外轨迹。

先在 identity 条件发现并固定这两个 simulator seeds，随后所有机制干预都精确重放相同 seeds、policy seed、初始场景和 diffusion noise。成功与失败用于机制对照，不用于估计正式成功率；如果同一 model-task 在最多 10 个合格 episode 内没有同时出现两种结果，则标记为 incomplete，不用其他 seed 静默替代。

当前输出根目录：

```text
/mnt/data/oss/data/evaluate_results/robotwin/
ckpt_diagnostic_trajectories_20261010_succ_fail_v1/
```

对应 launcher：

```text
scripts/run_ckpt_diagnostic_trajectory_collection.sh
scripts/run_ckpt_diagnostic_exact_seed.sh
```

### 3.1 Smoke 阶段

用途：检查实现和可重复性，不形成模型结论。

```text
任务：open_microwave
domain：demo_randomized
episodes：1
simulator seed block：42（首个场景 seed 为 4300000）
policy seed：42
attention seed：20261010
replan steps：24
```

### 3.2 Screen 阶段

用途：低成本筛掉无效或解释不清的条件。

```text
模型：baseline、Cross-modal prediction、V1、Sidecar V2
任务：hanging_mug、move_stapler_pad、open_microwave
domain：先 demo_randomized，随后补 demo_clean
episodes：每格 5 个 paired episodes
```

### 3.3 Confirm 阶段

只保留 Screen 阶段有稳定动作效应的条件。

```text
任务：5 个 mix5 任务
domain：demo_clean + demo_randomized
episodes：每格 20 个 paired episodes
```

### 3.4 Formal 阶段

只用于验证最终 1～2 条关键结论。

```text
任务：5 个 mix5 任务
domain：demo_clean + demo_randomized
episodes：每格 100 个 paired episodes
```

正式报告必须给出 paired success difference、95% bootstrap confidence interval 和成功/失败翻转数，而不是只给宏平均。

## 4. 正式测试前的工具校验

当前 `scripts/run_attention_counterfactual_eval.sh` 是单任务、单 episode、固定 `demo_randomized` 的 pilot。`scripts/analyze_attention_counterfactual.py` 也假设每个 condition 只有一条轨迹。批量测试前必须先完成以下校验和扩展。

### 4.1 完全重复测试

同一 checkpoint、任务、场景、policy seed、condition 和 attention seed 连续运行两次。

验收标准：

- 首个 24-step action chunk 完全一致，或 normalized RMSE 小于 `1e-6`。
- success 相同。
- random intervention 选择的 keys 相同。

Cross-modal prediction smoke 示例：

```bash
cd /mnt/data/nas/yangrc/project/FastWAM

RUN_ID=repro_a \
GPU_ID=0 \
TASK_NAME=open_microwave \
FRACTION=0.1 \
ATTN_SEED=20261010 \
TASK_CFG=robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction \
CKPT_DIR=/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_cross_modal_prediction/2026-10-02_14-51-02 \
CKPT_FILE=step_118005.pt \
MODEL_NAME=cross_modal_prediction \
VIDEO_LAYERS=8,10,11,12,13 \
SPATIAL_LAYERS=0,25,27,28,29 \
CONDITIONS=none,attn_remove_random_video \
bash scripts/run_attention_counterfactual_eval.sh
```

将 `RUN_ID` 改为 `repro_b` 后原样重跑并比较结果。

### 4.2 增加 `attn_identity`

当前：

- `none` 走原 FlashAttention 路径；
- intervention 走显式 softmax + matmul 路径。

因此 `none` 与 intervention 的绝对动作差异可能包含 attention kernel 数值差异。正式测试需要增加 `attn_identity`：强制走与 intervention 相同的显式计算路径，但不改变 mask。

正式动作 effect 应以 `attn_identity` 为基准。建议验收标准：

```text
normalized_RMSE(none, attn_identity) < 0.1%
```

Top-vs-random 两者已经走同一计算路径，因此当前 pilot 的相对选择性仍有意义。

### 4.3 100% 删除一致性

当 `FRACTION=1.0` 时，top 与 random 都删除目标模态全部 keys，因此应满足：

```text
remove_top_video == remove_random_video
remove_top_spatial == remove_random_spatial
```

若不一致，说明 mask、随机选择或结果配对存在错误。

### 4.4 干预状态清理

同一进程按以下顺序测试：

```text
identity → remove_spatial → identity
```

前后两次 identity 输出必须相同，确保 intervention 不会泄漏到后续 inference。

### 4.5 多 episode 支持

正式运行前需要：

- launcher 支持 `DOMAIN`、`EVAL_EPISODES`、`EVAL_SEED`。
- analyzer 允许每个 condition 包含多条 `traj.npz`。
- analyzer 按 simulator seed 而不是 episode 文件名配对。
- 若某个 condition 缺失 seed，应报错或显式列为 unmatched，不能静默丢弃。

## 5. 测试 A：新增 residual 是否有用

### 5.1 Sidecar V2 full vs zero-residual

Sidecar V2 保留原 baseline 主路径，因此 full 与 `zero_residual` 能较干净地隔离 sidecar correction。

Full：

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

GPU_ID=0 \
EVAL_EPISODES=10 \
EVAL_SEED=42 \
DIAG_INTERVENTION=none \
MECHANISM_DIAG=1 \
bash scripts/run_eval_with_diagnostics.sh \
  sidecar_full_screen \
  robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar \
  /mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21/checkpoints/weights/step_118005.pt \
  /mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21/dataset_stats.json \
  hanging_mug move_stapler_pad open_microwave
```

Zero residual：

```bash
GPU_ID=0 \
EVAL_EPISODES=10 \
EVAL_SEED=42 \
DIAG_INTERVENTION=zero_residual \
MECHANISM_DIAG=1 \
bash scripts/run_eval_with_diagnostics.sh \
  sidecar_zero_screen \
  robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar \
  /mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21/checkpoints/weights/step_118005.pt \
  /mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_complementary_omega_sidecar/2026-09-30_04-27-21/dataset_stats.json \
  hanging_mug move_stapler_pad open_microwave
```

解释：

| 结果 | 结论 |
|---|---|
| zero 优于 full | sidecar correction 在破坏主路径 |
| full 优于 zero | sidecar 提供行为增益 |
| 动作几乎相同 | sidecar 实际贡献过弱或 gate 塌缩 |
| 动作明显不同但成功率相同 | sidecar 改变动作，但尚无任务收益 |

### 5.2 V1 full vs zero-residual

V1 的 `zero_residual` 只关闭 ComplementaryBranchFusion correction；raw Omega pooling 仍然存在，原 Perceiver 也不会恢复。因此它回答的是：

> 在 V1 raw-pooling 架构内部，新增 video/spatial correction 是否有用？

它不能回答 raw pooling 是否优于 Perceiver。

### 5.3 记录指标

- 首个 action chunk 的 normalized RMSE、arm RMSE、gripper RMSE。
- 每个 horizon step 的 RMSE。
- 每个 residual branch 的 RMS。
- gate 均值及跨 episode 方差。
- closed-loop success 和首次明显轨迹分叉时刻。

## 6. 测试 B：原 MoT 的模态因果必要性

优先对 baseline 和 Cross-modal prediction 运行，因为它们没有额外推理融合分支，解释最干净。

### 6.1 Active-layer top-vs-random

固定：

```text
fraction = 0.10
conditions:
  attn_identity
  attn_remove_top_video
  attn_remove_random_video
  attn_remove_top_spatial
  attn_remove_random_spatial
```

核心指标：

```text
necessity_selectivity(modality)
= effect(remove_top) - effect(remove_random)
```

同时报告 top/random effect ratio，但 random effect 很小时 ratio 容易不稳定，不能只报告比值。

### 6.2 完整模态删除

固定：

```text
fraction = 1.0
conditions:
  attn_identity
  attn_remove_top_video
  attn_remove_top_spatial
```

`fraction=1.0` 时无需同时跑 random 条件。

分别测试以下层组：

1. 模型自己的 active top-5 layers。
2. `spatial / early = 0,1`。
3. `video / middle = 6..23`。
4. `spatial / late = 24..29`。
5. `all layers = 0..29`，只用于判断整体必要性。

不要把 all-layer 删除解释成正常模型的层级机制；它是强破坏性诊断。

### 6.3 动作指标

- 全 action normalized RMSE。
- 左臂、右臂分开 RMSE。
- 双 gripper RMSE 和开合状态翻转率。
- 24 个 horizon step 各自 RMSE。
- 最大绝对变化。
- action direction cosine。
- 首次超过预设动作差异阈值的 horizon step。

### 6.4 Closed-loop 指标

- success。
- 首次状态/动作明显分叉时刻。
- episode length。
- 失败阶段：未接近、错位、未抓住、操作失败、释放失败。
- 是否发生碰撞或选择错误机械臂。

## 7. 测试 C：Video-Spatial 2×2 交互

当前 intervention 一次只能指定一个模态，需要增加同时删除 video 和 spatial 的 condition。

运行：

```text
full
no_video
no_spatial
no_video_no_spatial
```

动作差定义：

```text
delta_video = action_full - action_no_video
delta_spatial = action_full - action_no_spatial
delta_both = action_full - action_no_video_no_spatial
```

非线性交互：

```text
interaction =
||delta_both - delta_video - delta_spatial|| /
(||delta_both|| + 1e-8)
```

贡献方向：

```text
cosine(delta_video, delta_spatial)
```

解释：

- interaction 低：两个模态近似独立相加。
- interaction 高：存在明显非线性交互，单模态删除不能完整解释融合。
- cosine 为正：两个模态推动相似动作。
- cosine 接近 0：更接近互补。
- cosine 为负：两个模态可能竞争或互相纠错。

交互阈值只用于 Screen 阶段排序，正式结论使用 seed 分布和置信区间。

## 8. 测试 D：Spatial 内容与二维结构

干预位置必须放在 VGGT-Omega raw feature 输出之后、Perceiver/pooling/sidecar encoder 之前。不能只 shuffle Perceiver latent 的顺序，因为下游 key/value attention 对联合 token 排列通常具有置换不变性。

### 8.1 条件

```text
spatial_raw_identity
spatial_raw_position_shuffle
spatial_raw_row_shuffle
spatial_raw_col_shuffle
spatial_raw_cross_episode_swap_same_task
spatial_raw_cross_episode_swap_different_task
spatial_raw_mean
spatial_raw_channel_shuffle
```

具体定义：

- `position_shuffle`：打乱 `24×32` feature 与网格位置的对应关系，后续位置/网格定义保持不变。
- `row_shuffle/col_shuffle`：只破坏一个轴的结构。
- `cross_episode_swap_same_task`：换成同任务不同 seed 的 raw Omega。
- `cross_episode_swap_different_task`：换成另一任务的 raw Omega。
- `mean`：每个 token 替换为当前样本所有 token 的均值，保留全局统计但删除局部结构。
- `channel_shuffle`：所有 token 使用相同 channel permutation，保留空间布局但破坏 feature 语义。

Shuffle 条件至少固定运行三个随机种子：

```text
20261010, 20261011, 20261012
```

### 8.2 解释

| 结果 | 含义 |
|---|---|
| position shuffle 几乎无影响 | 没有有效利用 spatial 几何布局 |
| mean 与 identity 接近 | 主要使用全局偏置或场景 summary |
| cross-episode swap 影响大 | 使用 observation-specific spatial 信息 |
| same-task swap 小、different-task swap 大 | 主要编码任务/场景类别 |
| channel shuffle 大、position shuffle 小 | 依赖 feature 语义，不依赖位置 |
| position 和 channel shuffle 都大 | 同时使用空间结构和 feature 内容 |

## 9. 测试 E：真实 `Attention × Value` message

Attention routing mass 只反映 softmax 概率。真实写入 action hidden state 的信息为：

```text
softmax(QK^T) · V · W_out
```

需要在不改变 forward 输出的前提下，将原始全局归一化 attention 分解为：

```text
message_video   = sum(keys in video)   p_key * V_key
message_spatial = sum(keys in spatial) p_key * V_key
message_action  = sum(keys in action)  p_key * V_key
```

注意：不能在模态内部重新归一化，否则不再是原 forward 的真实贡献。

每层只保存 reduced scalar：

```text
routing_mass/{video,spatial,action}
message_pre_out_rms/{video,spatial,action}
message_post_out_rms/{video,spatial,action}
cosine/video_spatial
cosine/video_total
cosine/spatial_total
```

最好继续记录经过 action expert output projection、gate MSA 和 residual addition 后的 RMS。

辅助指标：

```text
message_efficiency_spatial =
post_out_spatial_rms / (spatial_routing_mass + 1e-8)
```

典型解释：

- Spatial mass 大、message 小：模型虽然看了 spatial，但 value/output projection 没有传递有效信息。
- Spatial mass 小、message 大：少量 spatial keys 提供强贡献。
- Video/spatial message 高度同向：信息可能重复。
- Video/spatial message 方向相反：可能存在纠错，也可能互相干扰，需要结合消融后的行为判断。

## 10. 测试 F：冻结表示的增量信息 Probe

该测试不更新原 checkpoint，只训练小型 ridge/linear probe。

### 10.1 输入

从固定层提取：

- video action readout/message；
- spatial action readout/message；
- video + spatial；
- action hidden state。

优先层：early spatial、middle video、late spatial/action 各取一个代表层；最终层号根据各模型 routing 选择。

### 10.2 目标

- expert 下一步 action。
- 未来 24-step action chunk。
- arm action。
- gripper action。
- 若数据可获得，再预测末端位姿变化。

### 10.3 比较

```text
R2(video)
R2(spatial)
R2(video + spatial)

spatial_increment = R2(video + spatial) - R2(video)
video_increment = R2(video + spatial) - R2(spatial)
```

为避免拼接维度带来不公平容量，video/spatial 应分别先做固定维度 PCA，或对所有输入使用同一正则化搜索和严格 held-out split。

解释：

- `video+spatial > video`：spatial 包含 video 没有的动作信息。
- `video+spatial ≈ video`：spatial 大部分冗余。
- spatial probe 好，但模型实际 message 小：问题在 readout/训练利用方式。
- spatial probe 本身差：问题更可能在 spatial representation/tokenizer。
- spatial 主要提高 gripper：更可能提供接触或抓取信息。

## 11. 测试 G：完整轨迹的阶段性干预

首个 replan 适合严格因果动作比较，但无法判断 spatial 在接触阶段的价值。Confirm 阶段应沿完整轨迹在每次 replan 记录：

```text
approach
alignment
pre-contact
contact/grasp
manipulation
release
```

每阶段比较：

```text
identity
remove video
remove spatial
spatial position shuffle
remove top spatial
remove random spatial
```

阶段标签优先根据任务状态、末端距离、gripper 状态和环境事件自动生成；不能只按固定时间比例划分。

重点检查：

- spatial removal 从哪个阶段开始显著改变动作；
- gripper effect 是否集中在 contact 前后；
- wrist video 是否只在局部接触阶段有独有贡献；
- attention/message 突变是否先于动作错误；
- 成功与失败从哪个 replan 开始分叉。

## 12. 结果统计格式

每条 episode 记录：

```text
model
checkpoint
task
domain
simulator_seed
policy_seed
attention_seed
condition
layer_group
fraction
baseline_success
condition_success
first_chunk_action_rmse
normalized_action_rmse
left_arm_rmse
right_arm_rmse
left_gripper_rmse
right_gripper_rmse
action_max_abs
first_divergence_step
failure_stage
```

每个 condition 汇总：

- 均值、中位数、标准差。
- paired bootstrap 95% CI。
- condition 相对 identity 的 paired success difference。
- baseline-success/intervention-fail 数量。
- baseline-fail/intervention-success 数量。
- top-vs-random necessity/sufficiency selectivity。
- task 间方差，防止单任务提升掩盖其他任务退化。

## 13. 实现优先级

正式大规模测试前，按以下顺序补测试基础设施：

1. `attn_identity`，消除 FlashAttention 与显式 attention 路径混杂。
2. Counterfactual launcher 支持 `DOMAIN`、`EVAL_EPISODES`、`EVAL_SEED`。
3. Analyzer 支持多 episode、按 simulator seed 严格配对。
4. 完整 video/spatial 删除和双模态同时删除。
5. Raw Omega shuffle/mean/swap。
6. Per-modality `Attention × Value` message 诊断。
7. 保存固定初始 observation，支持无需重复模拟器的离线 inference replay。
8. 冻结表示 probe 和完整轨迹阶段分析。

前三项是正式测试的必要条件；第四至第六项用于定位后续应改 representation、readout 还是融合关系。

## 14. 推荐执行顺序与停止条件

### 阶段 1：工具验证

- 重复性测试通过。
- `none` 与 `attn_identity` 数值底噪可接受。
- `fraction=1.0` 的 top/random 一致。
- 多 episode seed 配对无缺失。

未满足这些条件时，不启动批量评测。

### 阶段 2：新增分支价值

- Sidecar V2 full-vs-zero。
- V1 full-vs-zero。

若 zero 在多个任务上稳定优于 full，则停止继续分析该新增 residual 的 attention 形状，直接将其判断为当前 checkpoint 的有害或过强分支。

### 阶段 3：基础模态必要性

- Baseline 与 Cross-modal prediction active-layer top-vs-random。
- 100% video/spatial 删除。
- 2×2 video/spatial 交互。

若 spatial 删除影响很小，则优先研究 representation/readout；不再增加融合 attention。

### 阶段 4：Spatial 内容诊断

- Raw position/channel/mean/cross-episode 干预。
- Attention×Value message。
- 冻结线性 probe。

决策规则：

```text
Spatial 是否包含独有动作信息？
├── 否
│   ├── Probe 也没有：改 spatial representation/tokenizer
│   └── Probe 有但模型不用：改 readout或训练目标
└── 是
    ├── 贡献有益：保留原 attention，改善 spatial 压缩
    ├── 只在接触阶段有益：加强阶段/接触相关表示
    └── 贡献经常有害：做 spatial confidence/质量校准
```

### 阶段 5：闭环确认

只对阶段 2～4 得到的少量明确假设运行 20/100 episode 正式测试。不要对所有诊断条件进行完整五任务大规模 rollout。

## 15. 现有实现索引

- Attention 评估原则：`docs/attention_evaluation_protocol.md`
- Counterfactual launcher：`scripts/run_attention_counterfactual_eval.sh`
- 单 episode counterfactual analyzer：`scripts/analyze_attention_counterfactual.py`
- Full/zero residual launcher：`scripts/run_eval_with_diagnostics.sh`
- 临时诊断 hook：`src/fastwam/diagnostics/mechanism.py`
- MoT attention intervention：`src/fastwam/models/wan22/yrc_mot.py`
- 轨迹记录：`src/fastwam/diagnostics/traj_dump.py`
- 当前结论：`docs/current_evaluation_conclusions_20261010.md`

