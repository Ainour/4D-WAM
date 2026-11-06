# Preserve-mass 后的两条独立实验：内容修正 / 局部对应

日期：2026-10-27。新增训练实现，不代表已经取得成功率收益。

## 共同对照与边界

对照为 `as_copy_grid_all_preserve_mass`。两版分别启动，不叠加。

- 冻结 VGGT-Ω → 原有 `24×32 → 8×10` GridPool → spatial MoT expert。
- Video 仍使用三相机 mosaic；仅第一帧、顶部 head camera 的 80 格提供 attention 来源。
- 仍保留全部 30 层的原生 spatial joint-softmax mass `m_S`，只修改模态内的位置分布。
- 实际读取的是 spatial expert 自己的 `V_S`，没有注入 video value，没有 raw-Ω residual gate，没有新增整条 spatial 分支的缩放参数。
- 新模块随原模型一起训练；VGGT 冻结规则不变。不默认冻结 MoT，不从已有 preserve checkpoint 微调。
- 原 video/action/spatial-current/spatial-future loss 和 current diversity/variance anti-loss 全部沿用。**没有额外开启 predicted-clean future anti-loss**，以免同时改变 attention 和 loss。训练仍预测 spatial future，action 的 mask 仍不可读取 future。
- 默认每卡 batch 4、8 卡、5 epochs、lr=1e-4、seed=42。两版训练预算一致；检查点输出使用不同 task 目录。

## 方案 1：as_copy_spatial_rescore

先获得原 preserve-mass 的条件分布 `p0`，然后让 action query 和 spatial key 给出每个位置的内容修正：

```text
q = LayerNorm(Q_action)，k = LayerNorm(K_spatial)
delta = B * tanh((q W) k^T / sqrt(head_dim))
p_new = normalize(p0 * exp(delta))
P_action_spatial = m_S * p_new
spatial_readout = P_action_spatial @ V_spatial
```

Q/K 来自当前 MoT 层（含其原有 RoPE），不额外改变空间编码。W 为每层独立、各 head 共享的 `head_dim × head_dim` 矩阵；默认 128×128，没有压缩通道。每个 action token/head 得到不同位置修正。

`W=0` 初始化，初始 `delta=0`。正常 head mass 条件下，初始化函数与 preserve-mass 一致。单个零初始化线性层仍有第一步梯度，不使用“零 gate × 零网络”的死初始化。B 默认 1.0，是固定的 log-weight 修正界限，可用 `model.as_rescore_logit_bound` 设置。

这一版检验：video 给出初始读取区域，spatial 内容能否纠正“video 位置上合理，但不适合读取几何”的分配。它不会凭空激活 p0 中严格为零的位置。

## 方案 3：as_copy_local_transport

从第一帧 head-video 与当前 spatial 的完整、逐 head 的 projected value 特征学习位置对应。这里用 value 作为匹配内容，避免把两侧不同的 RoPE 编码当作位置对应依据；value 本身不被替换。

```text
v = LayerNorm(V_head_video)，s = LayerNorm(V_spatial)
delta_ij = B * tanh((v_i W) s_j^T / sqrt(head_dim))
T_ij = softmax_j(log(T0_ij) + delta_ij)，仅局部邻域有效
p_new = p_head_video @ T
P_action_spatial = m_S * normalize(mask_spatial * p_new)
spatial_readout = P_action_spatial @ V_spatial
```

- 每个源位置 i 只允许指向同格及半径 1 的邻格，即最多 3×3。边界截断，不跨行绕回、不含 wrist。
- T 每行非负且和为 1；默认每层、每 head、每个样本各自计算，action 通过自己的 `p_head_video` 决定如何读取，不额外增加 action-conditioned T。
- 固定位置先验 T0 的中心为 0.95，其余 0.05 均分给有效邻居。W=0 初始化，所以初始是 **95% 原位置 + 5% 局部扩散**，是近 identity，不宣称精确等于旧模型。
- W 同样保持完整 head 维度，默认 128×128；每层独立、head 共享。B 默认 2.0。固定位置先验不会训练消失，内容修正有界，但不强迫网络一定偏离原对应。
- 原始两侧仍是共同 head 视野的 8×10 网格；T 学的是该网格尺度的局部对应，不能宣称恢复了真实像素级或三维严格对齐。

配置：`model.as_transport_radius=1`、`model.as_transport_center_probability=0.95`、`model.as_transport_logit_bound=2.0`。center_probability 是初始化/固定位置先验，不是训练后 T 中心概率的硬下限。

## Spatial 贡献保护与监控

两版都没有新增关闭 spatial 的可学习 gate，也不复制 video value；权重修改保持当前 `m_S`。video 源权重为零/极小时回退原生 spatial；所有 spatial key 被遮挡时保持零，不泄漏 future 或重新激活被 mask 的位置。这个稳定回退与历史 helper 在极小 source mass 下的行为不同，只作用于新变体。

不承诺端到端训练一定保留有效的 spatial 信息：原 `m_S`、value 投影、action 输出投影仍可训练。anti-loss 防表示坍塌，不保证 action 使用它。

每层记录 `metric_as_copy_spatial_rescore/.../layer_XX` 或 `metric_as_copy_local_transport/.../layer_XX`：

| 指标 | 含义 |
| --- | --- |
| spatial_mass / spatial_mass_min | action→current-S 的 joint attention 总占比，均值/最小值 |
| mass_error | 最终权重与原生 spatial 总占比的最大差异 |
| spatial_value_rms | 当前层 projected spatial value RMS |
| spatial_readout_rms | 最终 `P_AS @ V_S` 的总读出，不是 correction |
| refinement_delta_rms | 相对未修正 preserve-mass 读出的变化 |
| native_replacement_delta_rms | 相对原生 A→S 读出的变化 |
| spatial_post_o_gate_rms | spatial 读出经过 action W_O（不含公共 bias）及 gate_msa 后的更新 RMS |
| spatial_post_o_gate_to_mixed_rms | 上述更新 / 同层整个 attention 更新的 RMS；可大于 1，不是贡献百分比 |
| spatial_entropy / spatial_top10_mass | 模态内读取分布统计，不等同于正确性 |
| stat_delta_abs | 方案 1 内容修正绝对值均值 |
| stat_transport_center / stat_transport_entropy | 方案 3 局部映射中心概率与行熵 |

训练每层保存 detached 标量，一次 CPU 汇总；不增加 loss。输出投影后的指标仍是层内更新，不是最终 action 的因果归因。Recorder 的通用 `attn_weights` 已替换为实际生效权重，另存 prior/native/effective 及 delta/T；不以旧 copy 图冒充最终位置图。

## 生命周期和 checkpoint

joint training、video/spatial prefill、action-only cache 使用相同分布计算；prefill 不修改 V/S 自身的交互。T 每次由当层特征计算，不引入跨 replan/episode 的隐式缓存。模型训练入口和 infer 入口清空统计与 layout，推理退出（包括异常）清理临时状态。

新参数注册在 `mot.as_refiners` 中，`model.dit is model.mot`，进入原训练器的参数集合。沿用 save_checkpoint；load_checkpoint 严格核验参数键、形状和机制/几何/超参数 signature。只支持同配置精确恢复，旧 preserve-mass 或另一变体 checkpoint 会明确拒绝，不能用旧 optimizer 假装 resume。

## 启动

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

# 分别启动两项独立实验，每项使用 8 卡。
bash scripts/train_as_copy_refinement.sh spatial_rescore 8 42 \
  > fastwam_as_copy_spatial_rescore_seed42.log 2>&1

bash scripts/train_as_copy_refinement.sh local_transport 8 42 \
  > fastwam_as_copy_local_transport_seed42.log 2>&1
```

脚本自动填入 robotwin_select_yrc、train/val robotwin_test 文本缓存、原 Ω 权重和 wandb offline。可从任意 cwd 调用该脚本；`AS_REFINEMENT_DRY_RUN=1` 只打印展开命令。其他 Hydra overrides 放在末尾。

等价原始入口：

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_spatial_rescore \
  seed=42 data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  model.as_rescore_logit_bound=1.0 \
  wandb.mode=offline \
  > fastwam_as_copy_spatial_rescore_seed42.log 2>&1

bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_local_transport \
  seed=42 data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  model.as_transport_radius=1 \
  model.as_transport_center_probability=0.95 \
  model.as_transport_logit_bound=2.0 \
  wandb.mode=offline \
  > fastwam_as_copy_local_transport_seed42.log 2>&1
```

代码在独立 `yrc_as_copy_*` / `yrc_fastwam_as_copy_*` 模块及两套 model/task YAML 中。旧 runtime、旧模型和旧配置均不修改。

## 验证记录

- 新增 42 项测试；连同旧 preserve-mass、分层 α、动态 α 回归共 **85 项通过**。
- 覆盖显式 attention/梯度 oracle、mask 与极小 source mass、局部边界、初始化、第一步梯度、gradient checkpoint、bf16、joint/cached、多次 replan、训练多帧/推理首帧、future 不可见、post-O/gate 指标、精确 checkpoint/optimizer 恢复及非法配置。
- 两版 train/sim_robotwin Hydra factory 和文档完整训练命令 compose 通过；确认 batch 4、5 epochs、seed 42。
- `fastwam-vggt-omega` 训练环境真实 import、Python 编译、shell 语法、dry-run 及 whitespace 检查通过。pytest 使用现有评测环境，没有安装/修改训练环境依赖。
- 未运行完整 GPU 模型 smoke、实际训练或新 rollout；不能据这些测试宣称成功率提升。测试记录：`/tmp/fastwam_refinement_tests_20261027.log`。
