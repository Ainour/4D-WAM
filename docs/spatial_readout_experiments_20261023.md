# Spatial Future Anti：两组读取机制实验

## 1. 目的与实验边界

在保留 spatial representation、未来预测和 anti-collapse 的条件下，测试是否能改善
**action 在 spatial 内部读什么**。不再次验证“spatial 是否有用”，不做不同 step checkpoint 扫描。

这是新实现，尚无新训练或成功率结果，不能预先声称能超过基线。

| 设置 | 原生对照 | A：Soft Video Prior | B：Spatial Query |
|---|---|---|---|
| Ω 表示 | head-only raw Ω 24×32 → GridPool 8×10 | 相同 | 相同 |
| 主干 | Video / Spatial / Action 三专家 MoT | 相同 | 相同 |
| 当前/未来 spatial | 原生 SpatialDiT | 相同 | 相同 |
| future 预测与 anti loss | 开启 | 相同 | 相同 |
| 修改 | 无 | A→S logits 加 video 软先验 | A→S 使用专用 query adapter |
| spatial 总 mass | 原生联合 softmax 决定 | 保留 | 保留 |
| video teacher | 无 | 仅当前 head conditional，默认 detach | 无 |
| 启用层（0-based） | 无 | `[6,7,8,11,12]` | `[6,7,8,11,12]` |

这里的“基线”精确指
`fastwam_yrc_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti`。
它与 `fastwam_yrc_spatial_future_anti` 的默认 **无额外 Wan init、无 head-aligned RoPE** 路径对应。
不要混用旧 learned-Perceiver Future-anticollapse 的成功率作为唯一同设置对照。
新配置也不附带 Wan-init/RoPE 改动，避免引入第二个实验因素。

## 2. 共用数学形式

设 native action query 为 Q，所有可见 keys 的 logits 为 Z；原生联合权重为 W。
S 仅表示 **当前 spatial**，不包含 future tokens：

```text
W      = masked_softmax(Z_over_all_keys)
m_s    = sum(W[..., current_S])
p_s    = masked_softmax(Z[..., current_S])

new_output = native_output + m_s * (p_new - p_s) @ V_current_S
```

这不是另外开一条有独立 gate 的 raw-Ω residual。
加减形式只是实现“替换原生 spatial 条件分布”的等价操作：
V/A 权重不动，current-S 的权重和仍为 m_s，future 可见性不动。
数值上 native attention 使用原有 SDPA，新差值用 fp32 计算后转回输出 dtype，存在通常的浮点舍入误差。

**它不保证 spatial mass 大，也不强制 spatial 有用**：若原生 m_s 很小，新读法依然会被限制。
这是刻意控制变量；要结合每层 mass、effective spatial contribution 和成功率判断，而不是只看 correction。

## 3. A：Soft Video Prior

```text
p_v = softmax(Q_A @ K_current_head_video.T / sqrt(d))
p_v_smooth = 0.95 * p_v + 0.05 / 80
alpha[layer, head] = tanh(raw_alpha[layer, head])
p_new = softmax(Z_AS + alpha * log(p_v_smooth))
```

- 保留 Z_AS，即 spatial 自己的内容打分；不直接复制 video 的最终权重。
- alpha 每层每头一个，初值为 0，默认范围 `(-1,1)`。
  **这是有符号系数**：正值偏向 video，负值允许抑制 video 偏好的位置；不是非负强制 teacher gate。
  若后续需要“只允许正向先验”，应另外设计初始化/参数化消融，不偷偷改变本版语义。
- 默认 `sr_detach_video_prior=true`：仅切断 prior 这条旁路对 video logits 的梯度。
  原生 attention、原生 mass 以及共享主干的正常梯度仍保留，**不是冻结 video expert**。
- current video 复合网格为 12×10，顶部完整宽度 8×10 对应 head，底部 wrist 不作为 Ω 先验。
  GridPool 输出也是行优先 8×10；这是归一化图像平面上的粗网格对应，
  **不等于 Wan 和 Ω 编码器感受野严格相同，也没有解决所有局部位置偏差**。
- 无可见 head key 时使用均匀先验，不凭空制造偏好。无可见 S 时 correction 为零。
- 默认 5 层 × 24 头，仅新增 **120 个参数**。

主要风险：video 看错时仍可能带偏；alpha 也可能回到零，说明本实验并未学到有用的先验。
平滑与零初始化只用于提高可训练性，不是性能保证。

## 4. B：Spatial-specific Query

```text
delta_Q = W_up * SiLU(W_down * Q_A)
Q_AS = Q_A + delta_Q
p_new = softmax(Q_AS @ K_S.T / sqrt(d))
```

- 使用 **native post-normalization / post-RoPE 的 action Q** 作为 adapter 输入，
  不是 action hidden，也不是复制 video feature。
- 每个启用层一个 adapter，各头共享该层 adapter；`128 → 16 → 128`，无 bias。
- W_up 全零初始化；W_down 普通初始化。初始 delta_Q=0，首先 W_up 获得梯度，随后 W_down 学习。
- 原生 Q_A 继续用于 video/action logits；专用 query 只改变 current-S 条件分布。
- 不监督 K_S≈K_V、不使用 video attention teacher、不增加辅助 loss。
- 默认 5 层新增 **20,480 个参数**。

主要风险：若瓶颈在 spatial key/value 表示质量而非 query 匹配，adapter 的收益可能有限。
此版避免先验位置对应误差，但仍保留原生 modality mass 的限制。

## 5. Loss 与初始化

两版完全继承 GridPool future-anti 的 loss 实现：

| 配置 | 值 |
|---|---:|
| `lambda_video` | 1.0 |
| `lambda_action` | 1.0 |
| `lambda_spatial_future` | 1.0 |
| 当前 spatial `lambda_spatial_diversity` / `lambda_spatial_variance` | 0.1 / 0.05 |
| future `lambda_spatial_future_diversity` / `lambda_spatial_future_variance` | 0.1 / 0.05 |
| 当前 / future `variance_target` | 1.0 / 1.0 |
| `detach_spatial_future_gt` | true |
| `use_spatial_future_cosine` | false |

future anti 作用于预测的 clean feature：`clean_hat = noisy.detach() - sigma * predicted_velocity`，
不是对 flow velocity 直接施加 clean-feature diversity。没有新增 entropy、top-k、KL 等训练 loss。

固定同一组 backbone / ActionDiT 初始化、数据、batch、epoch、seed，与匹配基线对比。
新参数初始化保持相同 baseline 权重下的函数一致；从零训练的独立随机过程不等于两次训练轨迹完全相同。

## 6. 完整训练命令

先激活环境：

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM
```

### A：soft video prior

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_soft_video_prior \
  data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  'model.sr_layers=[6,7,8,11,12]' \
  model.loss.lambda_spatial_future_diversity=0.1 \
  model.loss.lambda_spatial_future_variance=0.05 \
  wandb.mode=offline \
  > fastwam_spatial_future_anti_soft_video_prior_mix5.log 2>&1
```

### B：spatial query adapter

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_spatial_query \
  data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  'model.sr_layers=[6,7,8,11,12]' \
  model.sr_query_rank=16 \
  model.loss.lambda_spatial_future_diversity=0.1 \
  model.loss.lambda_spatial_future_variance=0.05 \
  wandb.mode=offline \
  > fastwam_spatial_future_anti_spatial_query_mix5.log 2>&1
```

也可使用薄封装 `bash scripts/train_spatial_readout.sh soft_video_prior 8 ...` 或
`bash scripts/train_spatial_readout.sh spatial_query 8 ...`，后面透传相同 overrides。
不要同时启动两条各占满 8 卡的命令；若明确分开两组 GPU，需另外设置不同 `MASTER_PORT`。
日志名固定，重复运行时请换新日志名，避免覆盖自己的旧日志。

训练默认：seed=42、batch=4/GPU、accum=1、lr=1e-4、5 epochs、resume=null。
checkpoint 由既有训练脚本写入独立 task/run 目录；本实现未执行这些训练命令。

## 7. 评测命令：同一个固定 checkpoint

把下面 `.pt` 路径替换成实际训练产物。脚本只评测指定的一个 checkpoint，
默认五任务 × clean/randomized × 每组 100 episodes，seed=42、10 denoise steps、replan=24、unseen、bf16。

```bash
bash scripts/eval_spatial_readout.sh soft_video_prior \
  /path/to/soft_video_prior/checkpoints/step_118005.pt 0 sr_soft_prior_step118005

bash scripts/eval_spatial_readout.sh spatial_query \
  /path/to/spatial_query/checkpoints/step_118005.pt 0 sr_spatial_query_step118005

# 如需补同设置原生对照，必须用 GridPool + future anti 的对应 checkpoint。
bash scripts/eval_spatial_readout.sh baseline \
  /path/to/grid_pool_future_anti/checkpoints/step_118005.pt 0 sr_native_step118005
```

上面的 step 只作文件名示例，三组应使用预先选定的相同训练预算；**不搜索多个 step**。
五任务：`hanging_mug`、`move_stapler_pad`、`open_microwave`、`place_can_basket`、`turn_switch`。
任务串行执行，GPU ID 指服务器可用的实际编号。统计文件从 checkpoint 上级目录解析。

先打印命令而不运行：

```bash
READOUT_EVAL_DRY_RUN=1 bash scripts/eval_spatial_readout.sh soft_video_prior \
  /path/to/existing/checkpoint.pt 0 sr_soft_prior_dryrun
```

若要先做真实环境启动 smoke（不作为正式成功率）：

```bash
READOUT_EVAL_TASKS=open_microwave bash scripts/eval_spatial_readout.sh soft_video_prior \
  /path/to/existing/checkpoint.pt 0 sr_soft_prior_smoke \
  EVALUATION.eval_num_episodes=2
```

训练时若改过 `sr_layers`/rank/prior 设置，评测也要传完全相同的 `model.*` override；
否则签名校验会主动报错，而不是静默执行另一种 attention。
正式结果通过既有 NAS staging 写入 `/mnt/data/oss/data/evaluate_results/robotwin/<tag>/<timestamp>/`。
脚本不改变历史结果；每次运行使用时间戳+进程号区分目录。

## 8. 怎么判断实验有没有价值

优先看成功率总量与逐任务 clean/randomized，不用 attention 尖锐程度替代成功率。
两版和原生对照采用相同任务/seed/episode 预算，保存逐 episode 结果以便做配对分析。

- A 超过原生：说明保留 spatial 内容判断时，软位置先验可能比硬复制合适；
  还需和历史 as_copy 做相同设置比较，不能自动推出这个因果结论。
- B 超过原生：支持“action 的读取投影有优化空间”，不是证明 spatial representation 完全没问题。
- A 有效、B 无效：优先追查空间定位/先验收益；B 有效、A 无效：优先追查 query 匹配与 video 先验偏差。
- 都无效：检查 native spatial mass、spatial values 和各层贡献；不要继续仅凭 heatmap 选择更尖锐的 attention。

每个启用层都有 `metric_sr_l{layer}_*`：

| 后缀 | 含义 |
|---|---|
| `spatial_mass` | 原生 action→current-S 总权重，保留不变 |
| `head_video_mass` | 原生 action→当前 head-video 总权重 |
| `native/effective_entropy` | spatial 内部归一化分布熵（自然对数） |
| `native/effective_top1_mass`、`top5_mass` | spatial 内部 top1/top5 占比 |
| `native/effective_spatial_rms` | 对当前 S values 加权后、output projection 前的贡献 RMS |
| `native_video_rms`、`native_action_rms` | 原生 video / action-self 两部分的加权贡献 RMS |
| `correction_rms` | 真正加到 mixed-attention 输出上的差值 RMS |
| `base_action_rms`、`correction_relative_rms` | 原生 action attention 输出 RMS 及相对差值 |
| `alpha_mean/variance` | A：该层各头有符号先验强度 |
| `delta_query_rms` | B：该层 query 变化幅度 |

**correction≈0 不等于 spatial 没有使用**：这里 correction 是“新旧 spatial 读法之差”，
native spatial 分支始终存在。应该同时看 `effective_spatial_rms` 和 `spatial_mass`。
这些 RMS 都在原生 expert output projection / AdaLN residual gate 之前，不能直接当成最终 action 增量。

## 9. 代码、状态与 checkpoint

- 核心：`src/fastwam/models/wan22/yrc_spatial_readout.py`
- 模型生命周期：`yrc_fastwam_spatial_readout_base.py`
- 两个独立模型：`yrc_fastwam_spatial_soft_video_prior.py`、`yrc_fastwam_spatial_query.py`
- 独立 factories：`yrc_spatial_readout_factories.py`，不修改旧 runtime registry。
- 模型/task 配置：`*spatial_future_anti_soft_video_prior.yaml`、`*spatial_future_anti_spatial_query.yaml`
- 测试：`tests/test_spatial_readout.py`

joint forward 和 cached action 共用同一 readout 实现，V/S prefill 不改。
当前 observation 的 prior 每个 action denoise step 重新计算，不持久缓存图像相关 map。
training step/replan 重置 layout 和 metrics；`infer_action` 的 finally 清除 layout，避免跨 episode 残留。
通用 recorder 权重字段更新为 effective attention，另保留原生 action 权重和 conditional maps。

同 variant checkpoint 校验 mode、层、网格、prior 设置和 adapter rank，并严格加载所有参数。
支持原生 GridPool 权重 warm-start，只允许缺失新增 `sr_*` 参数；重置新分支为零输出，跳过旧 optimizer。
不支持把 learned Perceiver 权重静默丢弃后当作同设置恢复。
主命令从原有预训练组件初始化，不使用 warm-start；**不要把原生训练目录传给 `resume` 当作精确续训**。

## 10. 本次验证记录

2026-10-23，以下 **68 项测试全部通过**：

- `tests/test_spatial_readout.py`：31 项，覆盖 zero-init、joint/cached/repeated denoise、
  去掉 future S 后的推理、全视频训练与首帧推理、mass/mask/recorder、head-only prior、
  backward/gradient checkpointing、CPU BF16 autocast、state reset、checkpoint、
  train/eval Hydra compose、factory 参数传递和 eval 命令 dry-run。
- `tests/test_video_spatial_position.py`：23 项旧机制回归。
- `tests/test_future_grid_pool_future_anti.py` 和 `tests/test_action_spatial_attn_copy.py`：14 项旧机制回归。
- 新 Python 文件 `py_compile`、两个 shell 的 `bash -n`、`git diff --check` 通过。
- 实际项目 `fastwam-vggt-omega` 解释器 import 通过。

训练环境没有 pytest。本次仅在测试进程的 `sys.path` 末尾追加已有
`fastwam-eval-robotwin-fix-clone-vggt-omega/lib/python3.10/site-packages`，
借用 pytest 及其依赖，并关闭 pytest plugin autoload；未安装包、未持久修改训练环境。

可复现测试命令：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
/mnt/data/nas/yangrc/miniconda/envs/fastwam-vggt-omega/bin/python -c '
import sys
sys.path.append("/mnt/data/nas/yangrc/miniconda/envs/fastwam-eval-robotwin-fix-clone-vggt-omega/lib/python3.10/site-packages")
import pytest
sys.exit(pytest.main([
    "tests/test_spatial_readout.py",
    "tests/test_video_spatial_position.py",
    "tests/test_future_grid_pool_future_anti.py",
    "tests/test_action_spatial_attn_copy.py", "-q"
]))'
```

CPU 小张量与配置测试不能替代真实 8 卡训练、CUDA fused attention 和 RoboTwin 环境 smoke；
本次没有启动这些任务，也未提交 Git commit。既有 dirty files 未修改。
新增文件副本保存于 `/mnt/data/nas/yangrc/backups/FastWAM_anti_undo_spatial_readout_vDgoPU9p/`。
