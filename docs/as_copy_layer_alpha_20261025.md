# Preserve-mass 复现、固定 α 扫描与分层 α

日期：2026-10-25。本文提供代码与启动命令；尚未启动新的训练或机器人评测，不能把本页当作新成功率结果。

## 1. 实验安排

| 实验 | 用途 | 是否训练 | 改动 |
| --- | --- | --- | --- |
| Preserve-mass seed43 | 检查已有收益是否可重复 | 是 | 原 task，仅换训练随机种子 |
| 原生 GridPool seed43 | 与复现使用相同种子的对照 | 是，建议配套 | 原 native GridPool task |
| 已有 Preserve-mass 的固定 α 扫描 | 检查当前 checkpoint 对复制强度的敏感性 | 否 | 推理时覆盖 `model.as_copy_scale` |
| Fixed-half seed43 | 检查训练时允许两种空间分布共同学习 | 是 | 全层固定 α=0.5 |
| Layer-alpha seed43 | 检查不同层能否学习不同的复制强度 | 是 | 30 个可学习 logit，初始 α=0.9 |

优先跑 Preserve-mass 复现和已有 checkpoint 扫描；训练资源允许时，配套 GridPool、fixed-half 和 layer-alpha。只比较统一训练终点（原配方为 `step_118005`），不做不同 step 的筛选。复现一次只能增加可信度，不能单独证明统计显著性。

训练种子 43 与已有 seed42 不同，但当前 RobotVideoDataset 继承的 train/val 划分仍使用固定 seed42，数据划分不随全局训练种子改变。默认仍是 8 卡、每卡 batch4、5 epochs、lr1e-4；改变卡数或 batch 后，不能继续默认训练预算与原实验相同。

## 2. 具体方法

对每个层、head 和 action query，原生 joint-softmax 得到 spatial 权重 `P_S`、head-video 权重 `P_H`。令：

```text
m_S = sum(P_S)
P_copy = m_S * P_H / sum(P_H)
P_effective = (1 - α) * P_S + α * P_copy
```

只取第一帧的 head-camera 区域。沿用已有 GridPool 几何：video 网格 12×10 中的 head 区域 8×10，对应 80 个 current spatial 网格 token；不复制 video feature，也不把 wrist token 当作 Ω 的对应位置。

输出通过 `base_attention_output + (P_effective - P_S) @ V_S` 实现。video/action 的读取项保持原有计算方式；这里只替换 current spatial 的条件位置分布。两种读取方式用的是同一组 spatial value。

- α=0：原生 spatial 分布。
- α=1：沿用 Preserve-mass 的 video 引导分布。
- 学习版 `α_l = sigmoid(logit_l)`，每层一个，跨任务、head、query 共享。它不是任务自适应路由。
- 初始 α=0.9，接近现有 Preserve-mass，但并非与 α=1 完全相同。
- 新版处理 head 全被遮挡时回退原生 spatial；被 mask 的 spatial 位置不会被重新启用。

**“避免崩塌”的范围：** α 是两种 spatial 位置分布的混合系数，不是关闭 spatial 输出的 residual gate；无论 α 取何值，单次读取保持原生 `m_S`。但这不能保证网络不把原生 `m_S`、spatial value 或后续输出通道学小，也不能保证 sigmoid 不饱和。因此不宣称“保证模型使用 spatial”；必须结合实际输出指标判断。α 接近 0/1 本身也不能判定为空间分支崩塌。

为单独检验 attention 改动，本轮不额外加 entropy/均匀 α 正则或新的 loss。沿用原 Preserve-mass 的 future spatial flow-matching 和 current spatial anti-collapse loss；**没有额外开启 predicted-clean spatial-future anti loss**。若要比较该 loss，应另立实验，不能混进本轮对照。

## 3. 训练命令

先执行：

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM
```

下面每条是独立的 8 卡作业，按资源分别启动：

```bash
# 1. 原 Preserve-mass 独立种子复现
bash scripts/train_preserve_alpha.sh preserve 8 43 \
  > fastwam_preserve_mass_seed43.log 2>&1

# 2. 配套原生 GridPool 对照
bash scripts/train_preserve_alpha.sh grid_control 8 43 \
  > fastwam_grid_native_seed43.log 2>&1

# 3. 全层固定 α=0.5，从训练阶段开始混合
bash scripts/train_preserve_alpha.sh fixed_half 8 43 \
  > fastwam_preserve_alpha05_seed43.log 2>&1

# 4. 每层学习 α，初始 0.9
bash scripts/train_preserve_alpha.sh layer 8 43 \
  > fastwam_preserve_layer_alpha_seed43.log 2>&1
```

脚本透传额外 Hydra 参数。例如 `... layer 8 43 model.as_alpha_init=0.8`。只检查命令而不启动：

```bash
PRESERVE_ALPHA_DRY_RUN=1 bash scripts/train_preserve_alpha.sh layer 8 43
```

Layer-alpha 对应的完整训练命令：

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_layer_alpha \
  seed=43 \
  data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  model.as_alpha_init=0.9 \
  wandb.mode=offline \
  > fastwam_preserve_layer_alpha_seed43.log 2>&1
```

输出仍由原训练脚本按 task/run 时间生成新目录。主对比使用从原始预训练组件开始的完整训练，不从已训完的 Preserve-mass 继续训练。

## 4. 现有 checkpoint 可以立即跑的 α 扫描

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

python scripts/eval_preserve_alpha.py \
  --mode sweep \
  --checkpoint /mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass/2026-10-20_13-36-50/checkpoints/weights/step_118005.pt \
  --gpu 0 \
  --tag preserve_alpha_dev \
  --seed 43 \
  --alphas 0,0.5,1 \
  > preserve_alpha_dev_seed43.log 2>&1
```

默认包含 hanging_mug、move_stapler_pad、open_microwave、place_can_basket、turn_switch；每个任务分别 clean/randomized，各 100 episodes，10 denoising steps、replan24、unseen instructions。3 个 α 合计 3,000 episodes。`--gpu` 是物理 GPU 编号，作业顺序执行，不占用其他 GPU。

可通过 `--tasks open_microwave hanging_mug` 做预诊断；不要把子集结果当五任务总均值。若需要细扫，将 `--alphas` 改为 `0,0.25,0.5,0.75,1`，其余设置不变。添加 `--dry-run` 可检查路径和全部展开命令，不加载权重、不启动评测。

这里 eval seed43 是开发集协议；选定 α 后在未用于挑 α 的 seed42 协议上确认。不同 α 用同一批 seed，报告逐任务变化，并保留 α=1 对照。不能先在 seed42 挑最佳 α，再把同一 seed42 当独立验证。

**解释边界：** 原 α=1 训练没有通过 native spatial 的位置分布直接读取 value。将这个 checkpoint 推理改成 α=0，只能检查分布切换敏感性，不能代替“原生 spatial 从头训练”的基线。固定 α=0.5 训练与推理 α=0.5 也属于不同实验。

脚本先写 `diag_out/preserve_alpha_eval/<tag>/<timestamp_uuid>/`，再镜像至 `/mnt/data/oss/data/evaluate_results/robotwin/<tag>/<timestamp_uuid>/`。每个已完成任务/域追加到 `alpha_summary.json`、`alpha_summary.csv`，含 checkpoint、seed、α、episodes、成功率；JSON 的 `complete` 区分完整和部分结果。成功率使用 0–1 单位。每次启动使用独立 UUID，避免覆盖旧结果。

## 5. 新训练结果的评测和恢复

训练后把路径替换为新 run 的 `step_118005.pt`：

```bash
python scripts/eval_preserve_alpha.py \
  --mode layer \
  --checkpoint /实际新run/checkpoints/weights/step_118005.pt \
  --gpu 0 --tag layer_alpha_seed43_formal --seed 42
```

`--mode` 根据模型选 `preserve`、`grid_control`、`fixed_half`、`layer`。脚本会检查 checkpoint 同目录的训练配置以及 normalization statistics，拒绝将旧 hard-copy checkpoint 当 Preserve-mass。学习版从训练 config 读取 α 初始化签名，再加载实际学习到的 α；不会在评测时重新初始化权重。

学习版所有 α 与几何签名随 `mot.state_dict()` 保存。`resume=<新模型完整state目录>` 才恢复完整训练进度；原 trainer 的 `resume=<新模型.pt>` 是仅加载权重。旧 Preserve-mass 不能当作学习版精确恢复。另提供 `model.as_alpha_init_checkpoint=<原Preserve-mass.pt>` 做显式 weight-only warm-start，保留新 α，使用新 optimizer/step；这属于额外训练预算实验，不加入上面的等预算比较。

## 6. 需要看的指标

新模型每层记录 `metric_as_alpha/<指标>/layer_00` 至 `layer_29`：

| 指标 | 含义与解读 |
| --- | --- |
| alpha | 该层 video 引导位置分布的混合比例 |
| alpha_slope | α(1−α)，接近 0 提示 sigmoid 饱和，不能单独证明 spatial 无用 |
| spatial_mass | 原生 current-spatial 总 attention；本次替换保持这个质量 |
| head_mass | 用于复制的 head-video attention 质量 |
| native_component_rms | `(1−α) P_S @ V_S` 的 RMS |
| guided_component_rms | `α P_copy @ V_S` 的 RMS |
| spatial_output_to_base_rms | 混合后的完整 spatial 读取输出 RMS / 原 attention 输出 RMS |
| redistribution_to_base_rms | 相对原生 spatial 读取的改变量 RMS / 原 attention 输出 RMS |
| mass_error | 替换前后 spatial 总质量最大绝对差，应接近数值精度 |
| spatial_entropy | 混合后 spatial 条件分布熵，使用自然对数 |
| spatial_top10_mass | 混合后 spatial 条件分布前 10 个 token 的质量 |

两种 component 是向量，RMS 不能直接相加；`redistribution` 小不代表 spatial 整体小。输出幅度统计在 attention 的 value 聚合处，尚未经过后续输出投影、block gate 和 action decoder，仍不是最终 action 的因果贡献。

训练日志汇总所有层，且不保留梯度图。推理中的内存指标是最近一次 denoise 的各层值；**不等同于已经导出了整条轨迹的时间序列**。如需轨迹级统计，另开 attention/branch-effect 采集，避免混入正式成功率作业。

学习版通用 attention recorder 的 `attn_weights` 已替换为实际混合后的权重，热力图不再把被替换的 native spatial 当最终结果。内存中另外保留 native、guided、effective 和 α；已有通用文件导出器不保证逐一保存这些额外字段。

## 7. 文件与验证

- `src/fastwam/models/wan22/yrc_action_spatial_layer_alpha.py`：独立 MoT 变体、混合、分层指标和 recorder。
- `src/fastwam/models/wan22/yrc_fastwam_as_copy_layer_alpha.py`：模型入口、状态生命周期、严格 checkpoint 加载和显式 warm-start。
- `configs/model/fastwam_yrc_as_copy_layer_alpha.yaml` 与两个新 task：学习 α / 固定 α=0.5。
- `scripts/train_preserve_alpha.sh`、`scripts/eval_preserve_alpha.py`：启动与检查入口。
- `tests/test_as_copy_layer_alpha.py`：权重/梯度计算、mask、完整训练与缓存推理、重规划、checkpoint、Hydra 和启动命令测试。

全部使用新增文件；原 baseline、Preserve-mass 模块和 runtime registry 未修改。本轮验证针对小 tensor、CPU bf16、配置和导入；未做完整模型 GPU 训练或 RoboTwin rollout，因此尚无新成功率结论。

已通过：新测试与原 Preserve-mass 回归测试合计 18 项；训练环境真实 import；Python 编译；shell 语法；train/sim 的 Hydra compose；真实已有 checkpoint 路径的 30 条评测命令 dry-run（含物理 GPU 3）；`git diff --check`。训练环境没有 pytest，测试使用现有的 `fastwam-eval-robotwin-fix-clone-vggt-omega` 环境执行，未更改训练环境依赖。
