# Full-feature dynamic α：实现与训练

日期：2026-10-25。独立 task：`robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha`。

## 实现范围

基于 all-layer Preserve-mass，使用完整通道维度的 action/video/spatial 特征预测 α，没有各模态独立的低维预投影。表示编码和 loss 沿用原配方；现有固定 α、分层常数 α 和旧实验模块均未修改。

这里“不压缩”指 gate 输入：不把每种特征先映射到64维。原有 Ω→8×10 GridPool 表示保持不变，也没有切换成 raw-Ω 实验。

## 每层计算

1. 计算原生 MoT joint attention，取 action→第一帧 head-video 和 action→current-spatial。
2. 归一化成各模态内部的位置分布 `p_H`、`p_S`。
3. 构造完整注意力宽度 `D = num_heads × head_dim` 的四组 `[B,A,D]` 特征：

| gate 输入 | 定义 |
| --- | --- |
| action | 当前层已做 RoPE 的 action query，保持原通道维度 |
| video | `p_H @ V_head`，按 head 汇聚后拼接通道，不平均 heads |
| native spatial | `p_S @ V_S`，按 head 汇聚后拼接通道 |
| guided spatial | `p_copy @ V_S`，按 head 汇聚后拼接通道 |

`p_copy` 来自 head-video 的80格位置分布，并排除原 spatial mask 不可见的位置。head 对应video 12×10网格顶部8×10，和 current spatial 80格沿用原来的位置映射。只取当前帧；不使用 wrist value、future video 或 future spatial 作为 gate 输入。

这不是 raw encoder feature：使用的是当前层 Q/V 投影后的完整 attention feature，没有新增的各模态预压缩。head和spatial分布归一化，不把不同 attention mass 直接带入候选内容比较。

4. 对四组特征分别做 LayerNorm，两种 spatial 共享同一个 LayerNorm。拼接完整特征后计算：

```text
x = concat(LN_A(f_A), LN_V(f_V), LN_S(f_S_native), LN_S(f_S_copy))
logit = Linear(128→1)(SiLU(Linear(4D→128)(x)))
α = 0.05 + 0.90 × sigmoid(logit)
```

128是拼接后的 MLP 隐藏宽度，不是各模态的预投影维度。第一层线性层直接观察全部4D输入。若D=2048，每层gate约106万参数，30层约3183万参数；实际D和新增参数数会在启动日志中打印。

每层有独立gate；输出 `[B,1,A,1]`，同一action token的所有heads共享α。不同样本、action token、层、去噪调用可产生不同α。没有任务ID输入，也没有新增独立的时间embedding；去噪阶段信息通过原模型已有的时间条件特征进入gate。

5. 保持当前spatial总质量并替换其读取分布：

```text
m_S = sum(P_S)
P_effective = m_S × [(1−α) × p_S + α × p_copy]
output = base_attention_output + (P_effective − P_S) @ V_S
```

video/action原有读取项保留。实际spatial读取的value仍是原完整维度的 `V_S`，不经过gate的128维隐藏层。head没有可用位置时退回原生spatial分布；被mask的spatial位置不会被恢复为可读。

## 初始化、梯度与限制

- α初始值为0.9。输出层weight初始化为0，bias按有界sigmoid反解，因此开始时不随输入变化。fp32小tensor测试检查它与固定α=0.9的输出一致；bf16存在正常舍入误差。
- 输出层第一步即可获得梯度；其weight离开0后，前面的MLP和LayerNorm开始收到输入相关梯度。测试覆盖了连续两次更新。
- 默认 `as_dynamic_alpha_detach_inputs=true`：只detach送给gate的特征副本，先detach再汇聚以减少无用计算图。gate权重仍由action预测损失训练；正常attention的Q/K/V与spatial value仍有梯度。
- 可单独用 `model.as_dynamic_alpha_detach_inputs=false` 做消融，但应保存为另一个实验。
- 不新增gate监督或entropy正则。保持原Preserve-mass的future spatial预测loss与current anti-collapse；没有额外打开predicted-clean future anti loss。
- α限制在[0.05,0.95]只保证两种读取的混合系数不归零，不保证spatial整体一定有用。原生spatial mass、value或后续投影仍可能变小，sigmoid仍可能趋于饱和。

## 训练命令

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha \
  seed=43 \
  data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  model.as_dynamic_alpha_hidden_dim=128 \
  model.as_dynamic_alpha_init=0.9 \
  model.as_dynamic_alpha_min=0.05 \
  model.as_dynamic_alpha_detach_inputs=true \
  wandb.mode=offline \
  > fastwam_preserve_dynamic_alpha_full_seed43.log 2>&1
```

采用完整训练，与同seed的固定α和分层常数α比较。不要给此新结构传旧Preserve-mass或分层α的 `resume`：当前仅支持动态gate同结构精确权重加载，没有启用跨结构warm-start。所有gate参数和配置签名在 `mot.state_dict()` 中保存，属于原trainer的 `model.dit.parameters()`，不需要改optimizer。

原trainer的 `resume=<weights.pt>` 是仅加载权重；`resume=<完整state目录>` 才恢复训练进度和优化器。恢复时需保持gate维度、α边界、初始化签名、detach设置一致，错误配置会报错，不会静默丢弃gate。

## 评测接线

原YRC policy可直接使用新task，不需要改deploy代码。旧 `eval_preserve_alpha.py` 仅认识此前几种模式，本版使用原single入口。以下为训练后填写新checkpoint路径的示例，固定同一训练终点，不扫不同step：

```bash
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
python experiments/robotwin/eval_robotwin_single_yrc.py \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha \
  ckpt=/path/to/new_run/checkpoints/weights/step_118005.pt \
  gpu_id=0 seed=42 mixed_precision=bf16 \
  EVALUATION.task_name=open_microwave \
  EVALUATION.task_config=demo_clean \
  EVALUATION.policy_name=fastwam_policy_yrc \
  EVALUATION.instruction_type=unseen \
  EVALUATION.eval_num_episodes=100 \
  EVALUATION.num_inference_steps=10 \
  EVALUATION.replan_steps=24 \
  EVALUATION.output_dir=./diag_out/dynamic_alpha_formal/run_unique_001 \
  +EVALUATION.ckpt_tag=dynamic_alpha_seed43 \
  +EVALUATION.results_root=/mnt/data/oss/data/evaluate_results/robotwin \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt
```

normalization statistics由single入口从checkpoint上级目录查找。正式比较需五任务各clean/randomized；上面仅示例单任务clean。每次新run使用独立输出标识，避免覆盖；single入口按原有NAS暂存→OSS镜像流程落盘。

## 监测与可视化

每层记录 `metric_as_dynamic_alpha/<name>/layer_00` 至 `layer_29`：

- α mean/std/min/max与sigmoid slope，检查动态差异与饱和。
- spatial/head mass与替换前后mass error。
- native/guided分量RMS、混合spatial输出相对base的RMS、相对原生读取的改变量RMS。
- 实际effective spatial条件分布的entropy和top10 mass。

RMS统计位置在attention的value汇聚处，不包含后续输出投影和action decoder，不能直接当作最终动作的因果贡献。改变量小也不等于整个spatial读取小。

通用attention recorder中的 `attn_weights`/`attn_weights_avg` 已替换为实际生效的权重，热力图显示混合后的spatial。内存record另外含 `[B,1,A,1]` 的 `as_dynamic_alpha`、native/guided/effective spatial；现有通用导出器不保证把这些额外字段全部保存到NPZ。训练指标覆盖所有层，推理内存指标是最近一次调用，不等同于整条轨迹时间序列。

gate不缓存图像或action特征，每次调用重新计算；prefill不运行gate，action-only阶段运行。模型在训练step和infer开始清理layout/metrics，infer结束清理layout和attention buffer，避免replan/episode残留。

## 实现文件与验证

- `src/fastwam/models/wan22/yrc_action_spatial_dynamic_alpha.py`：gate、MoT动态混合、指标和recorder。
- `src/fastwam/models/wan22/yrc_fastwam_as_copy_dynamic_alpha.py`：独立factory和模型接线。
- `configs/model/fastwam_yrc_as_copy_dynamic_alpha.yaml`、对应task：完整默认配置。
- `tests/test_as_copy_dynamic_alpha.py`：完整输入、候选依赖、mask、梯度、缓存、checkpoint和Hydra测试。

测试包含真实小型MoT的多层joint/cache/replan、完整video训练对比当前帧缓存、去除future spatial、head-only输入范围、bf16与梯度checkpoint。尚未启动完整模型GPU训练或机器人rollout；训练资源开销和成功率须由实际运行确认。

验证结果：25项新测试和18项原分层α/Preserve-mass回归测试通过；新checkpoint测试修正越界测试参数后单独重跑通过。训练环境真实import、Python编译、文档训练/评测命令的Hydra compose、git whitespace检查通过。测试使用现有eval conda环境的pytest，未安装或修改训练环境依赖。
