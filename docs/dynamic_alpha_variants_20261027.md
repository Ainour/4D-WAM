# 动态 α 的三个独立消融

日期：2026-10-27。实现完成后可分别启动训练；这里没有新的成功率结果。

## 对照与区别

共同对照是已有 `as_copy_dynamic_alpha`，不是将三项改动叠成一个模型。三版都保留：全30层、完整通道的四组gate输入、MLP隐藏层128、初始α=0.9、α范围0.05～0.95、默认只detach gate输入副本、原GridPool80格表示和原Preserve-mass loss。

| 启动模式 | task后缀 | 唯一主要变化 | α粒度 |
| --- | --- | --- | --- |
| `headwise` | `as_copy_alpha_headwise` | 输出层从1个α改成H个α | sample/layer/head/action token |
| `aware` | `as_copy_alpha_aware` | 原完整特征之外，增加两种位置分布和两种候选幅度 | sample/layer/action token，heads共享 |
| `bounded` | `as_copy_alpha_bounded` | 显式静态偏好 + 有界动态logit修正 | sample/layer/action token，heads共享 |

不新增各模态预压缩、不复制video value、不修改video/action读取项，不额外改变loss。future spatial预测与current anti-collapse沿用原配方，没有额外开启predicted-clean future anti loss。

## 1. Headwise

四组完整特征仍然是当前action query、head-video条件读出、native spatial条件读出、guided spatial条件读出。拼接各head通道后进入同一个MLP，但最后输出H个值：

```text
完整4D特征 → Linear(4D,128) → SiLU → Linear(128,H)
α_h = 0.05 + 0.90 × sigmoid(logit_h)
```

每个head单独计算：

```text
P_effective_h = (1−α_h) × P_S_h + α_h × m_S_h × p_copy_h
```

保持每个head原有spatial总质量。各head输出层weight为0，bias均对应α=0.9，初始化时不破坏与原动态gate的可比性。第一层输入没有缩小，也没有改成对heads求均值。

## 2. Attention-aware

依旧输出一个跨heads共享的α。除完整4D内容特征外，追加：

```text
p_native[B,H,A,80]
p_copy[B,H,A,80]
log1p(RMS(native_read))[B,H,A]
log1p(RMS(copied_read))[B,H,A]
```

两张图完整保留全部80格，沿head-major、二维网格row-major顺序展开，不插值、不单独投影、不做位置压缩。新增输入维度为 `2×H×80 + 2×H`。MLP输入总维度是 `4D + 2H×80 + 2H`。

`p_copy`是实际用于spatial读取的分布：head-video映射后排除被spatial mask遮挡的位置，并重新归一化；无可用head位置时退回native。常规全可见设置下，它就是归一化的80格head-video分布。这样gate看到的候选与实际读取一致。

RMS来自α混合之前、LayerNorm之前的**条件读取结果**，逐head计算，不含spatial总mass；log1p压缩数值范围，不改变特征通道数。没有对这些位置图再做LayerNorm，避免抹掉概率分布语义。候选为零时，RMS使用1e-12的平方幅度下限避免梯度奇异。

不把“更尖”写成选择规则，不提供哪个候选正确的标签；全部由原action预测目标训练gate。额外信息能否被有效使用，仍需要实验验证。

## 3. Bounded correction

保持原完整4D输入和跨heads共享α。每层有一个可学习静态参数 `b_l`，动态MLP给出 `g_l(x)`：

```text
delta = c × tanh(g_l(x))
logit = b_l + delta
α = 0.05 + 0.90 × sigmoid(logit)
```

默认 `c=1.0`，对应配置 `model.as_dynamic_alpha_max_delta=1.0`。c的单位是**logit**，不是α的绝对变化幅度。

- b初始化到静态α=0.9，之后可训练。
- 动态输出层weight初始化为0，因此delta初始为0。
- 动态输出层不再有独立bias，显式b承担静态偏置；隐藏层仍有bias，因此静态与动态的分解不具有唯一性，日志应谨慎解读。
- 固定当前b时，logit始终位于[b−c,b+c]；这限制动态变化，但不限制静态b长期漂移。
- 此版刻意不叠加逐headα或位置图输入，以单独检验“限制动态修正幅度”的作用。

三个版本都不能保证spatial最终贡献不退化。α系数有下界，不意味着spatial mass/value/后续投影一定足够大。bounded中的b、sigmoid和tanh也仍可能饱和。

## 训练命令

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM
```

下面每条是独立的8卡训练作业，按GPU资源分别启动：

```bash
# 逐head α
bash scripts/train_dynamic_alpha_variants.sh headwise 8 43 \
  > fastwam_alpha_headwise_seed43.log 2>&1

# 位置分布 + 读取幅度证据
bash scripts/train_dynamic_alpha_variants.sh aware 8 43 \
  > fastwam_alpha_aware_seed43.log 2>&1

# 分层静态偏好 + 有界动态修正
bash scripts/train_dynamic_alpha_variants.sh bounded 8 43 \
  > fastwam_alpha_bounded_seed43.log 2>&1
```

脚本自动填入：`data=robotwin_select_yrc`、train/val的robotwin_test text cache、原Ω预训练路径和 `wandb.mode=offline`。沿用8卡、每卡batch4、5epochs、lr1e-4配方，默认训练seed43，与前面的固定/分层/动态α实验一致。原训练脚本按task和时间生成新输出目录。

查看展开命令而不启动：

```bash
DYNAMIC_ALPHA_DRY_RUN=1 bash scripts/train_dynamic_alpha_variants.sh headwise 8 43
```

透传参数示例：

```bash
bash scripts/train_dynamic_alpha_variants.sh bounded 8 43 \
  model.as_dynamic_alpha_max_delta=0.5 \
  > fastwam_alpha_bounded_delta05_seed43.log 2>&1
```

如果要直接使用原训练入口，以headwise为例：

```bash
bash scripts/train_zero1_yrc.sh 8 \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_alpha_headwise \
  seed=43 \
  data=robotwin_select_yrc \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_alpha_headwise_seed43.log 2>&1
```

另外两版将task尾部替换为 `as_copy_alpha_aware` 或 `as_copy_alpha_bounded`，使用各自日志文件。

## 推理与checkpoint

通过继承复用原动态α的joint/cached attention、mask和实际effective权重记录。prefill不运行gate，action-only缓存推理重新计算gate，不缓存输入特征。reset在训练step和infer入口执行，infer退出清理layout/recorder buffer。

所有gate参数归属于 `model.mot`，同时也是 `model.dit`，原optimizer会包含它们。保存checkpoint时保留所有gate参数与模式/几何/边界签名。同模式精确恢复受支持；三版之间以及旧dynamic/layer/preserve checkpoint之间不能混用。此轮不提供旧checkpoint warm-start，主对比都从原预训练组件完整训练。

`resume=<weights.pt>`仍然只是原trainer的权重加载；完整进度恢复使用同variant的state目录。hidden_dim、alpha_min、detach设置和bounded的max_delta等必须与checkpoint一致。

评测使用原 `experiments/robotwin/eval_robotwin_single_yrc.py` 或YRC policy，传入对应新task即可；旧 `eval_preserve_alpha.py` 不包含这些模式。单任务示例（路径需替换）：

```bash
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
python experiments/robotwin/eval_robotwin_single_yrc.py \
  task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_alpha_headwise \
  ckpt=/path/to/new_run/checkpoints/weights/step_118005.pt \
  gpu_id=0 seed=42 mixed_precision=bf16 \
  EVALUATION.task_name=open_microwave \
  EVALUATION.task_config=demo_clean \
  EVALUATION.policy_name=fastwam_policy_yrc \
  EVALUATION.instruction_type=unseen \
  EVALUATION.eval_num_episodes=100 \
  EVALUATION.num_inference_steps=10 \
  EVALUATION.replan_steps=24 \
  EVALUATION.output_dir=./diag_out/alpha_headwise/run_unique_001 \
  +EVALUATION.ckpt_tag=alpha_headwise_seed43 \
  +EVALUATION.results_root=/mnt/data/oss/data/evaluate_results/robotwin \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt
```

single入口自动寻找checkpoint所属run的dataset_stats；沿用NAS暂存→OSS镜像。新评测使用独立输出标识。训练改过gate设置时，评测必须传入相同设置。正式比较五任务各clean/randomized，同一训练终点，不做不同checkpoint step筛选；这里仅是单任务启动示例。

## 指标与解释

沿用原逐层指标：α均值/标准差/极值、最终sigmoid slope、spatial/head mass、两种实际读取分量RMS、混合spatial输出/base的RMS、改变量/base的RMS、mass error、entropy/top10。

新增 `metric_as_dynamic_alpha/<name>/layer_XX`：

| 指标 | 模式 | 含义 |
| --- | --- | --- |
| `head_XX_alpha_mean/std` | headwise | 每个head的α分布 |
| `candidate_gap_rms` | 三版 | 两种未乘mass、未混合的条件读取向量差异RMS |
| `candidate_gap_relative` | 三版 | 上述差异除以两种候选平方幅度和的平方根 |
| `prior_alpha` | bounded | 当前静态b单独对应的α |
| `delta_logit_mean/std/abs_max` | bounded | 当前输入产生的动态修正，abs_max不应超过c |
| `delta_slope_mean` | bounded | c×(1−tanh²(g))，检查动态修正是否饱和 |
| `alpha_minus_prior_rms` | bounded | 动态α相对静态α的变化幅度 |

候选差异很小，意味着改变α对当前读取影响有限，不能仅因α变化少就判定gate崩塌。已有 `alpha_slope` 是对最终logit的sigmoid导数，不包含bounded的tanh导数，应结合 `delta_slope_mean` 看。

recorder中的 `attn_weights` 是实际生效分布，并附带variant名称和α；headwise的α形状为[B,H,A,1]，其余为[B,1,A,1]。已有通用NPZ导出器不保证保存所有额外字段，训练日志指标也不等同于整条推理轨迹。分支RMS位于attention汇聚处，不是经过后续投影后的最终动作因果贡献。

## 文件与验证范围

- `yrc_dynamic_alpha_variants.py`：三类gate与共享MoT hook，继承现有attention实现。
- `yrc_fastwam_dynamic_alpha_variant_base.py` 与三个独立 `yrc_fastwam_as_copy_alpha_*` 模块：模型/factory。
- 三组model/task配置与 `scripts/train_dynamic_alpha_variants.sh`。
- `tests/test_dynamic_alpha_variants.py`：初始化等价、真实多层joint/cache、future omission、mask、gate证据、梯度checkpoint、bf16、精确恢复/错误模式拒绝、Hydra和启动脚本。

仅新增文件，不修改原动态α、baseline或其他旧实验。尚未启动完整GPU训练或RoboTwin rollout；当前不能声称任何一版提高了成功率。

验证结果：新变体46项测试 + 既有动态/分层/Preserve-mass回归43项，共89项通过。训练环境真实import、Python编译、shell语法、三版训练/评测Hydra compose和新增文件whitespace检查通过。测试使用现有eval conda环境中的pytest，未修改训练环境依赖。
