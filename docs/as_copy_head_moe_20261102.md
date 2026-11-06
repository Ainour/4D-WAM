# Preserve-mass + attention-head MoE

本版本把现有 attention heads 当作专家，按 action token 路由完整 head 输出。它与之前的 attention 分布混合提案是不同结构；该提案的小张量结果不作为本版本的验证。

## 结构和范围

- 沿用原 30 层、24 heads、每 head 128 维的 MoT，以及 GridPool80、future prediction 和原始 anti-collapse 配方。
- 每层每个 head 先完成原来的 preserve-mass action 读取。Video/Spatial/Action 的模态模块及其 Q/K/V/O 都来自原结构，不复制三套大模型。
- Router 输入为该层当前 action 的完整 rotary Q，形状 `[B,A,3072]`。无参数 LayerNorm 后，Linear 输出24个 head logits。
- 前6个 heads 是固定的 shared heads，始终选择。余下18个按每个 action token 的 logits 选择 top-12，共18个 active heads。
- 在这18个 heads 上 softmax，再乘总 head 数24，得到 gains。未选 head 的 gain 精确为0。归一化的是 gains 总和，不保证输出范数或模态总贡献恒定。
- 在拼接 head outputs 后、action 的输出投影 `O` 前按 head 乘 gain。等价于对各 head 输出分别乘对应的 `O` 列块并加权求和；`O` 的 bias 只加一次。
- 同一个head中的video、spatial和action-self读取项一起受gain缩放；本版验证完整head选择的作用。
- 只路由 action query 行。Video/spatial prefill 不路由。每个 denoise step 根据当前 Q 重算选择，不缓存上一轮路由，不使用 future spatial 特征。

```text
g_h = H * softmax(logits restricted to shared heads ∪ top-k routed heads)_h
out_A = concat_h(g_h * preserve_mass_attention_head_h) @ W_O + b_O
```

head 内：`sum(P_AS_before_gate)=native_spatial_mass`。
head 门控后：`sum(P_AS_after_gate)=g_h*native_spatial_mass`。
所以本版本不能宣称门控后的 spatial 总贡献保持不变。

第一版调用成熟的 dense attention kernel 计算全部heads，然后执行稀疏输出选择。未选 heads 不进入该 action token 的输出，但其 attention 计算没有省去；这是效果实验，不承诺训练或推理加速。它也不是对 MoH 论文全部细节的复现。

## 参数与训练

配置：`configs/model/fastwam_yrc_as_copy_head_moe.yaml`。

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `as_head_shared` | 6 | 始终选择的前N个heads，范围1至H−1 |
| `as_head_top_k` | 12 | 从余下heads中选择的数量，范围1至H−N |
| `as_head_temperature` | 1.0 | Router logits 的除数，必须正且有限 |
| `as_head_init_std` | 0.01 | 权重初始化标准差为此值除以sqrt(Q宽度)，bias为0 |
| `as_head_balance_weight` | 0.01 | head负载均衡loss系数，0关闭 |
| `as_head_init_checkpoint` | null | 可选原all-layer preserve-mass权重热启路径 |

Router 用小随机权重打破稀疏top-k同分；新增参数约221万（30×24×3073）。默认初始化立即使用稀疏heads，会改变原模型函数。热启表示继承已有权重，不能解释为初始动作完全一致。

负载均衡只作用于可路由heads：令R为其数量，f为本地batch/action维上选择频率除以k，p为全部R个logits的softmax均值，则 `L_balance=R*sum(f.detach()*p)`，各层取均值。均匀使用时该值为1；这不是额外的任务正确性监督。梯度经p进入router和action Q，不通过离散top-k索引；未选heads可以经这个loss获得router梯度。这里使用每个rank的本地统计，没有全局all-reduce负载分配。

原task losses保留，返回的训练loss额外加上 `as_head_balance_weight*L_balance`。建议同时评估系数为0的对照，不能把收益自动归因于top-k。

## 启动

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

# 新变体完整训练，独立task及输出目录。
bash scripts/train_as_copy_head_moe.sh 8 42

# 只展开命令，不启动训练。
AS_HEAD_MOE_DRY_RUN=1 bash scripts/train_as_copy_head_moe.sh 8 42

# 可选：从已确认的preserve-mass run继承权重，再开始新的训练进度。
bash scripts/train_as_copy_head_moe.sh 8 42 \
  model.as_head_init_checkpoint=/path/to/preserve_run/checkpoints/weights/step_118005.pt

# 全head路由对照；init_std=0时初始化gain=1。
bash scripts/train_as_copy_head_moe.sh 8 42 \
  model.as_head_top_k=18 model.as_head_init_std=0 \
  model.as_head_balance_weight=0
```

全head对照训练后仍可学习head权重。若要无router的继续训练对照，应使用原preserve-mass task，并匹配热启权重、数据、更新步数、lr及seed。

默认继承原训练预算，脚本本身不会自动寻找或挑选最佳checkpoint。这里的命令不表示已经启动训练。

## Checkpoint 与状态生命周期

新增独立模型和factory，不改变旧模型构造入口。Router 挂在 `model.mot.as_refiners` 下，`model.dit` 与 `mot` 是同一个模块，原optimizer包含新参数。

- 同variant checkpoint严格加载全部模块和签名。shared/top-k/temperature/init/loss配置与保存签名不一致会报错。`resume=<pt>`沿用原trainer的权重加载语义；完整训练状态恢复仍用原state目录机制。
- Preserve-mass热启通过独立参数执行，必须存在原run根目录的`config.yaml`，验证原target、all-layer范围、scale=1以及全部grid。新router重置，新optimizer/step；不加载旧optimizer。
- 其他alpha/rescore/transport variant的checkpoint不能作为preserve-mass热启源。
- 训练step入口、infer入口清空layout和记录状态。推理结束包括异常退出清理layout/recorder/spatial读出；下次replan重新构建。没有跨episode recurrent state。
- 稀疏路由归一化与softmax使用fp32，应用gain时转换回attention输出dtype。默认bf16可训练。

## Mask 与边界

使用现有refinement框架的可见性规则：只把共享head视野映射到current spatial，遮挡位置保持0；head source为空或极小时退回native spatial分布；spatial不可见时该贡献为0。此边界回退比原middle-copy的分母clamp明确，因此只有正常非退化布局下的全heads/零logits对照应与原preserve-mass等价。

## 诊断

训练指标 `metric_as_copy_head_moe/.../layer_XX` 包含gate均值/标准差、选择数量、gate entropy、可路由head使用率范围、router造成的读出变化和spatial输出贡献。继承的 `spatial_*` attention指标描述head门控前的preserve-mass；`head_routed_spatial_rms`和输出投影后的spatial RMS描述门控后贡献。

Attention record及legacy/v2数字dump保存：

- `head_moe_gains`、`head_moe_selected`：`[B,H,A,1]`，即使画单head图也保留所有heads；
- `head_moe_preserve_attention`：`[B,H,A,K]`，head门控前条件权重；
- `head_moe_readout_rms`、`head_moe_routed_rms`：各head门控前后RMS；
- 公共`attn_weights`/action-to-key字段：真正应用head gain后的权重；
- `attention_semantics=head_moe_gate_scaled_weights_rows_sum_to_gain`：单head行和为gain，不能按softmax概率解释。

旧模型没有这些字段时，两个exporter的行为不变。热力图形状、entropy或router选择差异都不能单独证明控制收益。

评测使用原YRC入口，task改为 `robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_head_moe`，checkpoint使用本variant的权重，使用独立ckpt_tag。成功率仍需完整五任务、clean/randomized及相同评测seed，并遵守NAS暂存→OSS落盘约定。

## 验证范围

`tests/test_as_copy_head_moe.py` 覆盖独立attention和投影oracle、真实MoT joint/cache、重复replan、future排除、mask边界、checkpointed backward、bf16、模型loss接线、checkpoint与optimizer round-trip、warm-start校验、Hydra train/eval compose、launcher及数字dump。

2026-11-02 CPU回归：新variant、原preserve-mass、attention projection三组共37项通过。修正了旧projection测试手工构造MoT时漏设`_attention_intervention=None`的夹具问题。项目环境补装pytest和matplotlib后运行：

```bash
PYTHONPATH=src:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg \
  python -m pytest -q tests/test_as_copy_head_moe.py \
  tests/test_as_copy_grid_all_preserve_mass.py tests/test_attention_projection_v2.py
```

Python编译、shell语法、Hydra train/eval compose、训练命令dry-run和diff whitespace检查均通过。

本会话环境的`nvidia-smi`无法连接NVIDIA驱动，未执行完整GPU训练或RoboTwin评测。CPU测试用于验证接线与数值性质，不能证明成功率提高。
