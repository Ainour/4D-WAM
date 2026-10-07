# FastWAM 评估：结果、过程和机制

此实现基于 2026-10-04 仓库代码。入口是 `scripts/build_evaluation_report.py`；
报告完全离线运行，不依赖服务器、网络图表库或 GPU。

## 已生成的真实数据报告

打开 `diag_out/evaluation_current/index.html`。也可以单独使用同目录的
`success_matrix.svg`、`comparison.csv`、`episodes.csv`、`process_summary.csv`、`report.json`。

```bash
python scripts/build_evaluation_report.py \
  --manifest configs/evaluation_report_current.json \
  --out diag_out/evaluation_current
```

当前 manifest 固定到明确的结果文件，不自动混合“最新 checkpoint”或任意重跑。
其中 AntiCollapse 汇总来自 9 月 29 日的历史 CSV；其他结果来自指定评测目录。
同一方法重复 task/domain 会报错，须在 manifest 中明确选择采用哪次结果。
缺失结果保留为空，不按零分处理；缺少分母时不猜测置信区间。
`episodes_per_domain` / `episodes` 必须是该结果实际完成的数量，不能填计划数量。
当前 ComplementaryOmega 的完整 5-task/双域均值为 61.1%，AntiCollapse 为 62.0%。
Sidecar 只有 hanging_mug/clean 完成记录（55%），不能与十个单元的均值直接排名。

## 推荐评估协议

1. **任务结果**：固定 5 tasks × clean/randomized、同场景种子、同指令模式、同训练预算和推理设置。
   同时报告逐任务 SR、Wilson 区间、共同 task/domain 的宏平均差值及最差回退。
   区间反映单次训练模型的场景抽样，不涵盖训练 seed 变化；方向筛选后再补独立训练 seed。
2. **控制过程**：记录每步关节指令、两臂 EE 位置、夹爪、replan 边界；比较成功轨迹完成步数、
   两臂路径长度、关节指令一阶/二阶差分和 replan 跳变。失败和成功分开统计。
3. **机制证据**：对最新变体记录每层、每次 replan、每次去噪调用的 gate、残差/分支贡献、
   attention 熵、top-10% mass；检查 Perceiver token 的有效秩与两两余弦。
4. **受控干预**：在相同已训练 checkpoint 上关闭新增残差，对比完整 rollout 的修复/新增失败。
   这是推理期必要性实验，不等于重新训练不带模块的结构消融；也不等价于旧 baseline，主干权重已经训练改变。

最终决策应优先采用结果证据；过程和机制说明结果可能如何产生。
gate 大不代表贡献大；特征残差大不代表最终动作改善；熵低也可能是稳定盯错位置。
轨迹平滑但没完成任务仍然是失败。

## 最新方法分别看什么

| 方法（当前实际代码） | 已接入诊断 | 关键验证 |
|---|---|---|
| ComplementaryOmega | video/spatial gate、残差 RMS、两路 attention | 集中变化是否伴随完整任务收益；关残差后是否下降。关残差仍保留 RawPool，不能当原 AntiCollapse |
| RawOmegaSidecar | 五分支 gate、**门控与投影后的** contribution RMS、head/双 wrist/Ω/common 热力图、agreement | Ω 和 wrist 是否只在特定 replan 提供实际贡献；独立看原空间流 token 的塌缩 |
| CommonPrivate | common/private 特征 RMS、common gate、decorrelation、总残差 RMS | private 是否退化，以及分解是否真正改善控制。分量特征 RMS 不是各自对输出的独立贡献，因为输出含联合 LayerNorm |
| PredictionLevelFusion | 精度权重、原始 expert correction 和**加权后** correction RMS、base RMS | 是否单专家垄断；关闭新增预测残差能否改变成功/失败 |
| DisagreementRefinement | disagreement、两路 refinement RMS、总残差 RMS | 高分歧时是否有实际修正，以及修正是否有助于任务 |
| SpatialRelations | raw relation 残差和 base RMS、Perceiver token 统计 | 局部关系变换是否真正改变空间编码；关 relation residual 进行对照 |
| CrossModalPrediction | 推理时 Perceiver token 有效秩、余弦、RMS，加同场景结果与过程指标 | 此模块是**训练辅助目标**，推理无可关闭的新残差。`zero_residual` 明确拒绝；需要同训练预算的 lambda=0 重训消融，不能假装推理时关掉训练损失 |

实现用临时 forward hooks，正常诊断不修改输出、参数或 checkpoint；结束/异常时移除 hooks。
`zero_residual` 在所有支持的残差层生效；`DIAG_LAYERS` 只控制记录哪些层。
干预模式的每层指标记录该层清零前的候选残差，清零后的影响应通过 rollout 结果判断。
有效秩使用 token Gram 矩阵特征值的归一化熵指数（未中心化的能量谱），最多均匀取 256 个 token；
它与协方差秩或以奇异值而非平方奇异值定义的指标不同。跨模型比较需保持采样口径。

## 启动采集

使用已有 RoboTwin 环境。脚本串行跑所选任务的两个域；没有在本次开发中启动长时间 GPU 评测。

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega

# 先检查将运行的命令，不加载 checkpoint、不启动模拟器、不写 OSS。
bash scripts/run_eval_with_diagnostics.sh --dry-run \
  common_private_diag \
  robotwin_uncond_3cam_384_1e-4_select_yrc_common_private \
  /absolute/path/to/step_118005.pt /absolute/path/to/dataset_stats.json \
  hanging_mug open_microwave

# 正式采集：将上面的 --dry-run 去掉，替换为真实 checkpoint/stats。
# 默认每域 100 episodes。先做接线小测可设置 EVAL_EPISODES=2。
# 同一 checkpoint 的残差干预：
# DIAG_INTERVENTION=zero_residual bash scripts/run_eval_with_diagnostics.sh ...
```

可选环境变量：`GPU_ID=0`、`EVAL_SEED=42`、`EVAL_EPISODES=100`、`REPLAN_STEPS=24`、
`DIAG_LAYERS=0,14,29`（`all` 记录全部层）、`DIAG_RUN_ID=<唯一名字>`。
默认沿用 task 配置的 denoising 步数；对照时须核对一致。
`MECHANISM_DIAG=0` 只记录轨迹，可用于开销较低的全量评测；干预模式仍需安装 hooks 并记录。
更重的原图叠加可沿用原有 `FASTWAM_ATTN_VIS_DIR` 采集方式；本报告的机制图是 token/grid 图，不伪称物体定位精度。

也可给现有启动命令加环境变量：

```bash
export FASTWAM_TRAJ_DIAG_DIR=/mnt/data/oss/data/evaluate_results/robotwin/<unique-run>/traj_diag
export FASTWAM_TRAJ_SAMPLING=full
export FASTWAM_MECHANISM_DIAG=1
export FASTWAM_DIAG_LAYERS=0,14,29
# 然后运行原有 eval_robotwin_single_yrc.py / manager 命令
```

正式结果仍遵守 NAS 暂存 → OSS：轨迹由现有 recorder 在进程退出时 flush；报告输出在本地。
并行评测必须使用独立根目录。不要让 clean/randomized 或同一 task 的并发进程共用 manifest 目录。
全量模式不受成功/失败 quota 或 attention quota 提前终止影响；默认旧行为仍是 `outcome_quota`。
模型调用耗时包含 GPU 同步、统计和图表采集的成本，不应和未开诊断的延迟直接比较。

## 为新评测生成报告

新建 manifest，例如 `configs/my_evaluation.json`：

```json
{
  "baseline": "full",
  "runs": [
    {
      "name": "full",
      "result_files": [
        {"path": "/results/full/run/task/_result_clean.txt", "task": "open_microwave", "domain": "demo_clean", "episodes": 100}
      ],
      "trajectories": [{"path": "/results/full/diagnostics/run", "pair_group": "mix5_same_protocol_seed42"}]
    },
    {
      "name": "zero_residual",
      "result_files": [
        {"path": "/results/zero/run/task/_result_clean.txt", "task": "open_microwave", "domain": "demo_clean", "episodes": 100}
      ],
      "trajectories": [{"path": "/results/zero/diagnostics/run", "pair_group": "mix5_same_protocol_seed42"}]
    }
  ]
}
```

Manager 的 `summary.json` 也支持：`"summaries": [{"path": ".../summary.json", "episodes_per_domain": 100}]`。
如果 summary 中某个域是未完成的 null，跳过该单元。单独运行 single evaluator 时采用上面的 `result_files`。
相对路径以 manifest 所在目录为基准。

```bash
python scripts/build_evaluation_report.py --manifest configs/my_evaluation.json --out diag_out/my_evaluation
```

`pair_group` 表示你已核对模拟器版本、checkpoint/推理设置（除干预项）、任务资产、指令模式等可比。
程序进一步核验真实 seed、指令文本、policy_seed、task/domain；重复场景记录全部排除。
还核验 num_inference_steps、replan_steps、action_horizon 和 step_limit；这些信息缺失时不配对。
它只报告共同样本的修复/回退，不对缺失配对做补零，也不为配额样本计算总体显著性。

## 本次补齐的采集正确性

- 模拟器在 reset 后传入**实际通过 expert 检查的 scene seed**，不使用递增 episode 序号冒充 seed。
- 持久化 task domain、指令、step limit、checkpoint、推理 seed/horizon/replan 步长、干预名称。
- episode 目录含域名，避免相同 seed/episode 的 clean 与 randomized 相互覆盖。
- sensor 统一在 `take_action` 后读取 robot 实时状态，避免 replan 时用旧 observation、其他步用新状态。
- 关节传感器优先调用 real_jointState，避免把 drive target 当成实测 qpos；夹爪值沿用 RoboTwin 接口。
- 旧数据 seed=-1、域未知仍可浏览；不补猜配对，也不将旧的混合时间传感器当精确物理速度。
- 左右臂分别统计，不使用两臂位置均值计算路径（两臂反向运动会相互抵消）。
- 关节平滑度在 14 维 Aloha action 下排除夹爪维；其他 action 格式采用全维离散差分，需要另行核对单位。

已有启发式失败分段脚本仍可用，但“approach/contact/manipulate”是根据夹爪与 EE 运动猜测，
不等于真实接触事件；当前没有自动把它当失败原因。若要阶段完成率，下一步应为每个 task
定义基于模拟器物体/关节状态的子目标判据，并单独验证，不能凭 attention 或夹爪闭合推断抓取成功。

## 验证范围与仓库现有问题

新增测试覆盖统计口径、元数据、文件保留、hooks 不改变输出、干预生效与特征塌缩。
本次仅做 CPU 单元验证与真实历史数据报告生成，没有加载大 checkpoint 运行 GPU/模拟器闭环。
额外运行仓库原有模型测试时，有 4 项失败：image-spatial 的 joint/cache 测试、sidecar 的零初始化
与 attention buffer 测试、complementary 的 shape 测试；当前 `MoT._mixed_attention` 不接受这些
测试传入的 `layer_idx`。该接口与模型文件未在此次评估改动中修改。已有 `enable_record` 在 base
MoT 中也是 no-op，因此新诊断直接挂在分支模块上，不依赖旧 attention buffer。
