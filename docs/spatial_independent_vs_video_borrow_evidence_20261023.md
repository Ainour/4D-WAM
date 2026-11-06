# Spatial 独立注意力与借用 Video 注意力：五任务证据

## 问题和口径

待检验观点：不同任务对 spatial 的路由需求不同，一部分需要原生 action→spatial 注意力，另一部分适合由 action→video 的位置分布引导 spatial 读取。

这里把 `GridPool` 当作原生、独立的 action→spatial 对照；把 `AS-copy Grid` 当作从 head video 复制注意力并额外读取 spatial value 的对照。`AS-copy all preserve mass` 仅用 video 改写 spatial 的**条件分布**，保留原生 spatial 总权重，是第三种混合机制。三者的空间 token 都是 8×10，但算子和训练所得参数不完全相同，因此成功率只能构成观察证据，不能直接证明某任务“必须”使用某一种机制。

所有下列完整结果来自五个 RoboTwin 任务，每个任务 clean、randomized 各 100 条，seed 42，checkpoint 均为 `step_118005`。逐运行来源、checkpoint 与评测配置见 [`success_matrix.csv`](../diag_out/spatial_borrow_hypothesis_20261023/success_matrix.csv)。同一任务的不同模型并非同一个轨迹的配对因果实验。

## 每个任务的成功率

每格为 clean / randomized，单位 %。`—` 表示尚未完成评测；不能拿旧的默认层配置代替。

| 任务 | 独立 GridPool | 独立 Conv spatial | 借用 AS-copy Grid | 借用 AS-copy Perceiver | 借用且保留 mass | Video-guided Direct | 正确层配置的 Middle-copy |
|---|---:|---:|---:|---:|---:|---:|---:|
| hanging_mug | **70 / 62** | 62 / 43 | 54 / 55 | 54 / 47 | 53 / 55 | 57 / 54 | 64 / 52 |
| move_stapler_pad | 56 / 55 | 60 / 46 | 45 / 48 | 45 / 60 | 53 / 46 | **67 / 65** | 44 / 51 |
| open_microwave | 66 / 57 | 48 / 42 | 55 / 61 | 55 / 50 | **82 / 77** | 58 / 56 | 57 / 49 |
| place_can_basket | 61 / **69** | **72 / 69** | 67 / 62 | 54 / **73** | 71 / 66 | **72** / 63 | — |
| turn_switch | 56 / 65 | 53 / 66 | 60 / **74** | 58 / 70 | **62** / 66 | 58 / 62 | — |

`Video-guided Direct` 是由 video 引导 raw-Omega 的另一种路径，不能视为 AS-copy 的重复实验。独立 `raw_omega` 目前只有前两任务完成：hanging_mug 60/43、move_stapler_pad 66/62；没有把它填充为五任务结论。

## 逐任务的正反证据

| 任务 | 支持观点的观察 | 反向或限制性观察 | 当前判断 |
|---|---|---|---|
| hanging_mug | 独立 GridPool 比 AS-copy Grid 高 16/7 个百分点；比保留 mass 的借用模型高 17/7 个百分点。clean 条件下差值的粗略 95% 区间分别为 2.7–29.3 和 3.7–30.3 个百分点。 | 另一独立 Conv spatial 仅 62/43；独立并不自动获益。正确配置 Middle-copy 64/52，介于两者之间。 | **偏向 GridPool 的独立路由**，尤其 clean；不能泛化成所有独立结构都优。 |
| move_stapler_pad | GridPool 比 AS-copy Grid 高 11/7 个百分点；独立 raw-Omega 达 66/62。 | Video-guided Direct 达 67/65，反而是已完成方案中最好；AS-copy Perceiver randomized 为 60，也超过 GridPool 55。 | **反驳“这个任务只能独立”**；更可能取决于借用方式与特征本身。 |
| open_microwave | GridPool clean 66 高于普通 AS-copy Grid 55。 | 保留 native spatial mass、只借 video 分布的模型达 82/77，比 GridPool 高 16/20；粗略 95% 区间分别为 4.0–28.0 和 7.3–32.7 个百分点。普通 AS-copy Grid 只有 55/61。 | **最强的混合机制证据**：位置借鉴与 spatial 权重总量可能都重要；反驳简单的独立/复制二分。 |
| place_can_basket | 借用并保留 mass 为 71/66；clean 比 GridPool 61 高 10。 | 独立 Conv spatial 72/69，GridPool randomized 69，AS-copy Perceiver randomized 73；没有稳定单方向优势。 | **证据分裂**，暂不归类。 |
| turn_switch | AS-copy Grid 60/74，GridPool 56/65；Perceiver 58/70，randomized 的方向与 Grid copy 一致。 | 保留 mass 的借用模型仅 62/66，Video-guided Direct 58/62；Grid copy 对 GridPool randomized 的 +9 个百分点粗略区间为 −3.7 到 +21.7。 | **弱支持借用 video**，主要体现在 randomized，证据不足以说“需要”。 |

五任务中，AS-copy Grid 减 GridPool 的 clean 差值依次是 −16、−11、−11、+6、+4 个百分点；randomized 依次是 −7、−7、+4、−7、+9。单一“借用总比独立好”或“独立总比借用好”都与观测不符。逐条件的粗略差值区间见 [`pairwise_deltas.csv`](../diag_out/spatial_borrow_hypothesis_20261023/pairwise_deltas.csv)。区间按两组各 100 次的二项方差计算，未处理共享场景、重复比较、训练随机种子或环境相关性，仅供判断差异量级。

## 五任务的单帧注意力核对

对每个任务取同一演示数据的 episode 0 中间帧、去噪 step 9，并固定取第 0、6、7、9、12、15、19、20、28、29 层。下面是这些层的平均值；逐层数值和原始 JSON 路径在 [`attention_layer_samples.csv`](../diag_out/spatial_borrow_hypothesis_20261023/attention_layer_samples.csv)。这是**输入帧诊断**，不是上表 100 条成功/失败 rollout 的汇总。

| 任务 | GridPool 原生 A→S mass | AS-copy Grid 原生 A→S mass | AS-copy 借用的 head-video source mass | Preserve-mass 的原生/保留 A→S mass | GridPool / AS-copy / Preserve 的 video head 占比 |
|---|---:|---:|---:|---:|---:|
| hanging_mug | 0.087 | 0 | 0.153 | 0.078 | 0.733 / 0.243 / 0.696 |
| move_stapler_pad | 0.084 | 0 | 0.160 | 0.064 | 0.697 / 0.258 / 0.689 |
| open_microwave | 0.089 | 0 | 0.111 | 0.064 | 0.656 / 0.186 / 0.556 |
| place_can_basket | 0.081 | 0 | 0.171 | 0.072 | 0.761 / 0.268 / 0.699 |
| turn_switch | 0.098 | 0 | 0.151 | 0.072 | 0.737 / 0.235 / 0.699 |

这些数值验证了比较中的机制区别：GridPool 有原生 A→S 质量，AS-copy Grid 使用从 head-video 借来的 spatial 读取；**借来的 source mass 与 video mass 重叠，不能相加**。Preserve-mass 的 `source_mass` 则指匹配原生 spatial 总量后的分布，语义和 AS-copy Grid 的 head-video source 不同。所选 50 个层/任务样本中，AS-copy Grid 的复制质量误差为 0，Preserve-mass 的最大质量误差为 3.7×10⁻⁹，说明这里比较的路由确实按实现执行。新采集的 `step_118005` 数值显示，`open_microwave` 上 Preserve-mass 的空间总量仅 0.064，低于 GridPool 的 0.089，却达到更高成功率；“spatial mass 越大越好”也不成立。三个模型的 video 相机分配不同，进一步提醒我们不能把成功率差异只解释成独立或借用 spatial。

原始单帧图和 JSON 分别在 [GridPool 五任务补采](../diag_out/spatial_borrow_hypothesis_20261023/gridpool_task_captures)、[AS-copy Grid 五任务全层采集](../diag_out/as_copy_grid_step118005_all_layers_true3cam_20261014)、[Preserve-mass 五任务补采](../diag_out/spatial_borrow_hypothesis_20261023/preserve_mass_task_captures)。三组均对应各自成功率评测使用的 `step_118005` checkpoint。

## 实现与诊断边界

- `AS-copy Grid` 的原生 action→spatial softmax 权重可以为零，但会以 head-video 的权重对 spatial value **额外加一条输出修正**；不能把原生 softmax 的零解释成“没有使用 spatial”。见 [`yrc_action_spatial_attn_copy.py`](../src/fastwam/models/wan22/yrc_action_spatial_attn_copy.py)。
- `AS-copy all preserve mass` 用 head-video 的位置分布替换原生 spatial 分布，同时保留 spatial 总权重；算子与 AS-copy Grid 不同。见 [`yrc_action_spatial_attn_middle_copy.py`](../src/fastwam/models/wan22/yrc_action_spatial_attn_middle_copy.py) 和 [配置](../configs/model/fastwam_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass.yaml)。评测配置核实使用了该模型的 `step_118005` checkpoint，并覆盖全部 30 层。
- 旧 `mix5_as_copy_grid_middle_step118005` 评测按 YAML 默认层运行，而该 checkpoint 训练使用 6–15 层。这里只列出正确覆盖 6–15 层且已经完成的三个任务；另两个任务没有有效完成结果。
- 单帧 attention 只能显示路由位置和权重，不能说明 object grounding 正确，也不能替代成功/失败轨迹上的干预。要验证“需要”这一因果词，应在同一训练设置下只改变路由，多个训练 seed，并在评测轨迹上关闭/交换 spatial 路由后重测成功率。

## 当前结论

观点的**任务依赖方向**得到观察支持，但“某任务需要独立、某任务需要借用”的硬分类还没有足够证据。`hanging_mug` 是独立 GridPool 的最好正例；`turn_switch` 是借用 video 的弱正例；`open_microwave` 更明确指向“保留 spatial 总量、借用 video 的空间分布”的混合机制；`move_stapler_pad` 与 `place_can_basket` 提供了重要反例，说明具体路由算子和特征编码方式会改变结论。
