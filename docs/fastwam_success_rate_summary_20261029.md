# FastWAM 各方法成功率汇总（2026-10-29 更新）

> 本文件在 `.opencode/EXPERIMENT_LEDGER.md`（截至 2026-10-26）的基础上，补入 10-26 至 10-29 新完成或补齐的评测。
> 历史数字不回溯修改；旧结论仍以旧台账为准，这里只做增量汇总。

## 0. 统一口径

- 任务：`hanging_mug`、`move_stapler_pad`、`open_microwave`、`place_can_basket`、`turn_switch`。
- 每任务 `demo_clean` / `demo_randomized` 各 100 episodes。
- 训练终点：`step_118005`；seed 42（除非单独注明）。
- 推理：10 denoise steps，replan 24，unseen instruction。
- **综合成功率 = 5 个任务 × 2 个域共 10 个数的等权平均**，不是按 episode 数加权。
- 所有结果仍是单 seed、非配对 rollout，不能据此做显著性结论。

## 1. 本次新增/补齐的评测

| 方法 | 本次状态 | 说明 |
|---|---|---|
| Soft Video Prior | 五任务完成 | 新增 58.0%，是本次新方法里最高的，但仍低于 Preserve-mass 和 GridPool |
| Spatial Query | 五任务补齐 | `open_microwave` 的 `summary.csv` 缺失，但 clean/random 的 `_result_*.txt` 分别为 52.0 / 59.0 |
| Raw-Ω Future No-VS | 五任务完成 | 56.3%，低于有 V↔S 的 Raw-Ω Future（57.8%） |
| Raw-Ω Current | 五任务完成 | 53.3%，本代方法中最低 |
| Direct + future-anti | 只完成 `hanging_mug` clean | clean 59.0%；random 仍在跑，暂无五任务综合值 |

## 2. 方法总表（按综合成功率降序）

| 方法 | Clean | Randomized | 综合 | 备注 |
|---|---:|---:|---:|---|
| **Preserve-mass（全 30 层，seed42）** | **64.2** | **62.0** | **63.1** | 当前最高；单 seed，非配对 |
| Future-anticollapse 128（旧参考） | 63.8 | 60.2 | 62.0 | 不同基座/旧配方，只作参考 |
| GridPool native | 61.8 | 61.6 | 61.7 | 本代主要对照 |
| Direct（raw-Ω residual） | 62.4 | 60.0 | 61.2 | 同配方 V/A control 只有 56.7 |
| AS-copy Grid（all-layer，旧 copy） | 56.2 | 60.0 | 58.1 | mask native A→S，再读 S value |
| **Soft Video Prior（新）** | 59.6 | 56.4 | **58.0** | 本次新方法最高；`move_stapler_pad` 明显偏低 |
| Raw-Ω Future | 61.6 | 54.0 | 57.8 | clean 高、randomized 低 |
| Raw-Ω Sidecar | 56.8 | 58.4 | 57.6 | |
| Spatial Wan init | 57.0 | 58.0 | 57.5 | |
| VS position mask | 57.2 | 57.6 | 57.4 | |
| Spatial head RoPE | 57.8 | 55.8 | 56.8 | 使用 10-22 重训 run |
| 纯 V/A MoT 同配方 control | 58.6 | 54.8 | 56.7 | 关键对照：去掉 Ω 分支 |
| AS-copy Perceiver | 53.2 | 60.0 | 56.6 | |
| **Spatial Query（新）** | 55.2 | 57.4 | **56.3** | `open_microwave` 来自 `_result_*.txt`（52/59） |
| **Raw-Ω Future No-VS（新）** | 57.0 | 55.6 | **56.3** | 去掉 V↔S 后并未优于 Raw-Ω Future |
| Conv-Spatial Future | 59.0 | 53.2 | 56.1 | |
| Candidate EMA | 54.2 | 57.4 | 55.8 | scheduler 与基线不同 |
| VS position pair | 57.6 | 53.6 | 55.6 | |
| VS key alignment | 55.2 | 55.6 | 55.4 | |
| **Raw-Ω Current（新）** | 52.2 | 54.4 | **53.3** | 本代最低；只有 `hanging_mug` 尚可（67/61） |
| Direct + future-anti | 59.0* | — | — | 仅 `hanging_mug` clean；random 运行中，不参与排序 |
| Copy-grid middle（正确 6–15 层） | 55.0* | 50.7* | — | 仅 3/5 任务，不能当五任务均值 |

`*` 表示非完整五任务结果。

## 3. 新方法逐任务成功率（clean / randomized，%）

| 方法 | hanging_mug | move_stapler_pad | open_microwave | place_can_basket | turn_switch | Clean | Rand | 综合 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Preserve-mass（对照） | 53 / 55 | 53 / 46 | 82 / 77 | 71 / 66 | 62 / 66 | 64.2 | 62.0 | 63.1 |
| GridPool（对照） | 70 / 62 | 56 / 55 | 66 / 57 | 61 / 69 | 56 / 65 | 61.8 | 61.6 | 61.7 |
| Direct（对照） | 57 / 54 | 67 / 65 | 58 / 56 | 72 / 63 | 58 / 62 | 62.4 | 60.0 | 61.2 |
| **Soft Video Prior** | 66 / 52 | 42 / 47 | 72 / 64 | 65 / 55 | 53 / 64 | 59.6 | 56.4 | **58.0** |
| Raw-Ω Future（对照） | 60 / 43 | 66 / 62 | 51 / 39 | 78 / 65 | 53 / 61 | 61.6 | 54.0 | 57.8 |
| **Spatial Query** | 62 / 57 | 49 / 48 | 52 / 59* | 57 / 52 | 56 / 71 | 55.2 | 57.4 | **56.3** |
| **Raw-Ω Future No-VS** | 60 / 58 | 52 / 54 | 62 / 57 | 63 / 46 | 48 / 63 | 57.0 | 55.6 | **56.3** |
| **Raw-Ω Current** | 67 / 61 | 47 / 53 | 51 / 46 | 43 / 49 | 53 / 63 | 52.2 | 54.4 | **53.3** |
| **Direct + future-anti** | 59 / — | — | — | — | — | 部分 | — | — |

`*` Spatial Query 的 `open_microwave` 使用 `_result_clean.txt` / `_result_random.txt` 的 0.52 / 0.59；该次 manager 没有写出 `summary.csv`，但两个域各完成 100 episodes。

## 4. 关键结论

1. **第一名没有变化。** Preserve-mass 仍是 63.1%，比 GridPool 高 1.4 pp，比本次最好的新方法 Soft Video Prior 高 5.1 pp。
2. **本次新方法没有一条超过 GridPool 61.7%。** Soft Video Prior 58.0%、Spatial Query 56.3%、Raw-Ω Future No-VS 56.3%、Raw-Ω Current 53.3%。
3. **Soft Video Prior 是“任务偏科”而不是整体提升。** 它在 `open_microwave` 拿到 72/64、`place_can_basket` 65/55，但在 `move_stapler_pad` 只有 42/47，低于 GridPool 的 56/55。
4. **Raw-Ω Current 是明确负结果。** 五个任务里只有 `hanging_mug` 尚可（67/61），`place_can_basket` 仅 43/49，综合 53.3%。
5. **去掉 V↔S 交互没有帮助。** Raw-Ω Future No-VS 56.3%，仍低于有 V↔S 的 Raw-Ω Future 57.8%；但两者都低于 GridPool。
6. **Spatial Query 没有复现 GridPool 的水平。** 综合 56.3%，略高于 Direct+future-anti 目前唯一完成的 `hanging_mug` clean（59.0%），但没有完整对照，不能据此判断 spatial query 机制有效。
7. **Soft Video Prior / Spatial Query 的严格基线仍缺失。** 两者代码基线是 `GridPool + predicted-future anti`，而该基线本身没有正式五任务结果；与 61.7% 的 GridPool（无 future-anti）比较只能算近似。

## 5. 待评 / 运行中

- `Direct + future-anti`：`hanging_mug` clean 59.0%，random 运行中；其余四任务未开始，暂无综合值。
- Preserve-mass seed43 复现：已训练到 `step_118005`，OSS 下没有五任务评测结果。
- `preserve_alpha05` / `preserve_alpha075` / `preserve_layer_alpha` / `preserve_dynamic_alpha_full` seed43：均已到 `step_118005`，均未评测。
- `alpha_headwise` / `alpha_aware` / `alpha_bounded` seed42：10-29 仍在训练（约 step 4k–11k），没有评测。
- `as_copy_spatial_rescore` seed42：10-29 刚开始训练（约 step 1k），没有评测。

## 6. 数据来源

- 汇总台账：`.opencode/EXPERIMENT_LEDGER.md`
- 旧状态快照：`.opencode/PROJECT_STATE_20261026.md`
- 成功率：`/mnt/data/oss/data/evaluate_results/robotwin/<tag>/<timestamp>/summary.csv`
- 本次新方法 tag：
  - `mix5_spatial_future_anti_soft_video_prior_step118005`
  - `mix5_spatial_future_anti_spatial_query_step118005`
  - `mix5_raw_omega_future_no_vs_step118005`
  - `mix5_raw_omega_current_step118005`
  - `mix5_video_guided_raw_omega_direct_future_anti_step118005`

## 7. 引用时不要说的话

- 不要说“Soft Video Prior 接近 Preserve-mass”：58.0 vs 63.1，差 5.1 pp。
- 不要说“Spatial Query 验证了 query 改造有效”：只有 56.3%，且缺严格 future-anti 基线。
- 不要说“Raw-Ω Current 只是略差”：53.3% 是本代最低，且多个任务低于 50%。
- 不要把 `Direct + future-anti` 的 `hanging_mug` clean 59.0% 当成五任务结果。
- 不要把单 seed 的 5 pp 差异当成稳定结论；目前没有多 seed、配对 rollout 或置信区间。
