# 校验“正确代码”

## 什么算正确

同一份代码至少满足：

1. 来自 `https://github.com/Ainour/4D-WAM.git` 的指定 `ref`；
2. 本地 `HEAD` 等于该 ref 的最新 commit，或等于用户明确指定的 commit；
3. 关键文件存在，且不是旧版本占位文件；
4. 没有被旧 `origin` 的 `git pull` 覆盖。

`verify` 阶段检查第 2、3 项，并显示远端最新 commit。第 1 项通过 `--url`/`--ref` 保证。

## 记录 commit

```bash
python .codex/skills/fastwam-github-fetch/scripts/fetch_repo.py \
  --repo "$repo" --phase verify --expect-commit <commit-sha>
```

`<commit-sha>` 可以是完整 SHA，也支持短 SHA 前缀。需要固定复现时：

- 用 `--ref <tag>` 或 `--ref <commit-sha>` 获取；
- 在交付记录里写明远端 URL、ref、本地 HEAD；
- 不要只写“最新 main”，因为 main 会移动。

## 默认关键文件

helper 默认检查以下路径：

```text
scripts/train_spatial_decision.sh
configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_position.yaml
configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_strategy.yaml
configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_counterfactual.yaml
configs/model/fastwam_yrc_spatial_position.yaml
configs/model/fastwam_yrc_spatial_strategy.yaml
configs/model/fastwam_yrc_spatial_counterfactual.yaml
src/fastwam/models/wan22/yrc_fastwam_spatial_decision.py
src/fastwam/models/wan22/yrc_spatial_decision.py
src/fastwam/yrc_runtime.py
```

这些是当前 spatial decision 代码的入口；缺失说明拿到的不是正确版本。用
`--skip-default-expect` 可以关闭，但应先确认原因。

额外检查某个文件：

```bash
python ... --phase verify --expect configs/data/robotwin_select_yrc.yaml
```

## 校验不等于跑通

`verify` 只做文件和 commit 检查，不验证：

- Python 依赖是否可导入；
- GPU 是否可用；
- 数据、文本缓存、模型权重是否存在；
- 配置能否 compose；
- 训练能否启动。

这些属于环境或训练流程，本 skill 不包含。环境已由用户配置好；如果后续运行报错，
按对应流程排查，不要在本 skill 里增加安装或训练命令。

## editable 安装指向

如果环境是用 `pip install -e <old-repo>` 配置的，clone 到新目录后 Python 仍可能导入旧
路径。这样即使新目录代码正确，训练实际用的还是旧代码。

本 skill 不修改 editable 安装。clone 后需要用户确认：

```bash
python -c 'import fastwam, inspect; print(inspect.getfile(fastwam))'
```

输出应位于本次 `--repo` 目录下。若不在，说明环境仍指向旧 checkout，需要由用户在环境侧
调整 editable 路径，或把新代码更新到环境原本指向的目录。不要在本 skill 中擅自执行
`pip install -e`。

## 交付记录

- URL、ref、本地路径；
- 更新前/后的 commit；
- 是 clone、fast-forward 还是已是最新；
- 默认文件与 `--expect` 文件的校验结果；
- 若被拒绝：原因和推荐的干净 clone 路径。
