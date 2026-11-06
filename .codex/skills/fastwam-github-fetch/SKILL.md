---
name: fastwam-github-fetch
description: 在已经配置好 Python/GPU/数据环境的目标机上，从 GitHub 的 Ainour/4D-WAM 仓库获取正确版本的 FastWAM 代码。负责 clone、处理旧 origin 不是 4D-WAM 的 checkout、安全 fast-forward 和校验关键文件；不安装依赖、不检查资源、不启动训练。
---

# 从 GitHub 获取正确的 FastWAM 代码

目标仓库：`https://github.com/Ainour/4D-WAM.git`，默认分支 `main`。

适用前提：目标机的 Python、GPU、数据、模型权重等环境**已经配置好**。本 skill 只解决
“代码是不是从正确仓库来的、是不是正确版本、关键文件是否齐全”，不做其他事情。

明确不包含：

- 不安装或升级 Python/conda 包；
- 不检查 GPU、数据、文本缓存、模型权重；
- 不启动训练、评测或任何实验命令；
- 不修改用户已有的训练结果和未提交代码。

## 背景：旧代码不是从 GitHub 拉下来的

本地 checkout 可能来自其他上游（例如 `yuantianyuan01/FastWAM`），`origin` 指向上游而
不是 `Ainour/4D-WAM`。因此不能假设直接 `git pull` 就能拿到正确代码。helper 会：

- 为目标仓库添加独立 remote（默认 `4dwam`），不修改 `origin`；如果已有 remote（例如 `repo`）
  指向同一 URL，会直接复用，不重复添加；
- 只在工作树干净、且历史可以 fast-forward 时更新；
- 本地有未推送 commit、历史分叉或工作树脏时**拒绝覆盖**，建议换一个干净目录 clone；
- 永远不执行 `git reset --hard` 或清理用户文件。

详细判断见 [references/existing-checkout.md](references/existing-checkout.md)。

## 工作流程

### 1. 检查现状

```bash
skill_dir=.codex/skills/fastwam-github-fetch
repo=/path/to/FastWAM

python "$skill_dir/scripts/fetch_repo.py" --repo "$repo" --phase status
```

`status` 显示：目标目录是否存在、是否 git 仓库、当前 remote/branch/commit、已跟踪修改数、
关键文件是否齐全，以及 GitHub 上该分支的最新 commit。

### 2. 获取代码

目标目录不存在时 clone：

```bash
python "$skill_dir/scripts/fetch_repo.py" --repo /srv/projects/4D-WAM \
  --phase fetch --execute
```

已有干净 checkout 时 fast-forward：

```bash
python "$skill_dir/scripts/fetch_repo.py" --repo "$repo" \
  --phase fetch --execute
```

helper 默认只打印将执行的 git 操作；`--execute` 才真正 clone/fetch/merge。

固定到某个分支、tag 或 commit：

```bash
python "$skill_dir/scripts/fetch_repo.py" --repo /srv/projects/4D-WAM \
  --phase fetch --ref main --execute

python "$skill_dir/scripts/fetch_repo.py" --repo /srv/projects/4D-WAM \
  --phase fetch --ref <commit-sha> --execute
```

### 3. 校验

```bash
python "$skill_dir/scripts/fetch_repo.py" --repo "$repo" --phase verify \
  --expect-commit <commit-sha>
```

默认检查当前 SDK/训练入口所需的代码，包括：

- `scripts/train_spatial_decision.sh`
- `configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_{position,strategy,counterfactual}.yaml`
- `configs/model/fastwam_yrc_spatial_{position,strategy,counterfactual}.yaml`
- `src/fastwam/models/wan22/yrc_fastwam_spatial_decision.py`
- `src/fastwam/models/wan22/yrc_spatial_decision.py`
- `src/fastwam/yrc_runtime.py`

需要额外确认某个文件时用 `--expect path/to/file`。不需要这些默认检查时加
`--skip-default-expect`。

## 已有 checkout 怎么处理

| 现状 | 建议 |
|---|---|
| 目录不存在 | 直接 `fetch --execute`，helper 会 clone |
| git 仓库，工作树干净，落后远端 | helper 执行 `merge --ff-only` |
| git 仓库，HEAD 已等于远端 | 不动，直接 verify |
| git 仓库，工作树有已跟踪修改 | 拒绝更新；换新目录 clone，或由用户先提交/暂存 |
| git 仓库，本地有未推送 commit | 拒绝覆盖；换新目录 clone，或先由用户决定推送/备份 |
| 历史分叉/无共同祖先 | 拒绝；换新目录 clone，不要 reset |
| 目录存在但不是 git 仓库 | 拒绝；选择另一个空目录 clone |

需要保留旧工作树又想要一份干净代码时，直接 clone 到新目录：

```bash
python .codex/skills/fastwam-github-fetch/scripts/fetch_repo.py \
  --repo /srv/projects/4D-WAM-clean --phase fetch --execute
```

不要为了“拿到最新代码”而删除旧目录或执行 `git reset --hard`。

## 关键约束

- 不向 `origin` 推送，也不把 `origin` 改成 4D-WAM；新增独立 remote。
- 不覆盖未提交的已跟踪修改；未跟踪的训练结果目录也不清理。
- 本地有未推送 commit 时，不把远端 merge 进来假装是最新代码；建议独立 clone。
- 不从同名猜测仓库、镜像或压缩包获取替代代码；只认用户确认的 URL 和 ref。
- 不因为代码更新而修改配置里的数据、权重、action 维度和实验参数。
- 已配好的环境不因本 skill 重装或升级；但 clone 到新目录后要确认 Python 导入路径
  （editable 安装）指向新目录，否则训练仍会使用旧代码。
- clone 后不运行训练；需要训练属于其他流程。

## 交付

报告：仓库路径、URL、ref、更新前后的 commit、使用的是 clone 还是 fast-forward、
关键文件校验结果。区分“已 clone”“已 fast-forward”“已是最新”“被拒绝，需要干净目录”。
