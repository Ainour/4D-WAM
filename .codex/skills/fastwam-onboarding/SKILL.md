---
name: fastwam-onboarding
description: 新服务器接入 FastWAM 的外部入口 skill。教尚未拥有本地代码的 agent 从 GitHub 的 codex-skills 分支获取代码和 fastwam-github-fetch skill，完成校验后交给后续流程。环境已预配置；不安装依赖、不检查资源、不跑训练。
---

# 新服务器接入 FastWAM

这是一个**外部入口 skill**：它假设你刚到一个新服务器，环境（Python、GPU、数据、模型权重）
已经由用户配置好，但本地还没有正确版本的 FastWAM 代码，也可能还没有任何 FastWAM skill。

本 skill 只负责三件事：

1. 让你知道正确的代码来源和分支；
2. 帮你把代码和后续要用的 `fastwam-github-fetch` skill 取到本地；
3. 校验后把控制权交给 `fastwam-github-fetch`。

明确不做：安装/升级依赖、检查 GPU/数据/权重、启动训练或评测。

## 仓库与分支

| 项目 | 值 |
|---|---|
| 仓库 | `https://github.com/Ainour/4D-WAM.git` |
| 代码分支 | `main` |
| 代码 + skill 分支 | `codex-skills` |
| 后续取码 skill | `.codex/skills/fastwam-github-fetch/SKILL.md` |
| 本 skill | `.codex/skills/fastwam-onboarding/SKILL.md` |

`codex-skills` 基于 `main`，只额外包含 `.codex/skills/`。如果以后 `main` 已经包含这些
skill，优先用 `main`；当前用 `codex-skills`。

## 一键安装两个 skill（新服务器）

目标机有网络和 git 时，先只取 skill，不碰已有代码：

```bash
tmp=$(mktemp -d)
git clone --depth 1 --branch codex-skills \
  https://github.com/Ainour/4D-WAM.git "$tmp/4D-WAM"
mkdir -p "$HOME/.codex/skills"
cp -a "$tmp/4D-WAM/.codex/skills/fastwam-onboarding" "$HOME/.codex/skills/"
cp -a "$tmp/4D-WAM/.codex/skills/fastwam-github-fetch" "$HOME/.codex/skills/"
rm -rf "$tmp"
```

然后让 agent 读取 `~/.codex/skills/fastwam-onboarding/SKILL.md`，按本文继续。
这一步只安装 skill，不 clone 训练代码、不改环境。

## 第 0 步：确认前提

先向用户确认：

- 目标代码目录（例如 `/srv/projects/4D-WAM`）；
- 环境已经配好，不需要本 skill 安装任何包；
- 是否有本地旧 checkout 需要保留。

如果环境还没配好，停止，不要自行 `pip install` 或改 CUDA/驱动。

## 第 1 步：决定目标目录

```bash
repo=/srv/projects/4D-WAM      # 改成用户指定路径
test -e "$repo" && echo "exists: $repo" || echo "missing: $repo"
```

- 目录不存在：直接 clone。
- 目录存在且是 git 仓库：不要覆盖；先判断是否已有正确代码和 skill，或 clone 到新目录。
- 目录存在但不是 git 仓库：不要删除；换一个空目录 clone。

## 第 2 步：获取代码和 skill

### 情况 A：还没有代码（推荐）

```bash
git clone --branch codex-skills https://github.com/Ainour/4D-WAM.git "$repo"
```

一次得到代码和 `.codex/skills/fastwam-github-fetch`。之后直接跳到第 3 步。

### 情况 B：已有 FastWAM 代码，只缺 skill

不要为了拿 skill 去 checkout/覆盖已有代码。clone 一份临时副本，只复制 skill：

```bash
tmp=$(mktemp -d)
git clone --depth 1 --branch codex-skills \
  https://github.com/Ainour/4D-WAM.git "$tmp/4D-WAM"

skill_dir="$HOME/.codex/skills"        # 或 "$repo/.codex/skills"
mkdir -p "$skill_dir"
cp -a "$tmp/4D-WAM/.codex/skills/fastwam-github-fetch" "$skill_dir/"
cp -a "$tmp/4D-WAM/.codex/skills/fastwam-onboarding" "$skill_dir/"
rm -rf "$tmp"
```

如果目标 skill 目录已有同名目录，先确认版本，不要直接覆盖用户文件；必要时换目录或用
`cp -a` 到新的名称。

### 情况 C：已有正确代码，只确认版本

```bash
git -C "$repo" rev-parse HEAD
git -C "$repo" log -1 --oneline
git -C "$repo" remote -v
```

确认存在指向 `Ainour/4D-WAM` 的 remote；如果只有旧上游 `origin`，不要直接 `git pull`，
交给 `fastwam-github-fetch` 处理。

## 第 3 步：校验

```bash
test -f "$repo/.codex/skills/fastwam-github-fetch/SKILL.md"
test -f "$repo/.codex/skills/fastwam-onboarding/SKILL.md"

git -C "$repo" rev-parse HEAD
git -C "$repo" log -1 --oneline
```

至少确认：

- `fastwam-github-fetch/SKILL.md` 存在；
- 关键代码入口存在（例如 `scripts/train_spatial_decision.sh`、对应 task/model 配置）；
- `origin` 不是唯一 remote，或已有指向 4D-WAM 的 remote。

需要固定版本时记录 commit SHA，不要只写“main 最新”。

## 第 4 步：交给后续 skill

读取并使用：

```text
<repo>/.codex/skills/fastwam-github-fetch/SKILL.md
```

后续的 clone/fetch/校验由它负责：

```bash
python <repo>/.codex/skills/fastwam-github-fetch/scripts/fetch_repo.py \
  --repo "$repo" --phase status
```

本 skill 到此结束。不要在这里继续安装依赖、检查资源或启动训练。

## 如何把这套 skill 放到新服务器

外部入口 skill 本身必须先到达目标机。任选一种：

1. **复制目录**：把 `fastwam-onboarding/` 整个目录复制到目标机
   `~/.codex/skills/fastwam-onboarding/`，把 `fastwam-github-fetch/` 复制到同一 skills 根目录。
2. **从分支取**：如果目标机已有 git 访问，按第 2 步情况 B 从 `codex-skills` 分支复制。
3. **直接阅读**：agent 没有自动发现 skill 时，直接把本 `SKILL.md` 的内容交给它，按其中
   命令执行；不依赖自动发现。

`~/.codex/skills` 是当前用户的全局 skills 目录；项目内的 `.codex/skills` 只对该项目生效。
按目标机 agent 的发现规则选择。

## 安全约束

- 不执行 `git reset --hard`、`git checkout --`，不删除用户旧目录。
- 不覆盖已有 skill 目录；先比较版本。
- 不向旧 `origin` 拉取或推送；正确来源是 `Ainour/4D-WAM`。
- 不在本 skill 中安装包、改环境、检查 GPU/数据/权重。
- 不启动训练、评测或任何实验命令。
- 认证失败、无网络、无权限时报告阻塞项，不要猜替代仓库。

## 交付

向用户报告：

- 代码路径、来源 URL、分支、commit；
- `fastwam-github-fetch` 和 `fastwam-onboarding` 的实际位置；
- 是 clone、只复制 skill，还是复用已有 checkout；
- 校验结果；
- 下一步应阅读的 `fastwam-github-fetch/SKILL.md` 路径。
