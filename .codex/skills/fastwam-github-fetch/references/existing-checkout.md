# 旧 checkout 的判断与处理

## 为什么不能直接 `git pull`

本机代码最初不是从 `Ainour/4D-WAM` clone 的，常见情况：

```text
origin  https://github.com/yuantianyuan01/FastWAM.git   # 旧上游
repo    https://github.com/Ainour/4D-WAM.git            # 正确来源（可能还没有）
```

直接 `git pull` 会拉到旧上游，而不是用户发布后的 4D-WAM 代码。helper 的做法是给目标
URL 单独加一个 remote（默认 `4dwam`），只 fetch 这个 URL，不动 `origin`。

## 关系判断

helper 先 `git fetch <url> <ref>`，再比较本地 `HEAD` 与 `FETCH_HEAD`：

| 关系 | 含义 | 行为 |
|---|---|---|
| equal | 本地就是远端最新 | 不修改 |
| behind | 本地是远端祖先 | `git merge --ff-only` |
| ahead | 本地有远端没有的 commit | 拒绝，建议新目录 clone |
| diverged | 双方各有独有 commit | 拒绝，建议新目录 clone |
| unrelated | 无共同祖先 | 拒绝，建议新目录 clone |
| missing | 远端没有该 ref | 报错，检查 `--ref` |

“ahead”不能简单地当成“我已经有最新代码”：本地多出来的 commit 可能还没发布，也可能
包含和远端不同的实现。为了确保拿到的是 GitHub 上的正确代码，应该 clone 到新目录，
而不是 reset 或强行 checkout。

## 工作树脏

helper 只检查**已跟踪文件**的修改（staged + unstaged），不把未跟踪的结果目录当脏：

```bash
git diff --quiet
git diff --cached --quiet
```

有已跟踪修改时拒绝更新。原因：

- `merge --ff-only` 可能覆盖或冲突用户正在改的代码；
- 训练脚本、配置可能正处于实验中间状态；
- 用户明确要求保护已有工作。

处理方式：

1. 优先 clone 到新目录，保留旧工作树；
2. 或让用户确认后自行 `git stash`/commit，再重新执行 fetch；
3. 不要用 `git checkout --`、`git reset --hard` 清理。

未跟踪目录（`attn_collect_*`、`evaluate_results`、日志等）不会被 helper 删除；如果
fast-forward 需要覆盖同名未跟踪文件，git 会拒绝，这是安全的失败，交给用户处理。

## 非 git 目录

`--repo` 指向的目录存在但不是 git worktree 时，helper 直接拒绝。不要删除或覆盖该目录：

- 选择另一个不存在的路径 clone；
- 或让用户明确旧目录可以迁移/备份后再处理。

## 推荐做法

不确定旧 checkout 是否安全时，直接新 clone：

```bash
python .codex/skills/fastwam-github-fetch/scripts/fetch_repo.py \
  --repo /srv/projects/4D-WAM-clean \
  --phase fetch --execute
```

新目录不影响旧实验，也避免历史分叉和未提交修改的风险。验证通过后，再由用户决定是否
切换工作目录或归档旧 checkout。
