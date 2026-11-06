#!/usr/bin/env python3
"""Clone or fast-forward the 4D-WAM code and verify the expected files.

Scope: code retrieval only. This helper does not install dependencies, check
GPU/data/model resources, or start training. It never resets a worktree or
overwrites tracked local changes.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path


DEFAULT_URL = "https://github.com/Ainour/4D-WAM.git"
DEFAULT_REF = "main"
DEFAULT_REMOTE = "4dwam"

DEFAULT_EXPECT = [
    "scripts/train_spatial_decision.sh",
    "configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_position.yaml",
    "configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_strategy.yaml",
    "configs/task/robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_counterfactual.yaml",
    "configs/model/fastwam_yrc_spatial_position.yaml",
    "configs/model/fastwam_yrc_spatial_strategy.yaml",
    "configs/model/fastwam_yrc_spatial_counterfactual.yaml",
    "src/fastwam/models/wan22/yrc_fastwam_spatial_decision.py",
    "src/fastwam/models/wan22/yrc_spatial_decision.py",
    "src/fastwam/yrc_runtime.py",
]

SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def run_git(repo, *args, check=True):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def git_out(repo, *args, check=True):
    return run_git(repo, *args, check=check).stdout.strip()


def git_ok(repo, *args):
    return run_git(repo, *args, check=False).returncode == 0


def is_git(repo):
    return git_ok(repo, "rev-parse", "--is-inside-work-tree")


def current_branch(repo):
    return git_out(repo, "rev-parse", "--abbrev-ref", "HEAD")


def head(repo):
    return git_out(repo, "rev-parse", "HEAD")


def tracked_dirty(repo):
    staged = git_out(repo, "diff", "--cached", "--name-only")
    unstaged = git_out(repo, "diff", "--name-only")
    return bool(staged or unstaged), staged.splitlines(), unstaged.splitlines()


def ensure_remote(repo, remote, url, allow_set_url):
    """Return a remote name for url, reusing an existing matching remote."""
    existing = git_out(repo, "remote", "get-url", remote, check=False)
    if existing == url:
        print(f"[remote] {remote} -> {url}")
        return remote

    for name in git_out(repo, "remote").splitlines():
        candidate = git_out(repo, "remote", "get-url", name, check=False)
        if candidate == url:
            print(f"[remote] reusing existing remote {name} -> {url}")
            return name

    if not existing:
        result = run_git(repo, "remote", "add", remote, url, check=False)
        if result.returncode != 0:
            raise SystemExit(result.stderr.strip() or f"cannot add remote {remote}")
        print(f"[remote] added {remote} -> {url}")
        return remote

    if not allow_set_url:
        raise SystemExit(
            f"remote {remote} points to {existing}, expected {url}; "
            "choose another --remote or pass --set-url after confirming"
        )
    result = run_git(repo, "remote", "set-url", remote, url, check=False)
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"cannot update remote {remote}")
    print(f"[remote] {remote} -> {url}")
    return remote


def fetch_ref(repo, url, ref):
    result = run_git(repo, "fetch", "--quiet", url, ref, check=False)
    if result.returncode != 0:
        return None, result.stderr.strip()
    return git_out(repo, "rev-parse", "FETCH_HEAD"), ""


def is_ancestor(repo, older, newer):
    return run_git(repo, "merge-base", "--is-ancestor", older, newer, check=False).returncode == 0


def relation(repo, local_sha, remote_sha):
    if remote_sha is None:
        return "missing"
    if local_sha == remote_sha:
        return "equal"
    if is_ancestor(repo, local_sha, remote_sha):
        return "behind"
    if is_ancestor(repo, remote_sha, local_sha):
        return "ahead"
    if run_git(repo, "merge-base", local_sha, remote_sha, check=False).returncode == 0:
        return "diverged"
    return "unrelated"


def ls_remote(url, ref):
    """Return the remote commit for a branch, tag, or commit-ish, or ''."""
    for candidate in (f"refs/heads/{ref}", f"refs/tags/{ref}"):
        result = subprocess.run(
            ["git", "ls-remote", url, candidate],
            check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.split()[0]
    if SHA_RE.match(ref):
        return ref
    return ""


def missing_files(repo, expect):
    return [path for path in expect if not (Path(repo) / path).is_file()]


def print_missing(repo, expect):
    missing = missing_files(repo, expect)
    if missing:
        print("[verify] missing expected files:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
    else:
        print(f"[verify] all {len(expect)} expected files present")
    return missing


def phase_status(repo, url, ref, remote, expect):
    print(f"[status] path   = {Path(repo).resolve()}")
    if not Path(repo).exists():
        print("[status] state  = missing")
        print("[status] next   = fetch --execute will clone")
        print(f"[status] would run: git clone --branch {ref} {url} {repo}")
        return
    if not is_git(repo):
        print("[status] state  = exists but is not a git worktree")
        print("[status] next   = choose a new --repo path; do not overwrite this directory")
        return

    print(f"[status] state  = git worktree")
    print(f"[status] branch = {current_branch(repo)}")
    print(f"[status] HEAD   = {head(repo)}")
    print("[status] remotes:")
    print(git_out(repo, "remote", "-v"))

    dirty, staged, unstaged = tracked_dirty(repo)
    print(f"[status] tracked changes = {len(staged) + len(unstaged)} (staged={len(staged)})")
    if dirty:
        print("[status] next   = dirty worktree; fetch will refuse. Use a new directory.")

    remote_sha, error = fetch_ref(repo, url, ref)
    if error:
        print(f"[status] target {url} ({ref}) unreachable: {error.splitlines()[-1]}")
    else:
        print(f"[status] target {url} ({ref}) = {remote_sha or '(missing ref)'}")
        print(f"[status] relation = {relation(repo, head(repo), remote_sha)}")

    missing = missing_files(repo, expect)
    print(f"[status] expected files present = {len(expect) - len(missing)}/{len(expect)}")
    for path in missing:
        print(f"  - missing {path}")


def phase_fetch(repo, url, ref, remote, execute, allow_set_url, expect):
    if not Path(repo).exists():
        parent = Path(repo).parent
        if not parent.exists():
            print(f"[fetch] parent will be created: {parent}")
        if SHA_RE.match(ref):
            commands = [
                ["git", "clone", url, str(repo)],
                ["git", "-C", str(repo), "checkout", ref],
            ]
        else:
            commands = [["git", "clone", "--branch", ref, url, str(repo)]]
        for command in commands:
            print("[fetch] " + shlex.join(command))
        if not execute:
            print("[fetch] dry run; add --execute to clone")
            return
        parent.mkdir(parents=True, exist_ok=True)
        for command in commands:
            result = subprocess.run(command, text=True)
            if result.returncode != 0:
                raise SystemExit("clone failed")
        verify_after(repo, expect)
        return

    if not is_git(repo):
        raise SystemExit(
            f"{repo} exists but is not a git worktree; choose a new --repo path "
            "instead of deleting or overwriting it"
        )

    dirty, staged, unstaged = tracked_dirty(repo)
    ensure_remote(repo, remote, url, allow_set_url)
    local_before = head(repo)
    print(f"[fetch] local before = {local_before}")

    remote_sha, error = fetch_ref(repo, url, ref)
    if error:
        raise SystemExit(f"cannot fetch {url} ({ref}): {error.splitlines()[-1]}")
    if remote_sha is None:
        raise SystemExit(f"ref not found: {ref}")
    print(f"[fetch] remote       = {remote_sha}")

    relation_name = relation(repo, local_before, remote_sha)
    print(f"[fetch] relation     = {relation_name}")

    if relation_name == "equal":
        print("[fetch] already up to date")
        if dirty:
            print("[fetch] warning: worktree has tracked changes; commit/content may differ")
        verify_after(repo, expect)
        return

    if dirty:
        raise SystemExit(
            "worktree has tracked changes; refusing to update:\n"
            + "\n".join(f"  M {name}" for name in (staged + unstaged)[:20])
            + "\nUse a new --repo path to get a clean checkout."
        )

    if relation_name == "behind":
        command = ["git", "-C", str(repo), "merge", "--ff-only", remote_sha]
        print("[fetch] " + shlex.join(command))
        if not execute:
            print("[fetch] dry run; add --execute to fast-forward")
            return
        result = subprocess.run(command, text=True)
        if result.returncode != 0:
            raise SystemExit("fast-forward failed; use a new --repo path")
        verify_after(repo, expect)
        return
    if relation_name == "ahead":
        raise SystemExit(
            "local checkout has commits that are not on the remote; refusing to "
            "overwrite or merge. Clone into a new directory to get the correct code."
        )
    raise SystemExit(
        f"histories are {relation_name}; a clean fast-forward is impossible. "
        "Clone into a new directory; do not reset the current worktree."
    )


def verify_after(repo, expect):
    print(f"[verify] HEAD = {head(repo)}")
    if not expect:
        return
    missing = print_missing(repo, expect)
    if missing:
        raise SystemExit("fetched code is missing expected files")


def phase_verify(repo, url, ref, expect, expect_commit):
    if not Path(repo).exists():
        raise SystemExit(f"{repo} does not exist")
    if not is_git(repo):
        raise SystemExit(f"{repo} is not a git worktree")

    local_sha = head(repo)
    print(f"[verify] path   = {Path(repo).resolve()}")
    print(f"[verify] branch = {current_branch(repo)}")
    print(f"[verify] HEAD   = {local_sha}")
    print(f"[verify] commit = {git_out(repo, 'log', '-1', '--pretty=%s')}")

    if expect_commit:
        if not local_sha.startswith(expect_commit.lower()):
            raise SystemExit(
                f"HEAD {local_sha} does not match expected commit {expect_commit}"
            )
        print(f"[verify] expected commit matched: {expect_commit}")

    remote_sha = ls_remote(url, ref)
    if remote_sha:
        print(f"[verify] remote {ref} = {remote_sha}")
        if not expect_commit and remote_sha != local_sha:
            print("[verify] warning: local HEAD differs from the current remote ref")
    else:
        print(f"[verify] remote {ref} = (not a branch/tag or unreachable)")

    missing = print_missing(repo, expect) if expect else []
    if missing:
        raise SystemExit(f"missing {len(missing)} expected file(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--phase", choices=("status", "fetch", "verify"), required=True)
    parser.add_argument("--execute", action="store_true", help="actually clone/fetch/merge")
    parser.add_argument("--set-url", action="store_true", help="allow changing an existing remote URL")
    parser.add_argument("--expect", action="append", default=[])
    parser.add_argument("--expect-commit")
    parser.add_argument("--skip-default-expect", action="store_true")
    args = parser.parse_args()

    repo = Path(args.repo)
    expected = ([] if args.skip_default_expect else list(DEFAULT_EXPECT)) + args.expect
    if args.phase == "status":
        phase_status(repo, args.url, args.ref, args.remote, expected)
    elif args.phase == "fetch":
        phase_fetch(
            repo, args.url, args.ref, args.remote, args.execute, args.set_url,
            expected,
        )
    else:
        phase_verify(repo, args.url, args.ref, expected, args.expect_commit)


if __name__ == "__main__":
    main()
