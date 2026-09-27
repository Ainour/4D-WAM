#!/usr/bin/env python3
"""Move oss/project/fastwam experiment results → oss/data/evaluate_results/robotwin."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

DST = Path("/mnt/data/oss/data/evaluate_results/robotwin")
SRC_ATTN = Path("/mnt/data/oss/project/fastwam/attn_collect")
SRC_EVAL = Path("/mnt/data/oss/project/fastwam/evaluate_results/robotwin")
NAS_ROOT = Path("/mnt/data/nas/yangrc/project/FastWAM")


def move_one(src: Path, dst: Path) -> str:
    if not src.exists():
        return "missing"
    if dst.exists():
        try:
            if any(dst.iterdir()):
                return "skip_exists"
        except OSError:
            return "skip_exists"
        try:
            dst.rmdir()
        except OSError:
            shutil.rmtree(dst, ignore_errors=True)
    try:
        os.rename(src, dst)
        return "moved"
    except OSError as e:
        try:
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=False)
                shutil.rmtree(src)
            else:
                shutil.copy2(src, dst)
                src.unlink()
            return f"copied({getattr(e, 'errno', '?')})"
        except Exception as e2:
            return f"FAIL:{e2}"


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    stats = {"moved": 0, "copied": 0, "skip_exists": 0, "fail": 0, "missing": 0, "merged": 0}

    print("=== migrate attn_collect ===", flush=True)
    if SRC_ATTN.is_dir():
        for src in sorted(SRC_ATTN.iterdir()):
            r = move_one(src, DST / src.name)
            print(f"{r:12s} {src.name}", flush=True)
            key = "copied" if r.startswith("copied") else ("fail" if r.startswith("FAIL") else r)
            stats[key] = stats.get(key, 0) + 1

    print("=== migrate evaluate_results/robotwin ===", flush=True)
    if SRC_EVAL.is_dir():
        for src in sorted(SRC_EVAL.iterdir()):
            dst = DST / src.name
            if src.name == "_batch_logs" and dst.exists():
                for f in src.iterdir():
                    t = dst / f.name
                    if t.exists():
                        continue
                    try:
                        os.rename(f, t)
                    except OSError:
                        if f.is_dir():
                            shutil.copytree(f, t)
                        else:
                            shutil.copy2(f, t)
                print(f"{'merged':12s} {src.name}", flush=True)
                stats["merged"] += 1
                continue
            r = move_one(src, dst)
            print(f"{r:12s} {src.name}", flush=True)
            key = "copied" if r.startswith("copied") else ("fail" if r.startswith("FAIL") else r)
            stats[key] = stats.get(key, 0) + 1

    print("=== retarget NAS symlinks → data/evaluate_results/robotwin ===", flush=True)
    for link in sorted(NAS_ROOT.glob("attn_collect_*")):
        if not link.is_symlink():
            continue
        target = DST / link.name
        if not target.exists():
            print(f"skip_no_dst  {link.name}", flush=True)
            continue
        link.unlink()
        link.symlink_to(target)
        print(f"relinked     {link.name}", flush=True)

    # point evaluate_results at data tree (robotwin parent)
    ev = NAS_ROOT / "evaluate_results"
    new_ev = Path("/mnt/data/oss/data/evaluate_results")
    if ev.is_symlink() or not ev.exists():
        if ev.is_symlink() or ev.exists():
            ev.unlink()
        ev.symlink_to(new_ev)
        print(f"relinked     evaluate_results -> {new_ev}", flush=True)

    print("STATS", stats, flush=True)
    print("done", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
