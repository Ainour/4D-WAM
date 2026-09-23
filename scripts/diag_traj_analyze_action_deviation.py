#!/usr/bin/env python3
"""Success-band action deviation curves for fail vs success traj dumps.

Example:
  python scripts/diag_traj_analyze_action_deviation.py \\
    --root /mnt/data/oss/.../traj_diag \\
    --task place_can_basket \\
    --out /tmp/action_deviation
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from fastwam.diagnostics.analyze_lib import (  # noqa: E402
    action_deviation_curve,
    load_task_episodes,
    success_action_band,
    write_json,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    eps = load_task_episodes(args.root, args.task)
    succ = [e for e in eps if e.get("_success")]
    fail = [e for e in eps if not e.get("_success")]
    if not succ:
        raise SystemExit(f"No success episodes under {args.root}/{args.task}")

    mean_a, p10, p90 = success_action_band(succ, n_bins=args.bins)
    progress = np.linspace(0.0, 1.0, args.bins).astype(np.float32)

    succ_curves = np.stack([action_deviation_curve(e, mean_a, args.bins) for e in succ], axis=0)
    fail_curves = (
        np.stack([action_deviation_curve(e, mean_a, args.bins) for e in fail], axis=0)
        if fail
        else np.zeros((0, args.bins), dtype=np.float32)
    )

    out_dir = args.out or (args.root / args.task / "action_deviation")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ossfs cannot seek/finalize zip (same issue as ffmpeg moov). Write npz locally, then copy.
    import tempfile

    fd, tmp_name = tempfile.mkstemp(prefix="traj_curves_", suffix=".npz")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            progress=progress,
            success_mean_action=mean_a,
            success_p10_action=p10,
            success_p90_action=p90,
            success_dev=succ_curves,
            fail_dev=fail_curves,
            success_dev_mean=succ_curves.mean(axis=0) if succ_curves.size else progress * 0,
            fail_dev_mean=fail_curves.mean(axis=0) if fail_curves.size else progress * 0,
        )
        shutil.copy2(tmp_path, out_dir / "curves.npz")
    finally:
        tmp_path.unlink(missing_ok=True)

    # CSV of mean curves
    csv_path = out_dir / "deviation_mean.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["progress", "success_dev_mean", "fail_dev_mean"])
        s_mean = succ_curves.mean(axis=0) if succ_curves.size else np.zeros(args.bins)
        f_mean = fail_curves.mean(axis=0) if fail_curves.size else np.zeros(args.bins)
        for i in range(args.bins):
            w.writerow([f"{progress[i]:.4f}", f"{s_mean[i]:.6f}", f"{f_mean[i]:.6f}"])

    # Optional plot
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        if succ_curves.size:
            ax.plot(progress, succ_curves.mean(0), label="success mean |a-μ|", color="#2ca02c")
            ax.fill_between(
                progress,
                np.percentile(succ_curves, 10, axis=0),
                np.percentile(succ_curves, 90, axis=0),
                color="#2ca02c",
                alpha=0.2,
            )
        if fail_curves.size:
            ax.plot(progress, fail_curves.mean(0), label="fail mean |a-μ|", color="#d62728")
            ax.fill_between(
                progress,
                np.percentile(fail_curves, 10, axis=0),
                np.percentile(fail_curves, 90, axis=0),
                color="#d62728",
                alpha=0.2,
            )
        ax.set_xlabel("episode progress")
        ax.set_ylabel("L2 action deviation from success mean")
        ax.set_title(f"{args.task}: action deviation")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "deviation_curve.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] plot skipped: {e}")

    summary = {
        "task": args.task,
        "n_success": len(succ),
        "n_fail": len(fail),
        "bins": args.bins,
        "out": str(out_dir),
        "fail_minus_success_peak": float(
            (fail_curves.mean(0) - succ_curves.mean(0)).max()
            if fail_curves.size and succ_curves.size
            else float("nan")
        ),
    }
    write_json(out_dir / "summary.json", summary)
    import json

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
