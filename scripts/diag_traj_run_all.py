#!/usr/bin/env python3
"""Run all traj offline analyses for one or more tasks."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--tasks",
        type=str,
        default="open_microwave,place_can_basket",
    )
    args = ap.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    py = sys.executable
    for task in tasks:
        subprocess.check_call(
            [
                py,
                str(ROOT / "scripts/diag_traj_analyze_fail_stages.py"),
                "--root",
                str(args.root),
                "--task",
                task,
            ]
        )
        subprocess.check_call(
            [
                py,
                str(ROOT / "scripts/diag_traj_analyze_action_deviation.py"),
                "--root",
                str(args.root),
                "--task",
                task,
            ]
        )

    subprocess.check_call(
        [
            py,
            str(ROOT / "scripts/diag_traj_analyze_spatial_separability.py"),
            "--root",
            str(args.root),
            "--tasks",
            ",".join(tasks),
        ]
    )
    print(f"Done. Analyses under {args.root}")


if __name__ == "__main__":
    main()
