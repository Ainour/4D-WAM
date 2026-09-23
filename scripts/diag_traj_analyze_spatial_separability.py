#!/usr/bin/env python3
"""Success/fail separability probe on process (+ optional A→S attn) features.

Compares tasks (e.g. open_microwave vs place_can_basket): higher AUC means
success/fail are more linearly separable in the dumped features.

Example:
  python scripts/diag_traj_analyze_spatial_separability.py \\
    --root /mnt/data/oss/.../traj_diag \\
    --tasks open_microwave,place_can_basket
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from fastwam.diagnostics.analyze_lib import (  # noqa: E402
    linear_probe_separability,
    load_task_episodes,
    write_json,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--tasks",
        type=str,
        default="open_microwave,place_can_basket",
        help="Comma-separated task names",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--process_only",
        action="store_true",
        help="Ignore linked attn numeric dumps; use EE/gripper/action only",
    )
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_dir = args.out or (args.root / "separability")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for task in tasks:
        eps = load_task_episodes(args.root, task)
        if not eps:
            rows.append({"task": task, "n": 0, "auc": float("nan"), "acc": float("nan"), "note": "empty"})
            continue
        r = linear_probe_separability(eps, prefer_spatial=not args.process_only)
        r["task"] = task
        rows.append(r)
        write_json(out_dir / f"{task}_probe.json", r)

    csv_path = out_dir / "separability.csv"
    keys = sorted({k for row in rows for k in row.keys()})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    summary = {"root": str(args.root), "rows": rows, "csv": str(csv_path)}
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
