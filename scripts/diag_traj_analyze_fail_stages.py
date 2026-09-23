#!/usr/bin/env python3
"""Fail-stage histogram from traj dumps.

Example:
  python scripts/diag_traj_analyze_fail_stages.py \\
    --root /mnt/data/oss/.../traj_diag \\
    --task open_microwave \\
    --out /tmp/fail_stage_hist.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from fastwam.diagnostics.analyze_lib import load_task_episodes, write_json  # noqa: E402
from fastwam.diagnostics.stages import (  # noqa: E402
    STAGE_NAMES,
    first_deviant_stage,
    label_stages,
    success_stage_p90,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="FASTWAM_TRAJ_DIAG_DIR root")
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--out", type=Path, default=None, help="CSV path (default: <root>/<task>/fail_stage_hist.csv)")
    ap.add_argument("--margin", type=float, default=1.05)
    args = ap.parse_args()

    eps = load_task_episodes(args.root, args.task)
    succ = [e for e in eps if e.get("_success")]
    fail = [e for e in eps if not e.get("_success")]
    if not succ or not fail:
        summary = {
            "task": args.task,
            "n_success": len(succ),
            "n_fail": len(fail),
            "fail_stage_counts": {k: 0 for k in STAGE_NAMES},
            "note": "need both success and fail episodes; skipped",
        }
        out = args.out or (args.root / args.task / "fail_stage_hist.json")
        write_json(out if out.suffix == ".json" else out.with_suffix(".json"), summary)
        print(json_dumps(summary))
        return

    p90 = success_stage_p90(succ)
    rows = []
    hist = Counter()
    for ep in fail:
        sid, name, feat = first_deviant_stage(ep, p90, margin=args.margin)
        hist[name] += 1
        stages = label_stages(ep["ee_speed"], ep["gripper_mean"], ep["gripper_delta"])
        rows.append(
            {
                "episode_dir": ep.get("_dir", ""),
                "fail_stage_id": sid,
                "fail_stage": name,
                "n_steps": int(ep["t"].shape[0]),
                "stage_hist": ",".join(str(int((stages == i).sum())) for i in range(len(STAGE_NAMES))),
                "feat": ",".join(f"{x:.5f}" for x in feat.tolist()),
            }
        )

    out = args.out or (args.root / args.task / "fail_stage_hist.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "task": args.task,
        "n_success": len(succ),
        "n_fail": len(fail),
        "fail_stage_counts": {k: int(hist.get(k, 0)) for k in STAGE_NAMES},
        "csv": str(out),
    }
    write_json(out.with_suffix(".json"), summary)
    print(json_dumps(summary))


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
