#!/usr/bin/env python3
"""Summarize paired first-plan action effects from attention interventions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_episode(condition_dir: Path) -> tuple[np.ndarray, dict, Path]:
    candidates = sorted(condition_dir.glob("**/traj.npz"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one trajectory under {condition_dir}, found {len(candidates)}")
    path = candidates[0]
    with np.load(path) as data:
        actions = np.asarray(data["action"], dtype=np.float64)
        is_replan = np.asarray(data["is_replan"], dtype=bool)
    with open(path.with_name("meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    starts = np.flatnonzero(is_replan)
    if starts.size == 0 or starts[0] != 0:
        raise ValueError(f"No first replan actions in {path}")
    stop = int(starts[1]) if starts.size > 1 else len(actions)
    return actions[:stop], meta, path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing none/ and intervention dirs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        default="none",
        help="Reference condition directory (for example none or attn_identity)",
    )
    args = parser.parse_args()

    base, base_meta, base_path = load_episode(args.root / args.baseline)
    rows = []
    for condition_dir in sorted(
        p for p in args.root.iterdir() if p.is_dir() and p.name != args.baseline
    ):
        action, meta, path = load_episode(condition_dir)
        n = min(len(base), len(action))
        delta = action[:n] - base[:n]
        dims = delta.shape[1]
        arm_idx = [i for i in range(dims) if i not in {6, 13}]
        grip_idx = [i for i in (6, 13) if i < dims]
        base_scale = float(np.sqrt(np.mean(base[:n] ** 2)))
        rows.append({
            "condition": condition_dir.name,
            "baseline_condition": args.baseline,
            "paired_steps": n,
            "action_rmse": float(np.sqrt(np.mean(delta ** 2))),
            "normalized_action_rmse": float(np.sqrt(np.mean(delta ** 2)) / max(base_scale, 1e-12)),
            "arm_rmse": float(np.sqrt(np.mean(delta[:, arm_idx] ** 2))) if arm_idx else float("nan"),
            "gripper_rmse": float(np.sqrt(np.mean(delta[:, grip_idx] ** 2))) if grip_idx else float("nan"),
            "action_max_abs": float(np.max(np.abs(delta))),
            "success": bool(meta["success"]),
            "baseline_success": bool(base_meta["success"]),
            "seed": int(meta["seed"]),
            "same_seed": int(meta["seed"]) == int(base_meta["seed"]),
            "trajectory": str(path),
            "baseline_trajectory": str(base_path),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["condition"])
        writer.writeheader()
        writer.writerows(rows)
    by_name = {row["condition"]: row for row in rows}
    selectivity = []
    for modality in ("video", "spatial", "action"):
        top = by_name.get(f"attn_remove_top_{modality}")
        random = by_name.get(f"attn_remove_random_{modality}")
        if top and random:
            selectivity.append({
                "modality": modality,
                "top_action_rmse": top["action_rmse"],
                "random_action_rmse": random["action_rmse"],
                "necessity_selectivity_rmse": top["action_rmse"] - random["action_rmse"],
                "top_random_effect_ratio": top["action_rmse"] / max(random["action_rmse"], 1e-12),
                "top_success": top["success"],
                "random_success": random["success"],
            })
    selectivity_path = args.output.with_name("paired_selectivity.csv")
    with open(selectivity_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selectivity[0]) if selectivity else ["modality"])
        writer.writeheader()
        writer.writerows(selectivity)
    report = ["# Paired attention counterfactual pilot", "",
              f"Reference condition: `{args.baseline}`.", "",
              f"Baseline success: {base_meta['success']}; simulator seed: {base_meta['seed']}.", "",
              "Only the first action chunk is a strict same-observation comparison.", "",
              "| modality | top RMSE | random RMSE | top/random | top success | random success |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in selectivity:
        report.append(
            f"| {row['modality']} | {row['top_action_rmse']:.6f} | "
            f"{row['random_action_rmse']:.6f} | {row['top_random_effect_ratio']:.2f}× | "
            f"{int(row['top_success'])} | {int(row['random_success'])} |"
        )
    args.output.with_name("REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
