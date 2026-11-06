#!/usr/bin/env python3
"""Summarize paired one-patch raw Omega position-shift rollouts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from analyze_attention_counterfactual import load_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing identity/ and shifted conditions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline, baseline_meta, baseline_path = load_episode(args.root / "identity")
    rows = []
    for condition in ("right_1", "left_1", "down_1", "up_1"):
        actions, meta, path = load_episode(args.root / condition)
        if int(meta["seed"]) != int(baseline_meta["seed"]):
            raise ValueError(
                f"Seed mismatch for {condition}: {meta['seed']} vs {baseline_meta['seed']}"
            )
        count = min(len(baseline), len(actions))
        delta = actions[:count] - baseline[:count]
        dim = delta.shape[1]
        arm_dims = [index for index in range(dim) if index not in {6, 13}]
        grip_dims = [index for index in (6, 13) if index < dim]
        action_rmse = float(np.sqrt(np.mean(delta ** 2)))
        base_rms = float(np.sqrt(np.mean(baseline[:count] ** 2)))
        rows.append({
            "condition": condition,
            "paired_steps_first_chunk": count,
            "action_rmse": action_rmse,
            "normalized_action_rmse": action_rmse / max(base_rms, 1e-12),
            "arm_rmse": float(np.sqrt(np.mean(delta[:, arm_dims] ** 2))),
            "gripper_rmse": float(np.sqrt(np.mean(delta[:, grip_dims] ** 2))) if grip_dims else float("nan"),
            "max_abs_action_delta": float(np.max(np.abs(delta))),
            "identity_success": bool(baseline_meta["success"]),
            "shifted_success": bool(meta["success"]),
            "simulator_seed": int(meta["seed"]),
            "identity_trajectory": str(baseline_path),
            "shifted_trajectory": str(path),
            "attention_dir": str(args.root / condition / "attn"),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Raw Omega one-patch position-shift diagnostic",
        "",
        f"Task seed: `{baseline_meta['seed']}`; identity success: **{baseline_meta['success']}**.",
        "",
        "First action chunk is the strict same-observation comparison. One rollout per condition is screening evidence only.",
        "",
        "| shift | first-chunk action RMSE | normalized RMSE | arm RMSE | gripper RMSE | shifted success | attention maps |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['condition']} | {row['action_rmse']:.6f} | "
            f"{row['normalized_action_rmse']:.4f} | {row['arm_rmse']:.6f} | "
            f"{row['gripper_rmse']:.6f} | {int(row['shifted_success'])} | "
            f"`{row['attention_dir']}` |"
        )
    lines.extend([
        "",
        "A larger normalized action RMSE means the checkpoint is more sensitive to this controlled position reassignment. It does not indicate that the changed action is better.",
        "",
    ])
    args.output.with_name("REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output} and {args.output.with_name('REPORT.md')}")


if __name__ == "__main__":
    main()
