#!/usr/bin/env python3
"""Audit per-task RoboTwin success evidence for independent vs borrowed spatial attention.

This is observational: model families differ in more than attention routing.
Only completed summary.csv files are considered; the corrected grid-middle run
is kept separate from the older, misconfigured evaluation tag.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

TASKS = (
    "hanging_mug", "move_stapler_pad", "open_microwave",
    "place_can_basket", "turn_switch",
)
TAGS = {
    "gridpool_independent": "mix5_anticollapse_grid_pool_step118005",
    "as_copy_grid": "mix5_as_copy_grid_step118005",
    "as_copy_perceiver": "mix5_as_copy_perceiver_step118005",
    "as_copy_middle_exact": "mix5_as_copy_grid_middle_layers6_15_step118005",
    "as_copy_all_preserve_mass": "mix5_as_copy_grid_all_preserve_mass_step118005",
    "conv_spatial_independent": "mix5_conv_spatial_future_step118005",
    "raw_omega_independent": "mix5_raw_omega_future_step118005",
    "video_guided_direct": "mix5_video_guided_raw_omega_direct_step118005",
}
COMPARISONS = (
    ("as_copy_grid", "gridpool_independent"),
    ("as_copy_perceiver", "gridpool_independent"),
    ("as_copy_middle_exact", "gridpool_independent"),
    ("as_copy_all_preserve_mass", "gridpool_independent"),
    ("conv_spatial_independent", "gridpool_independent"),
    ("raw_omega_independent", "gridpool_independent"),
    ("video_guided_direct", "gridpool_independent"),
)


def _config_metadata(run: Path, task: str) -> tuple[int | None, int | None]:
    config = run / f"eval_config_{task}.yaml"
    if not config.is_file():
        return None, None
    content = config.read_text(encoding="utf-8")
    episodes = re.search(r"(?m)^\s*eval_num_episodes:\s*(\d+)", content)
    seed = re.search(r"(?m)^\s*seed:\s*(\d+)", content)
    return (int(episodes.group(1)) if episodes else None,
            int(seed.group(1)) if seed else None)


def collect(root: Path) -> list[dict[str, str | float | int | None]]:
    records = []
    for model, tag in TAGS.items():
        by_task: dict[str, tuple[Path, dict[str, str]]] = {}
        for summary in sorted((root / tag).glob("*/summary.csv")):
            with summary.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    task = row.get("task_name")
                    if task in TASKS:
                        by_task[task] = (summary.parent, row)
        for task in TASKS:
            if task not in by_task:
                continue
            run, row = by_task[task]
            episodes, seed = _config_metadata(run, task)
            records.append({
                "model": model,
                "tag": tag,
                "task": task,
                "clean": float(row["clean_success_rate"]),
                "randomized": float(row["random_success_rate"]),
                "episodes_per_condition": episodes,
                "seed": seed,
                "run": str(run),
            })
    return records


def compare(rows: list[dict]) -> list[dict]:
    indexed = {(row["model"], row["task"]): row for row in rows}
    output = []
    for left_model, right_model in COMPARISONS:
        for task in TASKS:
            left = indexed.get((left_model, task))
            right = indexed.get((right_model, task))
            if left is None or right is None:
                continue
            for condition in ("clean", "randomized"):
                p_left, p_right = float(left[condition]), float(right[condition])
                n_left, n_right = left["episodes_per_condition"], right["episodes_per_condition"]
                se = None
                if n_left and n_right:
                    se = math.sqrt(p_left * (1 - p_left) / n_left
                                   + p_right * (1 - p_right) / n_right)
                output.append({
                    "left": left_model,
                    "right": right_model,
                    "task": task,
                    "condition": condition,
                    "left_rate": p_left,
                    "right_rate": p_right,
                    "delta_pp": 100 * (p_left - p_right),
                    "approx_95ci_low_pp": None if se is None else 100 * (p_left - p_right - 1.96 * se),
                    "approx_95ci_high_pp": None if se is None else 100 * (p_left - p_right + 1.96 * se),
                    "left_n": n_left,
                    "right_n": n_right,
                })
    return output


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path,
                        default=Path("/mnt/data/oss/data/evaluate_results/robotwin"))
    parser.add_argument("--output", type=Path,
                        default=Path("diag_out/spatial_borrow_hypothesis_20261023"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = collect(args.results_root)
    deltas = compare(records)
    _write_csv(args.output / "success_matrix.csv", records)
    _write_csv(args.output / "pairwise_deltas.csv", deltas)
    print(f"{len(records)} task-level rows, {len(deltas)} pairwise condition rows")
    for row in deltas:
        if row["left"] == "as_copy_grid":
            print(f"{row['task']:20s} {row['condition']:10s} "
                  f"copy-grid − independent = {row['delta_pp']:+.0f} pp "
                  f"(rough 95% CI {row['approx_95ci_low_pp']:+.1f},"
                  f"{row['approx_95ci_high_pp']:+.1f})")


if __name__ == "__main__":
    main()
