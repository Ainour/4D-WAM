#!/usr/bin/env python3
"""Plot completed five-task RoboTwin results for the two Oct-2026 AS-copy runs."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluate_results" / "robotwin"
OUT = ROOT / "reports" / "as_copy_method_comparison_20261016"
TASKS = ["hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch"]
METHODS = {
    "AS-copy grid-middle": "mix5_as_copy_grid_middle_step118005",
    "AS-copy perceiver": "mix5_as_copy_perceiver_step118005",
}
METRICS = {"clean": "clean_success_rate", "randomized": "random_success_rate"}


def load_method(tag: str) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = {}
    for summary in (RESULTS / tag).glob("*/summary.csv"):
        with summary.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                task = row["task_name"]
                if task in TASKS:
                    found[task] = {
                        "clean": float(row["clean_success_rate"]),
                        "randomized": float(row["random_success_rate"]),
                    }
    missing = set(TASKS) - set(found)
    if missing:
        raise RuntimeError(f"{tag} missing task summaries: {sorted(missing)}")
    return found


def main() -> None:
    data = {name: load_method(tag) for name, tag in METHODS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["task", "condition", *METHODS.keys(), "grid_middle_minus_perceiver_pp"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for task in TASKS:
            for condition in METRICS:
                a = data["AS-copy grid-middle"][task][condition]
                b = data["AS-copy perceiver"][task][condition]
                writer.writerow({
                    "task": task,
                    "condition": condition,
                    "AS-copy grid-middle": f"{a:.4f}",
                    "AS-copy perceiver": f"{b:.4f}",
                    "grid_middle_minus_perceiver_pp": f"{(a-b)*100:.1f}",
                })

    colors = ["#3478bf", "#ef8a32"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1, .85]})
    x = np.arange(len(TASKS))
    width = 0.34
    short = ["Hanging\nmug", "Move\nstapler", "Open\nmicrowave", "Place can\nbasket", "Turn\nswitch"]
    for ax, cond, title in zip(axes[:2], ("clean", "randomized"), ("Clean", "Randomized")):
        for i, name in enumerate(METHODS):
            values = [data[name][task][cond] * 100 for task in TASKS]
            bars = ax.bar(x + (i - .5) * width, values, width, label=name, color=colors[i])
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xticks(x, short)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Success rate (%)")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)

    ax = axes[2]
    means = [
        np.mean([data[name][task][cond] for task in TASKS for cond in METRICS]) * 100
        for name in METHODS
    ]
    bars = ax.bar([0, 1], means, color=colors, width=.56)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=11, weight="bold")
    ax.set_xticks([0, 1], ["Grid-middle", "Perceiver"], rotation=15)
    ax.set_ylim(0, 100)
    ax.set_title("Macro average\n(5 tasks × 2 conditions)", fontsize=13, weight="bold")
    ax.set_ylabel("Success rate (%)")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.suptitle("AS-copy variants · step 118005 · 5 RoboTwin tasks", fontsize=16, weight="bold")
    fig.text(.5, .015, "Each bar is the reported success rate for that task/condition. Macro average weights all 10 cells equally.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, .05, 1, .93))
    fig.savefig(OUT / "success_rate_comparison.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / "success_rate_comparison.svg", bbox_inches="tight")
    plt.close(fig)

    clean_delta = np.mean([data["AS-copy grid-middle"][t]["clean"] - data["AS-copy perceiver"][t]["clean"] for t in TASKS]) * 100
    random_delta = np.mean([data["AS-copy grid-middle"][t]["randomized"] - data["AS-copy perceiver"][t]["randomized"] for t in TASKS]) * 100
    with (OUT / "README.md").open("w", encoding="utf-8") as f:
        f.write("# AS-copy variants: completed five-task comparison\n\n")
        f.write("Compared `mix5_as_copy_grid_middle_step118005` and `mix5_as_copy_perceiver_step118005`; all five task summaries were found for both runs.\n\n")
        f.write(f"- Grid-middle minus Perceiver, clean macro-average: **{clean_delta:+.1f} percentage points**.\n")
        f.write(f"- Grid-middle minus Perceiver, randomized macro-average: **{random_delta:+.1f} percentage points**.\n")
        f.write(f"- Overall 10-cell macro averages: grid-middle **{means[0]:.1f}%**, Perceiver **{means[1]:.1f}%**.\n\n")
        f.write("The variants trade wins across task/condition pairs; the overall difference is small and should not be treated as statistically conclusive without paired-seed uncertainty analysis. See `comparison.csv` for exact values.\n")
    print(f"wrote {OUT / 'success_rate_comparison.png'}")
    print(f"macro averages: grid-middle={means[0]:.2f}% perceiver={means[1]:.2f}%")


if __name__ == "__main__":
    main()
