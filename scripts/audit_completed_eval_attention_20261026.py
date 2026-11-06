#!/usr/bin/env python3
"""Match completed RoboTwin evaluation checkpoints to attention figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("/mnt/data/oss/data/evaluate_results/robotwin")
OUT = ROOT / "diag_out/completed_eval_attention_20261026"
TASKS = {"hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch"}


def figure_index(manifest_path: Path) -> dict[str, tuple[str, str]]:
    if not manifest_path.is_file():
        return {}
    index = {}
    for item in json.loads(manifest_path.read_text(encoding="utf-8")):
        figures = item.get("figures", [])
        if item.get("checkpoint") and figures:
            image = manifest_path.parent / figures[0]["image"]
            if image.is_file():
                index[item["checkpoint"]] = (item["model"], str(manifest_path.parent))
    return index


def main() -> None:
    old = figure_index(ROOT / "diag_out/selected_action_attention_20261023/manifest.json")
    as_route_summary = ROOT / "diag_out/full_layer_attention_20261017/as_route/summary.json"
    as_route_figures = ROOT / "diag_out/selected_action_attention_20261023/as_route"
    if as_route_summary.is_file() and any(as_route_figures.glob("*.png")):
        checkpoint = json.loads(as_route_summary.read_text(encoding="utf-8"))["ckpt"]
        old[checkpoint] = ("as_route", str(as_route_figures))
    new = figure_index(OUT / "rendered/manifest.json")
    captures = {}
    for summary in (OUT / "captures").glob("*/summary.json"):
        data = json.loads(summary.read_text(encoding="utf-8"))
        captures[data["ckpt"]] = str(summary.parent)
    preserve = ROOT / "diag_out/spatial_borrow_hypothesis_20261023/preserve_mass_task_captures/summary.json"
    if preserve.is_file():
        data = json.loads(preserve.read_text(encoding="utf-8"))
        captures[data["ckpt"]] = str(preserve.parent)

    rows = []
    for tag in sorted(RESULTS.glob("mix5_*")):
        if not tag.is_dir():
            continue
        by_task = {}
        for summary in sorted(tag.glob("*/summary.csv")):
            with summary.open(newline="", encoding="utf-8") as handle:
                for result in csv.DictReader(handle):
                    task = result.get("task_name")
                    config = summary.parent / f"eval_config_{task}.yaml"
                    if (task not in TASKS or not config.is_file()
                            or not result.get("clean_success_rate")
                            or not result.get("random_success_rate")):
                        continue
                    by_task[task] = config
        if len(by_task) < 3:
            continue
        config_path = by_task.get("hanging_mug") or next(iter(by_task.values()))
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        checkpoint = str(config["ckpt"])
        if checkpoint in new:
            status, label, location = "new_rendered", *new[checkpoint]
        elif checkpoint in old:
            status, label, location = "existing_rendered", *old[checkpoint]
        elif checkpoint in captures:
            status, label, location = "captured_unrendered", "", captures[checkpoint]
        else:
            status, label, location = "missing", "", ""
        note = ""
        if tag.name == "mix5_as_copy_grid_middle_step118005":
            note = "old evaluation used default copy layers; exclude from matched comparison"
        rows.append({
            "eval_tag": tag.name,
            "completed_tasks": len(by_task),
            "checkpoint": checkpoint,
            "visual_status": status,
            "visual_label": label,
            "visual_location": location,
            "eval_config": str(config_path),
            "note": note,
        })
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "audit.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row["visual_status"]] = counts.get(row["visual_status"], 0) + 1
    print(f"{len(rows)} evaluation tags: {counts}; {path}")
    for row in rows:
        if row["visual_status"] == "missing":
            print("MISSING", row["eval_tag"], row["checkpoint"])


if __name__ == "__main__":
    main()
