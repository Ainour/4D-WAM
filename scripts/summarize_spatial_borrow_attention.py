#!/usr/bin/env python3
"""Summarize one-frame, task-matched A→V / A→S captures for three routes.

The copied source mass is separate from native A→S key mass; it is not added to
the video softmax mass. These captures are descriptive, not rollout outcomes.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diag_out/spatial_borrow_hypothesis_20261023"
TASKS = ("hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch")
LAYERS = (0, 6, 7, 9, 12, 15, 19, 20, 28, 29)
GRID_OLD = ROOT / "diag_out/gridpool_direct_attention_20261022_hanging_mug"
GRID_NEW = OUT / "gridpool_task_captures"
COPY = ROOT / "diag_out/as_copy_grid_step118005_all_layers_true3cam_20261014"
PRESERVE = OUT / "preserve_mass_task_captures"


def find_json(base: Path, task: str, layer: int) -> Path:
    matches = list((base / task).glob(f"**/projection_v2/numeric/*step09_layer{layer:02d}_avg.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {task} layer {layer} in {base}; found {matches}")
    return matches[0]


def main() -> None:
    rows = []
    for model in ("gridpool_independent", "as_copy_grid", "as_copy_all_preserve_mass"):
        for task in TASKS:
            if model == "gridpool_independent":
                base = GRID_OLD if task == "hanging_mug" else GRID_NEW
            else:
                base = COPY if model == "as_copy_grid" else PRESERVE
            for layer in LAYERS:
                path = find_json(base, task, layer)
                data = json.loads(path.read_text())
                metrics = data["metrics"]["all"]
                camera = metrics["video_region_mass"]
                copied = data.get("as_copy_validation", {}).get("groups", {}).get("all", {})
                rows.append({
                    "model": model,
                    "task": task,
                    "layer": layer,
                    "video_native_mass": metrics["video"]["mass"],
                    "spatial_native_mass": metrics["spatial_projected"]["mass"],
                    "copied_head_video_source_mass": copied.get("source_mass", "") if model == "as_copy_grid" else "",
                    "preserved_spatial_mass": copied.get("source_mass", "") if model == "as_copy_all_preserve_mass" else "",
                    "video_head_fraction": camera["head"] / max(metrics["video"]["mass"], 1e-12),
                    "video_left_fraction": camera["left_wrist"] / max(metrics["video"]["mass"], 1e-12),
                    "video_right_fraction": camera["right_wrist"] / max(metrics["video"]["mass"], 1e-12),
                    "source_json": str(path),
                })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "attention_layer_samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for model in ("gridpool_independent", "as_copy_grid", "as_copy_all_preserve_mass"):
        for task in TASKS:
            subset = [r for r in rows if r["model"] == model and r["task"] == task]
            def avg(key):
                values = [float(r[key]) for r in subset if r[key] != ""]
                return sum(values) / len(values) if values else float("nan")
            print(f"{model:21} {task:19} video={avg('video_native_mass'):.3f} "
                  f"spatial_native={avg('spatial_native_mass'):.3f} "
                  f"copied_source={avg('copied_head_video_source_mass'):.3f} "
                  f"preserved_spatial_mass={avg('preserved_spatial_mass'):.3f} "
                  f"video_head_fraction={avg('video_head_fraction'):.3f}")


if __name__ == "__main__":
    main()
