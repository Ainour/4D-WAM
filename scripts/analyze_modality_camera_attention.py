#!/usr/bin/env python3
"""Summarize action-query modality and per-camera attention in saved dumps."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


GROUPS = ("all", "early", "middle", "late")
CAMERAS = ("head", "left_wrist", "right_wrist")


def read_record(path: Path, model: str) -> list[dict]:
    meta = json.loads(path.read_text())
    npz_path = path.with_suffix(".npz")
    with np.load(npz_path) as data:
        attn = np.asarray(data["action_to_key"], dtype=np.float64)
        order = [str(x) for x in data["key_order"]]
        lens = [int(x) for x in data["key_lens"]]
    if attn.ndim != 2 or len(order) != len(lens) or attn.shape[1] != sum(lens):
        raise ValueError(f"Bad attention/key dimensions in {npz_path}")
    starts, cursor = {}, 0
    for name, length in zip(order, lens):
        starts[name] = (cursor, cursor + length)
        cursor += length
    if "video" not in starts or starts["video"][1] - starts["video"][0] != 120:
        raise ValueError(f"Expected 120 video tokens (80 head + 20 + 20), got {lens}")

    model_dir = path.parents[4]
    task = path.relative_to(model_dir).parts[0]
    layer, step = int(meta["layer_idx"]), int(meta["step_idx"])
    v0, v1 = starts["video"]
    rows = []
    for group in GROUPS:
        q0, q1 = meta["metrics"][group]["action_indices"]
        block = attn[q0:q1]
        if not len(block):
            continue
        sums = block.mean(axis=0)
        modality_mass = {name: float(sums[a:b].sum()) for name, (a, b) in starts.items()}
        video_mass = modality_mass["video"]
        camera_mass = {
            "head": float(sums[v0 : v0 + 80].sum()),
            "left_wrist": float(sums[v0 + 80 : v0 + 100].sum()),
            "right_wrist": float(sums[v0 + 100 : v0 + 120].sum()),
        }
        camera_token_mean = {
            "head": camera_mass["head"] / 80,
            "left_wrist": camera_mass["left_wrist"] / 20,
            "right_wrist": camera_mass["right_wrist"] / 20,
        }
        token_mean_total = sum(camera_token_mean.values())
        row = {
            "model": model,
            "task": task,
            "step": step,
            "layer": layer,
            "group": group,
            "n_queries": len(block),
            **{f"modality_{k}_pct": 100 * v for k, v in modality_mass.items()},
            "video_pct": 100 * video_mass,
            **{f"camera_{k}_whole_pct": 100 * v for k, v in camera_mass.items()},
            **{f"camera_{k}_within_video_pct": 100 * v / max(video_mass, 1e-12) for k, v in camera_mass.items()},
            **{f"camera_{k}_per_token_rel_pct": 100 * v / max(token_mean_total, 1e-12) for k, v in camera_token_mean.items()},
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="active_layers directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for model_dir in sorted(p for p in args.input.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for path in sorted(model_dir.glob("*/*/projection_v2/numeric/*_avg.json")):
            records.extend(read_record(path, model_dir.name))
    if not records:
        raise SystemExit(f"No *_avg.json records found under {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "per_task_layer_step.csv", records)

    fields = [k for k in records[0] if k not in {"task", "n_queries"}]
    grouped = defaultdict(list)
    for r in records:
        grouped[tuple(r[k] for k in ("model", "step", "layer", "group"))].append(r)
    summary = []
    for key, values in sorted(grouped.items()):
        row = dict(zip(("model", "step", "layer", "group"), key))
        row["n_tasks"] = len({r["task"] for r in values})
        for field in fields:
            if field not in row and field not in {"model", "step", "layer", "group"}:
                row[field] = float(np.mean([r[field] for r in values]))
        summary.append(row)
    write_csv(args.output / "mean_by_model_layer_step.csv", summary)

    # Compact report: average equally over the five tasks and the inspected layers.
    broad = defaultdict(list)
    for r in summary:
        broad[(r["model"], r["step"], r["group"])].append(r)
    report = [
        "# Modality and camera attention allocation",
        "",
        "Each cell is the equal-weight mean over tasks and inspected layers (layers 6, 7, 8, 11, 12).",
        "Modality percentages are raw action-query softmax mass. Camera whole-attention percentages are relative to all keys; within-video percentages are normalized by video mass.",
        "",
        "| Model | Step | Query group | Video | Spatial | Action/self | Head / all | Left wrist / all | Right wrist / all | Head / video | Left wrist / video | Right wrist / video |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (model, step, group), values in sorted(broad.items()):
        vals = {f: float(np.mean([v[f] for v in values])) for f in values[0] if f.endswith("_pct")}
        report.append(
            f"| {model} | {step} | {group} | {vals['modality_video_pct']:.1f}% | {vals['modality_spatial_pct']:.1f}% | {vals['modality_action_pct']:.1f}% | "
            f"{vals['camera_head_whole_pct']:.1f}% | {vals['camera_left_wrist_whole_pct']:.1f}% | {vals['camera_right_wrist_whole_pct']:.1f}% | "
            f"{vals['camera_head_within_video_pct']:.1f}% | {vals['camera_left_wrist_within_video_pct']:.1f}% | {vals['camera_right_wrist_within_video_pct']:.1f}% |"
        )
    report += [
        "",
        "## Per-token camera allocation (all action queries)",
        "",
        "These percentages first divide camera mass by its token count (head has 80 tokens; each wrist has 20), then normalize across cameras.",
        "",
        "| Model | Step | Head | Left wrist | Right wrist |",
        "|---|---:|---:|---:|---:|",
    ]
    for (model, step, group), values in sorted(broad.items()):
        if group != "all":
            continue
        vals = {f: float(np.mean([v[f] for v in values])) for f in values[0] if f.endswith("_pct")}
        report.append(
            f"| {model} | {step} | {vals['camera_head_per_token_rel_pct']:.1f}% | "
            f"{vals['camera_left_wrist_per_token_rel_pct']:.1f}% | {vals['camera_right_wrist_per_token_rel_pct']:.1f}% |"
        )
    report += [
        "",
        "## Interpretation notes",
        "",
        "- Camera shares answer where action queries allocate their video attention; they are not image-space activation maps.",
        "- The three camera regions contain unequal token counts (80 head, 20 per wrist), so raw camera mass is not per-token preference.",
        "- Per-token relative fields in the CSV divide each camera's total mass by its token count, then normalize across the three cameras; this is a token-density comparison, not a replacement for total camera mass.",
        "- These dumps came from one representative demonstration observation per task, not from the success/failure trajectories; results describe the inspected attention snapshots, not success-conditioned behavior.",
        "- Per-task/layer/step values are in `per_task_layer_step.csv`; layer-level averages are in `mean_by_model_layer_step.csv`.",
        "",
    ]
    (args.output / "report.md").write_text("\n".join(report))
    print(f"Wrote {len(records)} grouped records to {args.output}")


if __name__ == "__main__":
    main()
