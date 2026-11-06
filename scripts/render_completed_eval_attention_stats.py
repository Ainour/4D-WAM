#!/usr/bin/env python3
"""Plot per-layer MoT modality mass and video camera shares from real attention dumps."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"step09_layer(\d+)(?:_avg|_action_to_key)\.npz$")


def collect(source: Path, task: str) -> list[dict]:
    task_dir = source / task
    files = sorted(task_dir.glob("**/projection_v2/numeric/*step09_layer*_avg.npz"))
    if not files:
        files = sorted(task_dir.glob("**/numeric/*step09_layer*_action_to_key.npz"))
    rows = []
    for path in files:
        match = PATTERN.search(path.name)
        if not match:
            continue
        with np.load(path) as z:
            if "action_to_key" in z.files:
                attention = np.asarray(z["action_to_key"], dtype=np.float64)
                order = list(map(str, z["key_order"]))
                lengths = list(map(int, z["key_lens"]))
            else:
                attention = np.asarray(z["action_to_key_attn"], dtype=np.float64)
                order = list(map(str, z["key_expert_order"]))
                lengths = list(map(int, z["key_seq_lens"]))
            if attention.ndim != 2 or attention.shape[1] != sum(lengths):
                raise ValueError(f"Invalid attention/key lengths in {path}")
            means = attention.mean(axis=0)
            spans = {}
            offset = 0
            for name, length in zip(order, lengths):
                spans[name] = means[offset:offset + length]
                offset += length
            video = spans.get("video", np.zeros(0))
            if video.size != 120:
                raise ValueError(f"Expected 120 Wan first-frame video keys, got {video.size}: {path}")
            video_mass = float(video.sum())
            mass = {name: float(values.sum()) for name, values in spans.items()}
            copied = float(np.asarray(z["as_copy_all_copied_keys"]).sum()) if "as_copy_all_copied_keys" in z.files else np.nan
            rows.append({
                "layer": int(match.group(1)),
                "video": mass.get("video", 0.0),
                "spatial_native": mass.get("spatial", 0.0),
                "action": mass.get("action", 0.0),
                "other": sum(value for name, value in mass.items() if name not in {"video", "spatial", "action"}),
                "spatial_copied_effective": copied,
                "head_of_video": float(video[:80].sum() / video_mass) if video_mass else np.nan,
                "left_wrist_of_video": float(video[80:100].sum() / video_mass) if video_mass else np.nan,
                "right_wrist_of_video": float(video[100:120].sum() / video_mass) if video_mass else np.nan,
                "source": str(path),
            })
    return sorted(rows, key=lambda row: row["layer"])


def plot(rows: list[dict], output: Path, label: str, task: str) -> None:
    layers = np.array([row["layer"] for row in rows])
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    bottom = np.zeros(len(rows))
    for key, title, color in (
        ("video", "video", "#4277b8"),
        ("spatial_native", "native spatial", "#e8a147"),
        ("action", "action", "#79ab86"),
        ("other", "other", "#a792bb"),
    ):
        values = np.array([row[key] for row in rows])
        if np.any(values > 1e-9):
            ax.bar(layers, values, bottom=bottom, width=0.8, label=title, color=color)
            bottom += values
    copied = np.array([row["spatial_copied_effective"] for row in rows])
    if np.any(np.isfinite(copied)):
        ax.plot(layers, copied, color="#a92020", marker="o", linewidth=1.5,
                label="effective copied spatial (overlaps base mass)")
    ax.set(ylim=(0, max(1.02, float(np.nanmax(bottom)) * 1.08)),
           xticks=layers, xlabel="MoT layer", ylabel="mean action-query attention mass",
           title=f"{label} · {task} · denoise step 9 · modality allocation")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.savefig(output / "modality_mass_by_layer.png", dpi=170, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    bottom = np.zeros(len(rows))
    for key, title, color in (
        ("head_of_video", "head", "#4277b8"),
        ("left_wrist_of_video", "left wrist", "#e8a147"),
        ("right_wrist_of_video", "right wrist", "#79ab86"),
    ):
        values = np.array([row[key] for row in rows])
        ax.bar(layers, values, bottom=bottom, width=0.8, label=title, color=color)
        bottom += values
    ax.set(ylim=(0, 1.02), xticks=layers, xlabel="MoT layer",
           ylabel="fraction within video attention",
           title=f"{label} · {task} · denoise step 9 · video camera allocation")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    fig.savefig(output / "video_camera_share_by_layer.png", dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-json", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT / "diag_out")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diag_out/completed_eval_attention_20261026/stats")
    args = parser.parse_args()
    sources = json.loads(args.sources_json.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for model, spec in sources.items():
        relative = spec["source"] if isinstance(spec, dict) else spec
        task = spec.get("task", "hanging_mug") if isinstance(spec, dict) else "hanging_mug"
        rows = collect(args.source_root / relative, task)
        if not rows:
            print("MISSING", model)
            continue
        model_dir = args.output / model
        model_dir.mkdir(parents=True, exist_ok=True)
        plot(rows, model_dir, model, task)
        for row in rows:
            all_rows.append({"model": model, "task": task, **row})
        print(model, len(rows), "layers", flush=True)
    with (args.output / "attention_allocation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
