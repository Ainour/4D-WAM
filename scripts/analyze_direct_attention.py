#!/usr/bin/env python3
"""Summarize Direct raw-Omega modality/camera routing across layers and steps."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FILE_RE = re.compile(r"^(?P<prefix>.+)_step(?P<step>\d+)_layer(?P<layer>\d+)_action_to_key$")


def _groups(num_queries: int) -> dict[str, np.ndarray]:
    indices = np.arange(num_queries, dtype=np.int64)
    result = {"all": indices}
    for name, chunk in zip(("early", "middle", "late"), np.array_split(indices, 3)):
        if chunk.size:
            result[name] = chunk
    return result


def _load_record(stem: Path) -> dict[str, np.ndarray]:
    archive = stem.with_suffix(".npz")
    if archive.exists():
        with np.load(archive) as data:
            return {name: np.asarray(data[name]) for name in data.files}
    loose = {}
    suffix = "_action_to_key"
    if not stem.name.endswith(suffix):
        raise ValueError(f"Unexpected Direct record stem: {stem}")
    marker = stem.name[: -len(suffix)] + "_"
    for path in stem.parent.glob(marker + "*.npy"):
        loose[path.stem[len(marker) :]] = np.load(path, allow_pickle=False)
    if not loose:
        raise FileNotFoundError(f"No NPZ or loose NPY record for {stem}")
    return loose


def collect(root: Path) -> list[dict[str, float | int | str]]:
    stems: dict[Path, re.Match[str]] = {}
    for path in root.rglob("*_action_to_key.npz"):
        stem = path.with_suffix("")
        match = FILE_RE.match(stem.name)
        if match:
            stems[stem] = match
    for path in root.rglob("*_action_to_key_attn.npy"):
        base = path.name[: -len("_attn.npy")]
        stem = path.with_name(base)
        match = FILE_RE.match(stem.name)
        if match:
            stems[stem] = match
    rows: list[dict[str, float | int | str]] = []
    for stem, match in sorted(stems.items(), key=lambda item: (int(item[1]["step"]), int(item[1]["layer"]))):
        data = _load_record(stem)
        action = np.asarray(data["action_to_key_attn"], dtype=np.float64)
        names = [str(name) for name in np.asarray(data["key_expert_order"]).tolist()]
        lengths = [int(value) for value in np.asarray(data["key_seq_lens"]).tolist()]
        slices: dict[str, slice] = {}
        offset = 0
        for name, length in zip(names, lengths):
            slices[name] = slice(offset, offset + length)
            offset += length
        if action.ndim != 2 or action.shape[1] != offset:
            raise ValueError(f"Malformed shared attention in {stem}: {action.shape}, keys={offset}")
        omega_mass = np.asarray(data["effective_raw_omega_routing_mass"], dtype=np.float64)
        gate = float(np.asarray(data.get("effective_raw_omega_gate", np.nan)).mean())
        for group, ids in _groups(action.shape[0]).items():
            block = action[ids]
            modality = {
                name: float(block[:, key_slice].sum(axis=-1).mean())
                for name, key_slice in slices.items()
            }
            video = block[:, slices["video"]].mean(axis=0)[:120].reshape(12, 10)
            camera = {
                "head": float(video[:8].sum()),
                "left_wrist": float(video[8:, :5].sum()),
                "right_wrist": float(video[8:, 5:].sum()),
            }
            video_total = max(sum(camera.values()), 1e-12)
            rows.append(
                {
                    "step": int(match["step"]),
                    "layer": int(match["layer"]),
                    "group": group,
                    "video_pct": 100.0 * modality.get("video", 0.0),
                    "spatial_native_pct": 100.0 * modality.get("spatial", 0.0),
                    "action_self_pct": 100.0 * modality.get("action", 0.0),
                    "head_within_video_pct": 100.0 * camera["head"] / video_total,
                    "left_wrist_within_video_pct": 100.0 * camera["left_wrist"] / video_total,
                    "right_wrist_within_video_pct": 100.0 * camera["right_wrist"] / video_total,
                    "effective_raw_omega_routing_pct": 100.0 * float(omega_mass[ids].mean()),
                    "raw_omega_gate_tanh": gate,
                }
            )
    if not rows:
        raise FileNotFoundError(f"No Direct action-to-key records found under {root}")
    return rows


def write_outputs(root: Path, rows: list[dict[str, float | int | str]]) -> None:
    csv_path = root / "direct_attention_allocation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    all_rows = [row for row in rows if row["group"] == "all"]
    steps = sorted({int(row["step"]) for row in all_rows})
    fig, axes = plt.subplots(3, len(steps), figsize=(7 * len(steps), 12), squeeze=False)
    colors = {
        "video_pct": "#4c72b0",
        "spatial_native_pct": "#55a868",
        "action_self_pct": "#c44e52",
        "head_within_video_pct": "#4ecdc4",
        "left_wrist_within_video_pct": "#f5b642",
        "right_wrist_within_video_pct": "#ef6f91",
    }
    for column, step in enumerate(steps):
        selected = sorted(
            (row for row in all_rows if int(row["step"]) == step),
            key=lambda row: int(row["layer"]),
        )
        layers = [int(row["layer"]) for row in selected]
        for field, label in (
            ("video_pct", "video"),
            ("spatial_native_pct", "native spatial"),
            ("action_self_pct", "action/self"),
        ):
            axes[0, column].plot(
                layers,
                [float(row[field]) for row in selected],
                marker="o",
                label=label,
                color=colors[field],
            )
        axes[0, column].set_title(f"step {step}: exclusive MoT modality mass")
        axes[0, column].set_ylabel("% of shared softmax")
        axes[0, column].set_ylim(0, 100)
        axes[0, column].legend()
        for field, label in (
            ("head_within_video_pct", "head"),
            ("left_wrist_within_video_pct", "left wrist"),
            ("right_wrist_within_video_pct", "right wrist"),
        ):
            axes[1, column].plot(
                layers,
                [float(row[field]) for row in selected],
                marker="o",
                label=label,
                color=colors[field],
            )
        axes[1, column].set_title(f"step {step}: camera allocation within video")
        axes[1, column].set_ylabel("% within first-frame video")
        axes[1, column].set_ylim(0, 100)
        axes[1, column].legend()
        axes[2, column].plot(
            layers,
            [float(row["effective_raw_omega_routing_pct"]) for row in selected],
            marker="o",
            color="#8e79e7",
            label="effective raw-Ω routing mass",
        )
        axes[2, column].set_title(
            f"step {step}: effective action→raw-Ω\n"
            "overlaps head-video; not a third softmax slice"
        )
        axes[2, column].set_ylabel("% of shared softmax")
        axes[2, column].set_ylim(0, 100)
        axes[2, column].legend()
        for row in range(3):
            axes[row, column].set_xlabel("MoT layer")
            axes[row, column].set_xticks(layers)
            axes[row, column].grid(alpha=0.22)
    fig.suptitle("Direct raw-Omega modality and camera attention allocation", fontsize=15)
    fig.tight_layout()
    fig.savefig(root / "direct_attention_allocation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {}
    for step in steps:
        selected = [row for row in all_rows if int(row["step"]) == step]
        summary[str(step)] = {
            field: float(np.mean([float(row[field]) for row in selected]))
            for field in (
                "video_pct",
                "spatial_native_pct",
                "action_self_pct",
                "head_within_video_pct",
                "left_wrist_within_video_pct",
                "right_wrist_within_video_pct",
                "effective_raw_omega_routing_pct",
                "raw_omega_gate_tanh",
            )
        }
    (root / "direct_attention_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(rows)} rows, {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    write_outputs(args.root, collect(args.root))


if __name__ == "__main__":
    main()
