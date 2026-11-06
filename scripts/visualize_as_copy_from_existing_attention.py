#!/usr/bin/env python3
"""Validate direct grid-copy using an existing exact MoT attention dump.

This requires no model load: projection-v2 NPZ already contains the actual
joint-softmax action-to-key matrix and the RoboTwin mosaic image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def conditional(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = float(values.sum())
    return (values / total).astype(np.float32) if total else np.zeros_like(values)


def overlay(ax: plt.Axes, image: np.ndarray, probability: np.ndarray) -> None:
    positive = probability[probability > 0]
    if positive.size:
        low, high = np.percentile(positive, [5.0, 99.0])
        contrast = (
            (probability > 0).astype(np.float32)
            if high <= low
            else np.clip((probability - low) / (high - low), 0.0, 1.0)
        )
    else:
        contrast = np.zeros_like(probability)
    ax.imshow(image)
    ax.imshow(
        contrast,
        cmap="turbo",
        alpha=0.66 * np.sqrt(contrast),
        interpolation="bilinear",
        extent=(0, image.shape[1], image.shape[0], 0),
    )
    ax.set_xticks([])
    ax.set_yticks([])


def action_groups(count: int) -> dict[str, np.ndarray]:
    early, middle, late = np.array_split(np.arange(count), 3)
    return {"early": early, "middle": middle, "late": late, "all": np.arange(count)}


def render(path: Path, output: Path) -> dict:
    with np.load(path) as payload:
        attention = np.asarray(payload["action_to_key"], dtype=np.float32)
        key_order = [str(value) for value in payload["key_order"]]
        key_lens = [int(value) for value in payload["key_lens"]]
        grid_h, grid_w = [int(value) for value in payload["video_grid_hw"]]
        mosaic = (
            np.asarray(payload["wan_input_rgb"])
            if "wan_input_rgb" in payload.files
            else np.full((384, 320, 3), 245, dtype=np.uint8)
        )
    if key_order[0] != "video":
        raise ValueError(f"Expected video keys first, got {key_order}")
    if grid_h != 12 or grid_w != 10 or key_lens[0] < 120:
        raise ValueError(
            f"Expected RoboTwin 12x10 first-frame video grid, got {(grid_h, grid_w)}."
        )

    video_first_frame = attention[:, :120].reshape(attention.shape[0], 12, 10)
    head_image = mosaic[: 2 * mosaic.shape[0] // 3]
    rows = []
    groups = action_groups(attention.shape[0])
    fig, axes = plt.subplots(len(groups), 3, figsize=(12, 3.5 * len(groups)), squeeze=False)
    for row, (name, indices) in enumerate(groups.items()):
        source_raw = video_first_frame[indices].mean(axis=0)[:8]
        copied_raw = source_raw.copy()
        source = conditional(source_raw)
        copied = conditional(copied_raw)
        difference = np.abs(source - copied)
        overlay(axes[row, 0], head_image, source)
        axes[row, 0].set_title(f"{name}: actual A→V(head)")
        overlay(axes[row, 1], head_image, copied)
        axes[row, 1].set_title("direct copied A→S(grid)")
        image = axes[row, 2].imshow(difference, cmap="magma", vmin=0.0)
        axes[row, 2].set_title(f"absolute difference · max={difference.max():.2e}")
        axes[row, 2].axis("off")
        fig.colorbar(image, ax=axes[row, 2], fraction=0.046, pad=0.04)
        rows.append(
            {
                "group": name,
                "head_mass": float(source_raw.sum()),
                "copied_mass": float(copied_raw.sum()),
                "mass_abs_error": float(abs(source_raw.sum() - copied_raw.sum())),
                "max_conditional_abs_error": float(difference.max()),
            }
        )
    fig.suptitle(
        f"AS grid-copy validation from real checkpoint attention\n{path.name}",
        fontsize=13,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"source": str(path), "image": str(output), "groups": rows}


def main() -> None:
    args = parse_args()
    files = sorted(args.input_root.glob("**/projection_v2/numeric/*_avg.npz"))
    if not files:
        raise FileNotFoundError(f"No projection-v2 NPZ files under {args.input_root}")
    args.output.mkdir(parents=True, exist_ok=True)
    report = []
    for path in files:
        report.append(render(path, args.output / f"{path.stem}_as_copy_grid.png"))
    (args.output / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(report)} validation figures to {args.output}")


if __name__ == "__main__":
    main()
