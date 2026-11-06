#!/usr/bin/env python3
"""Plot model-specific VS key-alignment attention saved in projection NPZs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _conditional(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float64), 0)
    total = x.sum()
    return x / total if total > 0 else np.zeros_like(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numeric_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--layers", default="25,26,27,29")
    parser.add_argument("--steps", default="0,9")
    parser.add_argument("--grid", default="8,10")
    args = parser.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    steps = [int(x) for x in args.steps.split(",")]
    gh, gw = (int(x) for x in args.grid.split(","))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = {}
    for step in steps:
        for layer in layers:
            matches = sorted(args.numeric_dir.glob(f"*step{step:02d}_layer{layer:02d}_avg.npz"))
            if not matches:
                raise FileNotFoundError(f"missing step={step}, layer={layer} in {args.numeric_dir}")
            with np.load(matches[0]) as z:
                required = {
                    "vska_correspondence", "vska_target", "vska_gate",
                    "vska_attn_spatial_native", "vska_attn_spatial_effective",
                }
                missing = required.difference(z.files)
                if missing:
                    raise KeyError(f"{matches[0]} lacks method-specific fields {sorted(missing)}")
                corr = z["vska_correspondence"].astype(np.float64).mean(axis=(0, 1))
                target = z["vska_target"].astype(np.float64)
                gate = z["vska_gate"].astype(np.float64).mean()
                native_raw = z["vska_attn_spatial_native"].astype(np.float64).mean(axis=(0, 1, 2))
                effective_raw = z["vska_attn_spatial_effective"].astype(np.float64).mean(axis=(0, 1, 2))
            records[(step, layer)] = {
                "corr": corr,
                "target": target,
                "gate": float(gate),
                "native_raw": native_raw,
                "effective_raw": effective_raw,
            }

    # Learned video-key -> spatial-key correspondence, head-averaged.
    fig, axes = plt.subplots(
        len(steps), len(layers), figsize=(4.3 * len(layers), 4.0 * len(steps)),
        squeeze=False, constrained_layout=True,
    )
    vmax = max(float(np.quantile(r["corr"], 0.999)) for r in records.values())
    for ri, step in enumerate(steps):
        for ci, layer in enumerate(layers):
            ax = axes[ri, ci]
            corr = records[(step, layer)]["corr"]
            im = ax.imshow(corr, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest", aspect="auto")
            ax.plot([0, corr.shape[1] - 1], [0, corr.shape[0] - 1], color="cyan", lw=0.7, alpha=0.8)
            ax.set_title(f"step {step} · layer {layer}")
            if ri == len(steps) - 1:
                ax.set_xlabel("spatial key index (8×10)")
            if ci == 0:
                ax.set_ylabel("head-video key index (8×10)")
            ax.set_xticks(np.arange(0, corr.shape[1], 10))
            ax.set_yticks(np.arange(0, corr.shape[0], 10))
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="mean correspondence probability")
    fig.suptitle("VS key alignment · learned head-video → spatial key correspondence")
    fig.savefig(args.output_dir / "vska_correspondence_all_active_layers.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Compare where action attention lands within the 8×10 spatial grid before
    # and after the learned gated key correction.
    diffs = {}
    for key, rec in records.items():
        native = _conditional(rec["native_raw"])
        effective = _conditional(rec["effective_raw"])
        diffs[key] = effective - native
    vmax_delta = max(float(np.max(np.abs(d))) for d in diffs.values()) or 1e-8
    fig, axes = plt.subplots(
        len(steps), len(layers), figsize=(4.3 * len(layers), 4.0 * len(steps)),
        squeeze=False, constrained_layout=True,
    )
    for ri, step in enumerate(steps):
        for ci, layer in enumerate(layers):
            ax = axes[ri, ci]
            rec = records[(step, layer)]
            im = ax.imshow(diffs[(step, layer)].reshape(gh, gw), cmap="coolwarm", vmin=-vmax_delta, vmax=vmax_delta, interpolation="nearest")
            native_mass = float(rec["native_raw"].sum())
            effective_mass = float(rec["effective_raw"].sum())
            ax.set_title(f"step {step} · layer {layer}\n|gate|={abs(rec['gate']):.3f}; mass {native_mass:.3f}→{effective_mass:.3f}")
            if ri == len(steps) - 1:
                ax.set_xlabel("spatial grid x")
            if ci == 0:
                ax.set_ylabel("spatial grid y")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="effective − native conditional spatial attention")
    fig.suptitle("Action attention redistribution caused by VS key alignment")
    fig.savefig(args.output_dir / "vska_action_spatial_attention_delta.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    target = next(iter(records.values()))["target"]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(target, cmap="viridis", interpolation="nearest")
    ax.set_title("Training target · local 2-D Gaussian correspondence (σ=0.75 grid cells)")
    ax.set_xlabel("spatial key index")
    ax.set_ylabel("head-video key index")
    fig.colorbar(im, ax=ax, label="target probability")
    fig.tight_layout()
    fig.savefig(args.output_dir / "vska_correspondence_target.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    with (args.output_dir / "vska_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "layer", "mean_abs_gate", "mean_diagonal_correspondence", "native_spatial_mass", "effective_spatial_mass", "conditional_delta_l1"])
        for (step, layer), rec in sorted(records.items()):
            diag = float(np.diag(rec["corr"]).mean())
            native = _conditional(rec["native_raw"])
            effective = _conditional(rec["effective_raw"])
            writer.writerow([step, layer, abs(rec["gate"]), diag, rec["native_raw"].sum(), rec["effective_raw"].sum(), np.abs(effective - native).sum()])
    print(f"wrote VS-key plots and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
