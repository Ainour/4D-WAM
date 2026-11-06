#!/usr/bin/env python3
"""Summarize saved Perceiver latent→patch attention matrices (no visualization)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path, help="Tree containing projection_v2/numeric/*.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=int, nargs=2, default=(24, 32), metavar=("ROWS", "COLS"))
    args = parser.parse_args()

    files = sorted(args.input_dir.rglob("*.npz"))
    mats = []
    used = []
    for path in files:
        with np.load(path) as z:
            if "latent_to_patch_attn" not in z:
                continue
            a = np.asarray(z["latent_to_patch_attn"], dtype=np.float64)
        if a.ndim != 2:
            continue
        # The future model stores [current latents | future placeholders].
        # Placeholder rows are all-zero; retain only actual latent queries.
        row_mass = a.sum(axis=1)
        valid_rows = row_mass > 1e-8
        if not np.any(valid_rows):
            continue
        a = a[valid_rows]
        if a.shape[1] != args.grid[0] * args.grid[1]:
            raise ValueError(f"{path}: matrix {a.shape} does not match grid {args.grid}")
        a = np.clip(a, 0.0, None)
        a /= np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
        mats.append(a)
        used.append(path)
    if not mats:
        raise SystemExit(f"No latent_to_patch_attn matrices found under {args.input_dir}")

    # Average probabilities over observations; each token remains normalized.
    mean = np.mean(mats, axis=0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "mean_latent_to_patch_attn.npy", mean.astype(np.float32))
    rows, cols = args.grid
    out_csv = args.output_dir / "per_token_patch_weights.csv"
    top_csv = args.output_dir / "top_patches_long.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["token", "top_patch", "top_row", "top_col", "top_weight", "top5_mass", "top10_mass", "top25_mass", "entropy_norm", "effective_patches"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for token, p in enumerate(mean):
            order = np.argsort(p)[::-1]
            entropy = -np.sum(p * np.log(np.maximum(p, 1e-12)))
            top = int(order[0])
            writer.writerow({
                "token": token,
                "top_patch": top,
                "top_row": top // cols,
                "top_col": top % cols,
                "top_weight": f"{p[top]:.8f}",
                "top5_mass": f"{p[order[:5]].sum():.8f}",
                "top10_mass": f"{p[order[:10]].sum():.8f}",
                "top25_mass": f"{p[order[:25]].sum():.8f}",
                "entropy_norm": f"{entropy / np.log(p.size):.8f}",
                "effective_patches": f"{np.exp(entropy):.4f}",
            })
    with top_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["token", "rank", "patch", "row", "col", "weight", "cumulative_mass"])
        writer.writeheader()
        for token, p in enumerate(mean):
            order = np.argsort(p)[::-1]
            cumulative = 0.0
            for rank, patch in enumerate(order[:25], start=1):
                cumulative += float(p[patch])
                writer.writerow({
                    "token": token,
                    "rank": rank,
                    "patch": int(patch),
                    "row": int(patch // cols),
                    "col": int(patch % cols),
                    "weight": f"{p[patch]:.8f}",
                    "cumulative_mass": f"{cumulative:.8f}",
                })
    with (args.output_dir / "capture_manifest.txt").open("w", encoding="utf-8") as f:
        f.write(f"observations={len(mats)}\n")
        for path in used:
            f.write(f"{path}\n")

    mean_entropy = np.mean([-np.sum(p * np.log(np.maximum(p, 1e-12))) / np.log(p.size) for p in mean])
    avg_top10 = np.mean([np.sort(p)[-10:].sum() for p in mean])
    print(f"matrices={len(mats)} shape={mean.shape} grid={rows}x{cols}")
    print(f"mean token entropy(normalized)={mean_entropy:.4f}; mean top10 mass={avg_top10:.4f}")
    print(f"wrote {out_csv}")
    print(f"wrote {top_csv}")


if __name__ == "__main__":
    main()
