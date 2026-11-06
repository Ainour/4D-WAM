#!/usr/bin/env python3
"""Re-render task-averaged CKA from an existing layer-feature dump."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.diag_layer_features import _cka_matrix, _plot_heatmap, _plot_trajectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("feature_dir", type=Path)
    args = parser.parse_args()
    out = args.feature_dir
    payload = torch.load(out / "features_bfloat16.pt", map_location="cpu")
    features = payload["features"]

    video = np.mean([_cka_matrix(task) for task in features["video"]], axis=0)
    spatial = np.mean([_cka_matrix(task) for task in features["spatial_curr"]], axis=0)
    cross = np.mean(
        [
            _cka_matrix([x[:, :80] for x in video_task], spatial_task)
            for video_task, spatial_task in zip(features["video"], features["spatial_curr"])
        ],
        axis=0,
    )
    np.savez(out / "cka_matrices_task_mean.npz", video=video,
             spatial_current=spatial, head_video_to_spatial_current=cross)
    _plot_heatmap(video, out / "video_layer_cka_task_mean.png",
                  "Video hidden-feature similarity (mean of per-task CKA)",
                  "video layer", "video layer")
    _plot_heatmap(spatial, out / "spatial_current_layer_cka_task_mean.png",
                  "Spatial-current similarity (mean of per-task CKA)",
                  "spatial layer", "spatial layer")
    _plot_heatmap(cross, out / "head_video_to_spatial_cross_cka_task_mean.png",
                  "Head-video vs spatial-current (mean of per-task CKA)",
                  "spatial layer", "video layer")

    rows = list(csv.DictReader((out / "five_task_layer_means.csv").open()))
    numeric = []
    for row in rows:
        converted = {"modality": row["modality"], "layer": int(row["layer"])}
        converted.update({k: float(v) for k, v in row.items() if k not in ("modality", "layer")})
        numeric.append(converted)
    # Future placeholders are deliberately rank-1 and are not observed geometry;
    # keep the main trajectory focused on the two actual observation streams.
    observed = [r for r in numeric if r["modality"] in ("video", "spatial_curr")]
    _plot_trajectory(observed, out / "layer_feature_trajectories_observed.png")

    relationship_rows = []
    for task_index, (curr_layers, future_layers) in enumerate(
        zip(features["spatial_curr"], features["spatial_future"])
    ):
        for layer, (curr, future) in enumerate(zip(curr_layers, future_layers)):
            curr = curr[0].float()
            future = future[0].float()
            curr_mean = curr.mean(0)
            future_mean = future.mean(0)
            rms = lambda x: x.square().mean().sqrt()
            relationship_rows.append({
                "task_index": task_index,
                "layer": layer,
                "current_centered_fraction": float(rms(curr - curr_mean) / rms(curr)),
                "future_centered_fraction": float(rms(future - future_mean) / rms(future).clamp_min(1e-12)),
                "future_max_position_deviation": float((future - future_mean).abs().max()),
                "future_to_current_rms_ratio": float(rms(future) / rms(curr)),
                "mean_vector_cosine": float(torch.nn.functional.cosine_similarity(
                    curr_mean[None], future_mean[None]
                )),
                "tokenwise_cosine": float(torch.nn.functional.cosine_similarity(
                    curr, future, dim=-1
                ).mean()),
                "relative_difference_rms": float(rms(curr - future) / rms(curr)),
            })
    with (out / "same_layer_spatial_current_future_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(relationship_rows[0]))
        writer.writeheader()
        writer.writerows(relationship_rows)

    rel_mean = []
    for layer in range(len(features["spatial_curr"][0])):
        selected = [r for r in relationship_rows if r["layer"] == layer]
        rel_mean.append({
            "layer": layer,
            **{
                key: float(np.mean([r[key] for r in selected]))
                for key in relationship_rows[0]
                if key not in ("task_index", "layer")
            },
        })
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    x = [r["layer"] for r in rel_mean]
    axes[0, 0].plot(x, [r["current_centered_fraction"] for r in rel_mean], label="current")
    axes[0, 0].plot(x, [r["future_centered_fraction"] for r in rel_mean], label="future")
    axes[0, 0].set_title("Position-dependent RMS / total RMS")
    axes[0, 0].legend()
    axes[0, 1].plot(x, [r["mean_vector_cosine"] for r in rel_mean])
    axes[0, 1].axhline(0, color="black", lw=.7)
    axes[0, 1].set_title("Cosine: current mean vs future shared token")
    axes[1, 0].plot(x, [r["future_to_current_rms_ratio"] for r in rel_mean])
    axes[1, 0].set_title("Future / current feature RMS")
    axes[1, 1].plot(x, [r["relative_difference_rms"] for r in rel_mean])
    axes[1, 1].set_title("RMS(current - future) / RMS(current)")
    for ax in axes.flat:
        ax.set_xlabel("MoT block output layer")
        ax.grid(alpha=.25)
    fig.savefig(out / "same_layer_spatial_current_future.png", dpi=180)
    plt.close(fig)

    def adjacent_summary(matrix):
        adj = np.diag(matrix, 1)
        order = np.argsort(adj)[:8]
        return {
            "mean_adjacent_cka": float(adj.mean()),
            "lowest_adjacent": [
                {"transition": f"{int(i)}->{int(i + 1)}", "cka": float(adj[i])}
                for i in order
            ],
            "layer_0_to_29_cka": float(matrix[0, -1]),
        }

    report = {
        "aggregation": "linear CKA computed per task, then averaged over five tasks",
        "video": adjacent_summary(video),
        "spatial_current": adjacent_summary(spatial),
        "cross_modal": {
            "mean_same_layer_cka": float(np.diag(cross).mean()),
            "maximum_cka": float(cross.max()),
            "maximum_pair": [int(x) for x in np.unravel_index(cross.argmax(), cross.shape)],
        },
        "same_layer_spatial_current_future": {
            "future_max_position_deviation": float(max(
                r["future_max_position_deviation"] for r in relationship_rows
            )),
            "note": "future tokens are exactly identical across all 80 positions at every layer",
            "layer_means": rel_mean,
        },
    }
    (out / "feature_analysis_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
