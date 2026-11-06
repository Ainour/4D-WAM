#!/usr/bin/env python3
"""Analyze action attention only where each routed modality is active.

The input projection dumps contain one shared action-query softmax over video,
spatial, and action/self keys.  This script first selects active layers from
model-level routing mass averaged across tasks (without using success labels),
then evaluates modality-specific attention quality on those fixed layers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class LayerRecord:
    model: str
    task: str
    layer: int
    success: int
    json_path: Path
    npz_path: Path
    routing: dict[str, float]
    metrics: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, default=9)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--atlas-k", type=int, default=3)
    return parser.parse_args()


def load_success_labels(log_dir: Path) -> dict[tuple[str, str], int]:
    labels: dict[tuple[str, str], int] = {}
    pattern = re.compile(r"(.+?)__(.+?)__")
    for path in sorted(log_dir.glob("*.log")):
        match = pattern.match(path.name)
        if match is None:
            continue
        text = path.read_text(errors="ignore")
        if "Success!" in text:
            labels[(match.group(1), match.group(2))] = 1
        elif "Fail!" in text:
            labels[(match.group(1), match.group(2))] = 0
    return labels


def routing_mass(npz: np.lib.npyio.NpzFile) -> dict[str, float]:
    attention = np.asarray(npz["action_to_key"], dtype=np.float64)
    key_order = [str(item) for item in npz["key_order"]]
    key_lengths = [int(item) for item in npz["key_lens"]]
    if attention.ndim != 2 or attention.shape[1] != sum(key_lengths):
        raise ValueError(
            f"Invalid action attention shape {attention.shape} for keys {key_lengths}"
        )
    result: dict[str, float] = {}
    start = 0
    for name, length in zip(key_order, key_lengths):
        result[name] = float(attention[:, start : start + length].mean(axis=0).sum())
        start += length
    return result


def discover_records(root: Path, step: int) -> list[LayerRecord]:
    labels = load_success_labels(root / "logs")
    pattern = f"*step{step:02d}_layer*_avg.json"
    records: list[LayerRecord] = []
    for json_path in sorted((root / "attention").glob(f"*/*/*/projection_v2/numeric/{pattern}")):
        relative = json_path.relative_to(root / "attention")
        model, task = relative.parts[:2]
        if (model, task) not in labels:
            raise ValueError(f"Missing success label for {model}/{task}")
        payload = json.loads(json_path.read_text())
        npz_path = json_path.with_suffix(".npz")
        with np.load(npz_path) as npz:
            routing = routing_mass(npz)
        records.append(
            LayerRecord(
                model=model,
                task=task,
                layer=int(payload["layer_idx"]),
                success=labels[(model, task)],
                json_path=json_path,
                npz_path=npz_path,
                routing=routing,
                metrics=payload["metrics"],
            )
        )
    if not records:
        raise ValueError(f"No projection records found under {root}")
    return records


def mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(array.mean()) if array.size else float("nan")


def layer_profiles(records: list[LayerRecord]) -> dict[str, dict[int, dict[str, float]]]:
    grouped: dict[tuple[str, int], list[LayerRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.model, record.layer)].append(record)
    profiles: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for (model, layer), group in grouped.items():
        profiles[model][layer] = {
            name: mean(record.routing[name] for record in group)
            for name in ("video", "spatial", "action")
        }
    return dict(profiles)


def select_layers(
    profiles: dict[str, dict[int, dict[str, float]]], top_k: int
) -> dict[str, dict[str, list[int]]]:
    selected: dict[str, dict[str, list[int]]] = {}
    for model, profile in profiles.items():
        by_modality: dict[str, list[int]] = {}
        for modality in ("video", "spatial", "action"):
            ranked = sorted(profile, key=lambda layer: profile[layer][modality], reverse=True)
            by_modality[modality] = sorted(ranked[:top_k])
        ranked_coactive = sorted(
            profile,
            key=lambda layer: min(profile[layer]["video"], profile[layer]["spatial"]),
            reverse=True,
        )
        by_modality["coactive"] = sorted(ranked_coactive[:top_k])
        selected[model] = by_modality
    return selected


def camera_balance(record: LayerRecord) -> float:
    regions = record.metrics["all"]["video_region_mass"]
    values = np.asarray(
        [regions["head"], regions["left_wrist"], regions["right_wrist"]],
        dtype=np.float64,
    )
    values /= max(float(values.sum()), 1e-12)
    return float(-np.sum(values * np.log(values + 1e-12)) / math.log(3.0))


def temporal_shift(record: LayerRecord, modality: str) -> float:
    key = "video" if modality == "video" else "spatial_projected"
    early = record.metrics["early"][key]
    late = record.metrics["late"][key]
    return float(
        math.hypot(
            early["centroid_x"] - late["centroid_x"],
            early["centroid_y"] - late["centroid_y"],
        )
    )


def trajectory_rows(
    records: list[LayerRecord], selected: dict[str, dict[str, list[int]]]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[LayerRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.model, record.task)].append(record)
    rows: list[dict[str, Any]] = []
    for (model, task), group in sorted(grouped.items()):
        by_layer = {record.layer: record for record in group}
        video_records = [by_layer[layer] for layer in selected[model]["video"]]
        spatial_records = [by_layer[layer] for layer in selected[model]["spatial"]]
        coactive_records = [by_layer[layer] for layer in selected[model]["coactive"]]
        action_records = [by_layer[layer] for layer in selected[model]["action"]]
        rows.append(
            {
                "model": model,
                "task": task,
                "success": group[0].success,
                "video_layers": ",".join(map(str, selected[model]["video"])),
                "spatial_layers": ",".join(map(str, selected[model]["spatial"])),
                "coactive_layers": ",".join(map(str, selected[model]["coactive"])),
                "action_layers": ",".join(map(str, selected[model]["action"])),
                "video_mass": mean(r.routing["video"] for r in video_records),
                "video_entropy": mean(r.metrics["all"]["video"]["entropy_norm"] for r in video_records),
                "video_support80": mean(r.metrics["all"]["video"]["support80_fraction"] for r in video_records),
                "video_peak": mean(r.metrics["all"]["video"]["peak"] for r in video_records),
                "video_camera_balance": mean(camera_balance(r) for r in video_records),
                "video_temporal_shift": mean(temporal_shift(r, "video") for r in video_records),
                "spatial_mass": mean(r.routing["spatial"] for r in spatial_records),
                "spatial_entropy": mean(r.metrics["all"]["spatial_projected"]["entropy_norm"] for r in spatial_records),
                "spatial_support80": mean(r.metrics["all"]["spatial_projected"]["support80_fraction"] for r in spatial_records),
                "spatial_peak": mean(r.metrics["all"]["spatial_projected"]["peak"] for r in spatial_records),
                "spatial_temporal_shift": mean(temporal_shift(r, "spatial") for r in spatial_records),
                "action_mass": mean(r.routing["action"] for r in action_records),
                "coactive_video_mass": mean(r.routing["video"] for r in coactive_records),
                "coactive_spatial_mass": mean(r.routing["spatial"] for r in coactive_records),
                "coactive_cosine": mean(r.metrics["all"]["head_cross_path_agreement"]["cosine_similarity"] for r in coactive_records),
                "coactive_js": mean(r.metrics["all"]["head_cross_path_agreement"]["js_divergence"] for r in coactive_records),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_selection_json(
    path: Path,
    selected: dict[str, dict[str, list[int]]],
    profiles: dict[str, dict[int, dict[str, float]]],
) -> None:
    payload = {
        "selection_rule": "top-k model-level mean routing mass over five tasks; success labels unused",
        "models": {
            model: {
                "selected_layers": selected[model],
                "layer_profiles": {str(layer): values for layer, values in profile.items()},
            }
            for model, profile in profiles.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def plot_routing_profiles(
    output: Path,
    profiles: dict[str, dict[int, dict[str, float]]],
    selected: dict[str, dict[str, list[int]]],
) -> None:
    models = sorted(profiles)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True, sharey=True)
    colors = {"video": "#3b82f6", "spatial": "#22c55e", "action": "#f97316"}
    for ax, model in zip(axes.flat, models):
        layers = sorted(profiles[model])
        for modality, color in colors.items():
            ax.plot(layers, [profiles[model][layer][modality] for layer in layers], color=color, linewidth=2, label=modality)
            chosen = selected[model][modality]
            ax.scatter(chosen, [profiles[model][layer][modality] for layer in chosen], color=color, edgecolor="white", linewidth=0.8, s=42, zorder=4)
        ax.set_title(model.replace("_", " "))
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.2)
        ax.set_xlabel("layer")
        ax.set_ylabel("action routing mass")
    axes.flat[0].legend(frameon=False, ncol=3)
    fig.suptitle("Modality-active layers · selected by model-level routing mass", fontsize=18)
    fig.tight_layout()
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


def model_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model"])].append(row)
    keys = [
        "video_entropy", "video_camera_balance", "video_temporal_shift",
        "spatial_entropy", "spatial_support80", "spatial_temporal_shift",
        "action_mass", "coactive_cosine", "coactive_js",
    ]
    return {
        model: {key: mean(float(row[key]) for row in group) for key in keys}
        for model, group in grouped.items()
    }


def plot_conditional_quality(output: Path, rows: list[dict[str, Any]]) -> None:
    summary = model_summary(rows)
    models = sorted(summary)
    labels = [model.replace("_", "\n") for model in models]
    panels = [
        ("video_entropy", "Video entropy\n(Video-active layers)"),
        ("video_camera_balance", "Camera balance\n(Video-active layers)"),
        ("spatial_entropy", "Spatial entropy\n(Spatial-active layers)"),
        ("spatial_support80", "Spatial support80\n(Spatial-active layers)"),
        ("action_mass", "Action/self mass\n(Action-active layers)"),
        ("coactive_cosine", "Video–Spatial cosine\n(Co-active layers only)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for ax, (key, title) in zip(axes.flat, panels):
        values = [summary[model][key] for model in models]
        bars = ax.bar(range(len(models)), values, color="#4f86c6")
        ax.set_xticks(range(len(models)), labels, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Attention quality evaluated only on modality-active layers", fontsize=18)
    fig.tight_layout()
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


def standardized_difference(success: np.ndarray, failure: np.ndarray) -> float:
    if success.size < 2 or failure.size < 2:
        return float("nan")
    pooled = math.sqrt(
        ((success.size - 1) * success.var(ddof=1) + (failure.size - 1) * failure.var(ddof=1))
        / (success.size + failure.size - 2)
    )
    return float((success.mean() - failure.mean()) / pooled) if pooled > 1e-12 else 0.0


def plot_success_comparison(output: Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    panels = [
        ("video_entropy", "Video entropy"),
        ("video_temporal_shift", "Video temporal shift"),
        ("spatial_entropy", "Spatial entropy"),
        ("spatial_temporal_shift", "Spatial temporal shift"),
        ("action_mass", "Action/self mass"),
        ("coactive_cosine", "Co-active path cosine"),
    ]
    rng = np.random.default_rng(20261009)
    effects: dict[str, dict[str, float]] = {}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (key, title) in zip(axes.flat, panels):
        success = np.asarray([float(row[key]) for row in rows if int(row["success"]) == 1])
        failure = np.asarray([float(row[key]) for row in rows if int(row["success"]) == 0])
        effects[key] = {
            "success_mean": float(success.mean()),
            "failure_mean": float(failure.mean()),
            "difference": float(success.mean() - failure.mean()),
            "cohen_d": standardized_difference(success, failure),
        }
        ax.boxplot([failure, success], labels=["Fail", "Success"], widths=0.5, showfliers=False)
        ax.scatter(1 + rng.normal(0, 0.04, failure.size), failure, color="#f97316", alpha=0.8, s=28)
        ax.scatter(2 + rng.normal(0, 0.04, success.size), success, color="#22c55e", alpha=0.8, s=28)
        ax.set_title(f"{title}\nd={effects[key]['cohen_d']:.2f}")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Success/failure comparison after modality-active layer selection · n=30 trajectories", fontsize=17)
    fig.tight_layout()
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return effects


def contrast(probability: np.ndarray) -> np.ndarray:
    positive = probability[probability > 0]
    if positive.size == 0:
        return np.zeros_like(probability)
    low, high = np.percentile(positive, [5.0, 99.0])
    if high <= low:
        return (probability > 0).astype(np.float32)
    return np.clip((probability - low) / (high - low), 0.0, 1.0)


def overlay(ax: plt.Axes, image: np.ndarray, probability: np.ndarray) -> None:
    normalized = contrast(np.asarray(probability, dtype=np.float32))
    ax.imshow(image)
    ax.imshow(
        normalized,
        cmap="turbo",
        alpha=0.66 * np.sqrt(normalized),
        interpolation="bilinear",
        extent=(0, image.shape[1], image.shape[0], 0),
    )
    flat = np.asarray(probability, dtype=np.float64).ravel()
    total = float(flat.sum())
    if total > 0:
        conditional = flat / total
        order = np.argsort(conditional)[::-1]
        count = int(np.searchsorted(np.cumsum(conditional[order]), 0.8)) + 1
        mask = np.zeros_like(flat, dtype=np.float32)
        mask[order[:count]] = 1.0
        mask = mask.reshape(probability.shape)
        if float(mask.mean()) <= 0.35 and mask.min() != mask.max():
            ax.contour(
                mask,
                levels=[0.5],
                colors="white",
                linewidths=0.8,
                extent=(0, image.shape[1], image.shape[0], 0),
            )
    ax.set_xticks([])
    ax.set_yticks([])


def create_atlases(
    output_dir: Path,
    records: list[LayerRecord],
    selected: dict[str, dict[str, list[int]]],
    profiles: dict[str, dict[int, dict[str, float]]],
    atlas_k: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], dict[int, LayerRecord]] = defaultdict(dict)
    for record in records:
        grouped[(record.model, record.task)][record.layer] = record
    for (model, task), by_layer in sorted(grouped.items()):
        video_layers = sorted(
            selected[model]["video"],
            key=lambda layer: profiles[model][layer]["video"],
            reverse=True,
        )[:atlas_k]
        spatial_layers = sorted(
            selected[model]["spatial"],
            key=lambda layer: profiles[model][layer]["spatial"],
            reverse=True,
        )[:atlas_k]
        fig, axes = plt.subplots(2, atlas_k, figsize=(5 * atlas_k, 8))
        if atlas_k == 1:
            axes = np.asarray(axes).reshape(2, 1)
        for column, layer in enumerate(video_layers):
            record = by_layer[layer]
            with np.load(record.npz_path) as npz:
                image = np.asarray(npz["wan_input_rgb"])
                probability = np.asarray(npz["all_video_conditional"])
            overlay(axes[0, column], image, probability)
            metric = record.metrics["all"]["video"]
            axes[0, column].set_title(
                f"Video · L{layer}\nmass={record.routing['video']:.3f}  H={metric['entropy_norm']:.3f}"
            )
        for column, layer in enumerate(spatial_layers):
            record = by_layer[layer]
            with np.load(record.npz_path) as npz:
                image = np.asarray(npz["vggt_effective_rgb"])
                probability = np.asarray(npz["all_spatial_conditional"])
            overlay(axes[1, column], image, probability)
            metric = record.metrics["all"]["spatial_projected"]
            axes[1, column].set_title(
                f"Spatial · L{layer}\nmass={record.routing['spatial']:.3f}  H={metric['entropy_norm']:.3f}"
            )
        outcome = "SUCCESS" if next(iter(by_layer.values())).success else "FAIL"
        fig.suptitle(f"{model} · {task} · {outcome} · modality-active layers", fontsize=16)
        fig.tight_layout()
        fig.savefig(output_dir / f"{model}__{task}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def create_coactive_atlases(
    output_dir: Path,
    records: list[LayerRecord],
    selected: dict[str, dict[str, list[int]]],
    profiles: dict[str, dict[int, dict[str, float]]],
    atlas_k: int,
) -> None:
    """Render both paths only at layers where Video and Spatial are co-active."""
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], dict[int, LayerRecord]] = defaultdict(dict)
    for record in records:
        grouped[(record.model, record.task)][record.layer] = record
    for (model, task), by_layer in sorted(grouped.items()):
        layers = sorted(
            selected[model]["coactive"],
            key=lambda layer: min(
                profiles[model][layer]["video"], profiles[model][layer]["spatial"]
            ),
            reverse=True,
        )[:atlas_k]
        fig, axes = plt.subplots(2, atlas_k, figsize=(5 * atlas_k, 8))
        if atlas_k == 1:
            axes = np.asarray(axes).reshape(2, 1)
        for column, layer in enumerate(layers):
            record = by_layer[layer]
            with np.load(record.npz_path) as npz:
                video_image = np.asarray(npz["wan_input_rgb"])[:256]
                video_probability = np.asarray(npz["all_video_conditional"])[:8]
                spatial_image = np.asarray(npz["vggt_effective_rgb"])
                spatial_probability = np.asarray(npz["all_spatial_conditional"])
            agreement = record.metrics["all"]["head_cross_path_agreement"]
            overlay(axes[0, column], video_image, video_probability)
            axes[0, column].set_title(
                f"Video head · L{layer}\nmass={record.routing['video']:.3f}  cos={agreement['cosine_similarity']:.3f}"
            )
            overlay(axes[1, column], spatial_image, spatial_probability)
            axes[1, column].set_title(
                f"Spatial head · L{layer}\nmass={record.routing['spatial']:.3f}  JS={agreement['js_divergence']:.3f}"
            )
        outcome = "SUCCESS" if next(iter(by_layer.values())).success else "FAIL"
        fig.suptitle(f"{model} · {task} · {outcome} · Video/Spatial co-active layers", fontsize=16)
        fig.tight_layout()
        fig.savefig(output_dir / f"{model}__{task}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def write_report(
    path: Path,
    records: list[LayerRecord],
    selected: dict[str, dict[str, list[int]]],
    rows: list[dict[str, Any]],
    effects: dict[str, dict[str, float]],
) -> None:
    summary = model_summary(rows)
    lines = [
        "# Modality-active attention analysis",
        "",
        f"Data: {len(rows)} trajectories, {len(records)} layer records, denoise step {records[0].json_path.stem.split('_step')[1].split('_')[0]}",
        "",
        "Layers are selected from model-level routing mass averaged across tasks. Success labels are not used during selection.",
        "",
        "## Selected layers",
        "",
        "| Model | Video-active | Spatial-active | Action-active | Video/Spatial co-active |",
        "|---|---|---|---|---|",
    ]
    for model in sorted(selected):
        item = selected[model]
        lines.append(
            f"| {model} | {item['video']} | {item['spatial']} | {item['action']} | {item['coactive']} |"
        )
    lines.extend([
        "",
        "## Conditional model summary",
        "",
        "| Model | Video entropy | Camera balance | Spatial entropy | Spatial support80 | Action mass | Co-active cosine |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for model in sorted(summary):
        item = summary[model]
        lines.append(
            f"| {model} | {item['video_entropy']:.3f} | {item['video_camera_balance']:.3f} | "
            f"{item['spatial_entropy']:.3f} | {item['spatial_support80']:.3f} | "
            f"{item['action_mass']:.3f} | {item['coactive_cosine']:.3f} |"
        )
    lines.extend([
        "",
        "## Success/failure exploratory effects",
        "",
        "Positive difference means the metric is higher for successful trajectories. These are exploratory effects from one rollout per model-task, not causal estimates.",
        "",
        "| Metric | Success mean | Failure mean | Difference | Cohen d |",
        "|---|---:|---:|---:|---:|",
    ])
    for key, item in effects.items():
        lines.append(
            f"| {key} | {item['success_mean']:.4f} | {item['failure_mean']:.4f} | "
            f"{item['difference']:+.4f} | {item['cohen_d']:+.3f} |"
        )
    lines.extend([
        "",
        "## Interpretation guardrails",
        "",
        "- Entropy is evaluated only where the corresponding modality is strongly routed.",
        "- Video/Spatial agreement is evaluated only on co-active layers and only in their shared head-camera view.",
        "- Low entropy is concentration, not correctness; object/contact relevance still requires semantic or counterfactual evidence.",
        "- Model/task success is confounded in this 30-trajectory sample; use the results to form hypotheses, not rank checkpoints alone.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = discover_records(args.root, args.step)
    profiles = layer_profiles(records)
    selected = select_layers(profiles, args.top_k)
    rows = trajectory_rows(records, selected)
    save_selection_json(args.output / "active_layer_selection.json", selected, profiles)
    write_csv(args.output / "trajectory_active_metrics.csv", rows)
    plot_routing_profiles(args.output / "active_layer_routing.png", profiles, selected)
    plot_conditional_quality(args.output / "active_layer_quality.png", rows)
    effects = plot_success_comparison(args.output / "active_layer_success_comparison.png", rows)
    create_atlases(args.output / "atlases", records, selected, profiles, args.atlas_k)
    create_coactive_atlases(
        args.output / "coactive_atlases", records, selected, profiles, args.atlas_k
    )
    write_report(args.output / "REPORT.md", records, selected, rows, effects)
    print(f"Wrote active-layer analysis to {args.output}")


if __name__ == "__main__":
    main()
