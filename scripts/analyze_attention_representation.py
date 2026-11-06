#!/usr/bin/env python3
"""Detailed representation metrics on modality-active attention layers.

The analysis conditions every action-query row on one modality before measuring
structure, so a low routing mass cannot be mistaken for a diffuse representation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x.astype(np.float64), 0)
    return x / np.maximum(x.sum(-1, keepdims=True), 1e-12)


def js(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p, q = normalize(p), normalize(q)
    m = .5 * (p + q)
    klp = np.sum(np.where(p > 0, p * np.log(np.maximum(p / np.maximum(m, 1e-12), 1e-12)), 0), -1)
    klq = np.sum(np.where(q > 0, q * np.log(np.maximum(q / np.maximum(m, 1e-12), 1e-12)), 0), -1)
    return .5 * (klp + klq) / math.log(2)


def metrics(matrix: np.ndarray) -> dict[str, float]:
    p = normalize(matrix)
    groups = np.array_split(np.arange(len(p)), 3)
    means = np.stack([normalize(p[g].mean(0, keepdims=True))[0] for g in groups])
    within = np.mean([js(p[g], np.broadcast_to(means[i], p[g].shape)).mean() for i, g in enumerate(groups)])
    between = np.mean([js(means[i:i + 1], means[j:j + 1])[0]
                       for i in range(3) for j in range(i + 1, 3)])
    centered = p - p.mean(0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = normalize((singular ** 2)[None])[0]
    effective_rank = float(np.exp(-np.sum(energy * np.log(np.maximum(energy, 1e-12)))))
    k = max(1, math.ceil(p.shape[1] * .1))
    early_top = set(np.argpartition(means[0], -k)[-k:].tolist())
    late_top = set(np.argpartition(means[2], -k)[-k:].tolist())
    return {
        "query_js_to_mean": float(js(p, np.broadcast_to(normalize(p.mean(0, keepdims=True))[0], p.shape)).mean()),
        "within_phase_js": float(within),
        "between_phase_js": float(between),
        "phase_separation_ratio": float(between / max(within, 1e-12)),
        "early_late_js": float(js(means[0:1], means[2:3])[0]),
        "top10_early_late_jaccard": float(len(early_top & late_top) / len(early_top | late_top)),
        "effective_rank": effective_rank,
        "effective_rank_norm": effective_rank / max(1, min(p.shape) - 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.run_root / "representation_analysis"
    with open(args.run_root / "active_layer_analysis/active_layer_selection.json", encoding="utf-8") as f:
        selection = json.load(f)["models"]
    labels = {}
    with open(args.run_root / "active_layer_analysis/trajectory_active_metrics.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[(row["model"], row["task"])] = int(row["success"])

    pattern = re.compile(r"step(\d+)_layer(\d+)_avg\.npz$")
    records = []
    by_pair = defaultdict(dict)
    for path in sorted((args.run_root / "attention").glob("*/*/infer_action_*/projection_v2/numeric/*.npz")):
        match = pattern.search(path.name)
        if not match:
            continue
        step, layer = map(int, match.groups())
        model, task = path.parts[-6], path.parts[-5]
        if model not in selection:
            continue
        with np.load(path) as data:
            order = [str(x) for x in data["key_order"]]
            lengths = [int(x) for x in data["key_lens"]]
            raw = np.asarray(data["action_to_key"])
        offsets = np.cumsum([0, *lengths])
        for modality in ("video", "spatial", "action"):
            if layer not in selection[model]["selected_layers"][modality]:
                continue
            idx = order.index(modality)
            matrix = raw[:, offsets[idx]:offsets[idx + 1]]
            row = {"model": model, "task": task, "success": labels[(model, task)],
                   "modality": modality, "step": step, "layer": layer, **metrics(matrix)}
            records.append(row)
            by_pair[(model, task, modality, layer)][step] = normalize(matrix).mean(0)

    for row in records:
        pair = by_pair[(row["model"], row["task"], row["modality"], row["layer"])]
        row["denoise_step0_step9_js"] = (
            float(js(pair[0][None], pair[9][None])[0]) if 0 in pair and 9 in pair else float("nan")
        )
    grouped = defaultdict(list)
    for row in records:
        if row["step"] == 0:
            grouped[(row["model"], row["task"], row["success"], row["modality"])].append(row)
    summary = []
    metric_names = list(metrics(np.ones((3, 4))).keys()) + ["denoise_step0_step9_js"]
    for key, rows in grouped.items():
        summary.append(dict(zip(("model", "task", "success", "modality"), key),
                            layers=",".join(str(r["layer"]) for r in rows),
                            **{name: float(np.nanmean([r[name] for r in rows])) for name in metric_names}))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("layer_metrics.csv", records), ("trajectory_modality_metrics.csv", summary)):
        with open(output / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    lines = ["# Attention representation diagnostics", "",
             "All metrics are computed at each model's modality-active layers, after conditioning on that modality.", ""]
    for modality in ("video", "spatial", "action"):
        rows = [r for r in summary if r["modality"] == modality]
        lines += [f"## {modality}", "",
                  "| outcome | query diversity | phase separation | early-late JS | effective rank (norm) | denoise JS |",
                  "|---|---:|---:|---:|---:|---:|"]
        for success, label in ((1, "success"), (0, "fail")):
            part = [r for r in rows if r["success"] == success]
            mean = lambda k: np.nanmean([r[k] for r in part])
            lines.append(f"| {label} | {mean('query_js_to_mean'):.4f} | {mean('phase_separation_ratio'):.3f} | "
                         f"{mean('early_late_js'):.4f} | {mean('effective_rank_norm'):.4f} | "
                         f"{mean('denoise_step0_step9_js'):.4f} |")
        lines.append("")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} layer rows and {len(summary)} trajectory-modality rows to {output}")


if __name__ == "__main__":
    main()
