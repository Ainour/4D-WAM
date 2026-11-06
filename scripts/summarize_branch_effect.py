#!/usr/bin/env python3
"""Build a compact cross-checkpoint report from branch-effect diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SUCCESS_TAGS = {
    "as_copy_grid_step118005": "mix5_as_copy_grid_step118005",
    "as_copy_grid_middle_step118005": "mix5_as_copy_grid_middle_step118005",
    "as_copy_perceiver_step118005": "mix5_as_copy_perceiver_step118005",
    "original_direct_step118005": "mix5_video_guided_raw_omega_direct_step118005",
    "raw_omega_sidecar_step118005": "mix5_video_guided_raw_omega_sidecar_step118005",
    "vs_key_alignment_step118005": "mix5_vs_key_alignment_step118005",
    "vs_position_mask_step118005": "mix5_vs_position_mask_step118005",
    "vs_position_pair_step118005": "mix5_vs_position_pair_step118005",
}
EXPECTED_TASKS = 5

ATTENTION_SOURCES = {
    "as_copy_grid_step118005": (
        Path("diag_out/as_copy_grid_step118005_all_layers_true3cam_20261014"),
        set(range(30)),
        "as_copy",
    ),
    "as_copy_perceiver_step118005": (
        Path("diag_out/attn_recent_completed_20261016/active_layers/as_copy_perceiver"),
        {6, 7, 8, 11, 12},
        "as_copy",
    ),
    "as_copy_grid_middle_step118005": (
        Path("diag_out/attn_recent_completed_20261016/active_layers/as_copy_grid_middle"),
        {6, 7, 8, 11, 12},
        "as_copy",
    ),
    "as_copy_grid_all_preserve_mass_step070000": (
        Path("diag_out/spatial_share_20261022/as_copy_grid_all_preserve_mass"),
        set(range(30)),
        "as_copy",
    ),
    "raw_omega_sidecar_step118005": (
        Path("diag_out/full_layer_attention_20261019/video_guided_raw_omega_sidecar"),
        {6, 7, 8, 11, 12},
        "sidecar",
    ),
    "vs_key_alignment_step118005": (
        Path("diag_out/full_layer_attention_20261020/vs_key_alignment"),
        {25, 26, 27, 29},
        "vska",
    ),
    "vs_position_mask_step118005": (
        Path("diag_out/spatial_share_20261022/vs_position_mask"),
        set(range(30)),
        "prefill_only",
    ),
    "vs_position_pair_step118005": (
        Path("diag_out/spatial_share_20261022/vs_position_pair"),
        set(range(30)),
        "prefill_only",
    ),
}


def _success_rates(label: str, results_root: Path) -> dict[str, object]:
    """Load exact-tag task summaries, keeping the latest duplicate per task."""
    tag = SUCCESS_TAGS.get(label)
    if tag is None:
        return {
            "success_tag": "",
            "success_tasks": 0,
            "success_tasks_expected": EXPECTED_TASKS,
            "success_complete": False,
            "clean_success_rate": "",
            "random_success_rate": "",
            "combined_success_rate": "",
        }
    per_task: dict[str, tuple[float, float]] = {}
    for path in sorted((results_root / tag).glob("*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for task in payload.get("per_task", []):
            per_task[str(task["task_name"])] = (
                float(task["clean_success_rate"]),
                float(task["random_success_rate"]),
            )
    if not per_task:
        return {
            "success_tag": tag,
            "success_tasks": 0,
            "success_tasks_expected": EXPECTED_TASKS,
            "success_complete": False,
            "clean_success_rate": "",
            "random_success_rate": "",
            "combined_success_rate": "",
        }
    clean = sum(value[0] for value in per_task.values()) / len(per_task)
    random = sum(value[1] for value in per_task.values()) / len(per_task)
    return {
        "success_tag": tag,
        "success_tasks": len(per_task),
        "success_tasks_expected": EXPECTED_TASKS,
        "success_complete": len(per_task) == EXPECTED_TASKS,
        "clean_success_rate": clean,
        "random_success_rate": random,
        "combined_success_rate": 0.5 * (clean + random),
    }


def _native_spatial_mass(data: np.lib.npyio.NpzFile) -> float:
    attention = np.asarray(data["action_to_key"], dtype=np.float64)
    order = [str(value) for value in data["key_order"]]
    lengths = [int(value) for value in data["key_lens"]]
    if attention.ndim != 2 or attention.shape[1] != sum(lengths):
        raise ValueError("Invalid action/key attention dimensions")
    cursor = 0
    for name, length in zip(order, lengths):
        if name == "spatial":
            if length % 2:
                raise ValueError(
                    f"Expected current/future spatial halves, got spatial length {length}"
                )
            current_length = length // 2
            return float(
                attention[:, cursor : cursor + current_length].sum(-1).mean()
            )
        cursor += length
    return 0.0


def _attention_shares(label: str) -> dict[str, object]:
    """Average all-query mass over steps 0/9 and mechanism-active layers."""
    if label == "original_direct_step118005":
        path = Path(
            "diag_out/direct_attention_20261021/original_direct/"
            "direct_attention_allocation.csv"
        )
        with path.open(newline="", encoding="utf-8") as handle:
            records = [
                row for row in csv.DictReader(handle)
                if row["group"] == "all" and int(row["step"]) in {0, 9}
            ]
        return {
            "native_spatial_attention_rate": sum(
                float(row["spatial_native_pct"]) for row in records
            ) / (100 * len(records)),
            "effective_spatial_route_rate": sum(
                float(row["effective_raw_omega_routing_pct"]) for row in records
            ) / (100 * len(records)),
            "spatial_route_kind": "overlapping pre-gate raw-Omega route",
            "attention_records": len(records),
        }

    source = ATTENTION_SOURCES.get(label)
    if source is None:
        return {
            "native_spatial_attention_rate": "",
            "effective_spatial_route_rate": "",
            "spatial_route_kind": "not captured",
            "attention_records": 0,
        }
    root, layers, kind = source
    native_values: list[float] = []
    effective_values: list[float] = []
    for path in sorted(root.glob("hanging_mug/**/numeric/*_avg.npz")):
        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta["step_idx"]) not in {0, 9} or int(meta["layer_idx"]) not in layers:
            continue
        with np.load(path, allow_pickle=False) as data:
            native = _native_spatial_mass(data)
            native_values.append(native)
            if kind == "as_copy":
                effective_values.append(
                    float(np.asarray(data["as_copy_all_copied_keys"], dtype=np.float64).sum())
                )
            elif kind == "sidecar":
                # This variant explicitly uses native A->S mass as the
                # overlapping raw-Omega sidecar routing mass.
                effective_values.append(native)
            elif kind == "vska":
                weights = np.asarray(data["vska_attn_spatial_effective"], dtype=np.float64)
                effective_values.append(float(weights.sum(-1).mean()))
    if not native_values:
        raise ValueError(f"No matching attention records for {label} under {root}")
    return {
        "native_spatial_attention_rate": float(np.mean(native_values)),
        "effective_spatial_route_rate": (
            float(np.mean(effective_values)) if effective_values else ""
        ),
        "spatial_route_kind": {
            "as_copy": "effective copied A->S mass",
            "sidecar": "overlapping pre-gate raw-Omega route",
            "vska": "effective native A->S after key alignment",
            "prefill_only": "no separate action route; V/S prefill only",
        }[kind],
        "attention_records": len(native_values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/mnt/data/oss/data/evaluate_results/robotwin"),
    )
    args = parser.parse_args()

    rows = []
    for summary_path in sorted(args.root.glob("*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        local_path = summary_path.with_name("local_effect_by_layer.csv")
        with local_path.open(newline="", encoding="utf-8") as handle:
            local = list(csv.DictReader(handle))
        calls = sum(int(row["calls"]) for row in local)
        weighted_ratio = sum(
            float(row["correction_to_base_rms_mean"]) * int(row["calls"])
            for row in local
        ) / max(calls, 1)
        max_ratio = max(
            (float(row["correction_to_base_rms_mean"]) for row in local),
            default=float("nan"),
        )
        row = {
                "label": summary["label"],
                "step": summary["checkpoint"].rsplit("/", 1)[-1].removesuffix(".pt"),
                "intervention": summary["intervention"],
                "local_correction_to_base_mean": weighted_ratio,
                "local_correction_to_base_max_layer": max_ratio,
                "action_normalized_rmse": summary["normalized_action_rmse"],
                "action_cosine_similarity": summary["action_cosine_similarity"],
                "action_max_abs_delta": summary["action_max_abs_delta"],
                "task": summary["task"],
                "seed": summary["seed"],
                "result_dir": str(summary_path.parent),
            }
        row.update(_success_rates(summary["label"], args.results_root))
        row.update(_attention_shares(summary["label"]))
        rows.append(row)
    rows.sort(key=lambda row: float(row["action_normalized_rmse"]), reverse=True)

    output_csv = args.root / "cross_model_branch_effect.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["label"])
        writer.writeheader()
        writer.writerows(rows)

    report = [
        "# Spatial branch causal-effect pilot",
        "",
        "Protocol: one held-out `hanging_mug` observation, episode 0 middle frame, "
        "10 denoising steps and seed 0. Each checkpoint is run twice with identical "
        "inputs/noise; the second run disables only the named mechanism.",
        "",
        "`local/base` is the per-layer correction RMS divided by the receiver's "
        "base attention-output RMS, averaged over calls. `action Δ` is the final "
        "action RMSE divided by baseline action RMS.",
        "",
        "| checkpoint | Native A→S-current | Effective spatial route | local/base | action Δ | combined SR | SR coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["combined_success_rate"] == "":
            clean_text = random_text = combined_text = "—"
        else:
            clean_text = f"{100 * float(row['clean_success_rate']):.1f}%"
            random_text = f"{100 * float(row['random_success_rate']):.1f}%"
            combined_text = f"{100 * float(row['combined_success_rate']):.1f}%"
        native_text = (
            "—" if row["native_spatial_attention_rate"] == ""
            else f"{100 * float(row['native_spatial_attention_rate']):.1f}%"
        )
        effective_text = (
            "—" if row["effective_spatial_route_rate"] == ""
            else f"{100 * float(row['effective_spatial_route_rate']):.1f}%"
        )
        report.append(
            f"| {row['label']} | {native_text} | {effective_text} | "
            f"{100 * float(row['local_correction_to_base_mean']):.4f}% | "
            f"{100 * float(row['action_normalized_rmse']):.3f}% | "
            f"{combined_text} | "
            f"{row['success_tasks']}/{row['success_tasks_expected']} |"
        )
    report.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- This measures causal sensitivity on one fixed observation, not whether the change is beneficial.",
            "- Success rates are five-task macro averages; rows below 5/5 coverage are explicitly partial.",
            "- Attention shares use one fixed `hanging_mug` observation, all action queries, denoise steps 0/9, and each mechanism's active layers.",
            "- Native A→S-current is exclusive shared-softmax mass onto current-observation spatial keys; future-target keys are excluded. Effective spatial routes can overlap video mass and therefore must not be added to Native A→S.",
            "- V/S-position changes video/spatial prefill representations and has no separate action-level spatial route, so its effective-route cell is intentionally blank.",
            "- Local ratios from different receiver types (action versus video/spatial prefill) are not directly interchangeable.",
            "- A tiny local correction can accumulate through denoising; use the paired action metric as the end-to-end check.",
            "- Direct future-anti is pending because its run has no saved checkpoint yet.",
            "- The all-layer preserve-mass model is reported at its latest available step 70k, not as a completed 118005-step model.",
        ]
    )
    (args.root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    if rows:
        labels = [str(row["label"]).replace("_step118005", "") for row in rows]
        local = [100 * float(row["local_correction_to_base_mean"]) for row in rows]
        action = [100 * float(row["action_normalized_rmse"]) for row in rows]
        figure, axes = plt.subplots(1, 3, figsize=(21, max(5, 0.55 * len(rows))))
        y = list(range(len(rows)))
        axes[0].barh(y, local, color="#4c78a8")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("mean local correction / base RMS (%) — log scale")
        axes[0].set_yticks(y, labels)
        axes[0].invert_yaxis()
        axes[1].barh(y, action, color="#f58518")
        axes[1].set_xlabel("paired action normalized RMSE (%)")
        axes[1].set_yticks(y, labels)
        axes[1].invert_yaxis()
        success = [
            100 * float(row["combined_success_rate"])
            if row["combined_success_rate"] != ""
            else 0.0
            for row in rows
        ]
        bars = axes[2].barh(y, success, color="#54a24b")
        for bar, row in zip(bars, rows):
            if not bool(row["success_complete"]):
                bar.set_hatch("//")
        axes[2].set_xlabel("clean/random combined success rate (%)")
        axes[2].set_xlim(0, 100)
        axes[2].set_yticks(y, labels)
        axes[2].invert_yaxis()
        figure.suptitle("Spatial/fusion branch causal-effect pilot")
        figure.tight_layout()
        figure.savefig(args.root / "branch_effect_comparison.png", dpi=180)
        plt.close(figure)
    print(f"wrote {output_csv}")
    print(f"wrote {args.root / 'REPORT.md'}")
    print(f"wrote {args.root / 'branch_effect_comparison.png'}")


if __name__ == "__main__":
    main()
