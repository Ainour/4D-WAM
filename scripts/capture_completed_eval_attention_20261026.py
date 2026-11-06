#!/usr/bin/env python3
"""Capture missing action attention for checkpoints with RoboTwin test results.

Each capture uses the resolved eval YAML saved beside its success-rate result,
so checkpoint and model settings match the tested run. One demonstration frame
is captured; it is not a success/failure rollout.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("/mnt/data/oss/data/evaluate_results/robotwin")
OUT = ROOT / "diag_out/completed_eval_attention_20261026"
SAMPLED_LAYERS = (0, 4, 7, 9, 11, 12, 15, 18, 19, 20, 23, 28, 29)
SPECS = {
    "bidirectional_coattention": "mix5_bidirectional_coattention_step118005",
    "bilinear_fusion": "mix5_bilinear_fusion_step118005",
    "common_private": "mix5_common_private_step118005",
    "complementary_omega_old": "mix5_complementary_omega_step118005",
    "complementary_omega_20261009": "mix5_complementary_omega_20261009_step118005",
    "complementary_omega_sidecar": "mix5_complementary_omega_sidecar_step118005",
    "cross_modal_prediction": "mix5_cross_modal_prediction_step118005",
    "disagreement_refinement": "mix5_disagreement_refinement_step118005",
    "fusion_tokens": "mix5_fusion_tokens_step118005",
    "geohat": "mix5_geohat_step118005",
    "multiscale_deformable_fusion_old": "mix5_multiscale_deformable_fusion_step118005",
    "point_aligned_3d_fusion": "mix5_point_aligned_3d_fusion_step118005",
    "prediction_level_fusion": "mix5_prediction_level_fusion_step118005",
    "spatial_relations": "mix5_spatial_relations_step118005",
    "vgdp": "mix5_vgdp_step118005",
    "spatial_future_anti_head_rope_step118005": "mix5_spatial_future_anti_head_rope_step118005",
    "video_action_mot_direct_control": "mix5_video_action_mot_direct_control_step118005",
}


def completed_eval(tag: str) -> tuple[Path, dict, int, str]:
    """Return a valid eval config, preferring hanging_mug, and task coverage."""
    valid: list[tuple[str, Path]] = []
    completed_tasks = set()
    for summary in sorted((RESULTS / tag).glob("*/summary.csv")):
        with summary.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                task = row.get("task_name")
                if not task or task == "__overall__":
                    continue
                config = summary.parent / f"eval_config_{task}.yaml"
                if not config.is_file() or not row.get("clean_success_rate") or not row.get("random_success_rate"):
                    continue
                completed_tasks.add(task)
                valid.append((task, config))
    if not valid:
        raise FileNotFoundError(f"No completed result with eval config: {tag}")
    preferred = [item for item in valid if item[0] == "hanging_mug"]
    task, path = (preferred or valid)[-1]
    return path, yaml.safe_load(path.read_text(encoding="utf-8")), len(completed_tasks), task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(SPECS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = args.only or list(SPECS)
    manifest_path = OUT / "capture_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        tag = SPECS[name]
        target = OUT / "captures" / name
        config_path, config, tasks_complete, task = completed_eval(tag)
        checkpoint = Path(config["ckpt"])
        stats = Path(config["EVALUATION"]["dataset_stats_path"])
        record = {
            "tag": tag,
            "eval_config": str(config_path),
            "checkpoint": str(checkpoint),
            "dataset_stats": str(stats),
            "tasks_complete": tasks_complete,
            "task": task,
            "capture": str(target),
        }
        if not checkpoint.is_file() or not stats.is_file():
            record["status"] = "missing_checkpoint_or_stats"
            manifest[name] = record
            print(name, record["status"], flush=True)
            continue
        summary_path = target / "summary.json"
        if summary_path.exists():
            capture = json.loads(summary_path.read_text())
            if capture.get("ckpt") != str(checkpoint):
                raise ValueError(f"Existing capture uses another checkpoint: {summary_path}")
            record["status"] = "already_captured"
            manifest[name] = record
            print(name, record["status"], flush=True)
            continue
        command = [
            sys.executable, "-u", str(ROOT / "scripts/diag_trained_anticollapse_attn.py"),
            "--tasks", task,
            "--ckpt", str(checkpoint),
            "--stats", str(stats),
            "--eval-config", str(config_path),
            "--device", args.device,
            "--vis-steps", "9",
            "--vis-layers", ",".join(map(str, SAMPLED_LAYERS)),
            "--vis-tag", f"completed_eval_{name}",
            "--out-dir", str(target),
        ]
        if args.dry_run:
            record["status"] = "dry_run"
            manifest[name] = record
            print(name, record["status"], checkpoint, flush=True)
            continue
        print("START", name, checkpoint, flush=True)
        log_path = OUT / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       check=False)
        record["log"] = str(log_path)
        record["status"] = "captured" if completed.returncode == 0 and summary_path.exists() else "failed"
        record["exit_code"] = completed.returncode
        manifest[name] = record
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(record["status"].upper(), name, log_path, flush=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    sources = {}
    for name in SPECS:
        summary = OUT / "captures" / name / "summary.json"
        if summary.is_file():
            captured_tasks = list(json.loads(summary.read_text(encoding="utf-8"))["tasks"])
            sources[name] = {
                "source": f"completed_eval_attention_20261026/captures/{name}",
                "task": captured_tasks[0],
            }
    sources["as_copy_grid_all_preserve_mass_step118005"] = (
        "spatial_borrow_hypothesis_20261023/preserve_mass_task_captures"
    )
    (OUT / "sources.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
