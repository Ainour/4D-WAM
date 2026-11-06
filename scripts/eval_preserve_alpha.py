#!/usr/bin/env python3
"""Evaluate one fixed checkpoint, optionally sweeping inference alpha.

Uses the existing YRC single-task entry with explicit physical GPU selection.
No checkpoint-step search. --dry-run performs config/path checks without GPUs.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "robotwin_uncond_3cam_384_1e-4_select_yrc_"
TASKS = ["hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch"]
TASK_CONFIGS = {
    "sweep": PREFIX + "mot_dit_perceiver_future_as_copy_grid_all_preserve_mass",
    "preserve": PREFIX + "mot_dit_perceiver_future_as_copy_grid_all_preserve_mass",
    "fixed_half": PREFIX + "as_copy_fixed_alpha_half",
    "layer": PREFIX + "as_copy_layer_alpha",
    "grid_control": PREFIX + "mot_dit_perceiver_future_anticollapse_grid_pool",
}


def save_summary(run_dir: Path, metadata: dict, rows: list[dict]) -> None:
    """Save completed task/domain results, without treating missing jobs as zero."""
    payload = dict(metadata, results=rows)
    (run_dir / "alpha_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (run_dir / "alpha_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "domain", "success_rate", "episodes"])
        writer.writeheader()
        writer.writerows(rows)


def read_success_rate(path: Path) -> float:
    values = []
    for line in path.read_text().splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            continue
    if not values or not math.isfinite(values[-1]) or not 0 <= values[-1] <= 1:
        raise ValueError(f"Missing/invalid success rate in {path}")
    return values[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=list(TASK_CONFIGS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--alphas", default="0,0.5,1")
    parser.add_argument("--seed", type=int, default=43, help="43 for development; 42 for original formal protocol")
    parser.add_argument("--episodes", type=int, default=100, help="Per task/domain")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpu < 0 or args.episodes < 1 or args.seed < 0:
        parser.error("GPU/seed must be nonnegative; episodes must be positive")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag):
        parser.error("Use a simple tag without slashes")
    ckpt = args.checkpoint.expanduser().resolve(strict=True)
    if not ckpt.is_file():
        parser.error("Checkpoint must be a file")
    run_dir = ckpt.parents[2]
    source = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = source["model"]
    stats = run_dir / "dataset_stats.json"
    if not stats.is_file():
        parser.error(f"Missing normalization statistics: {stats}")
    target = str(model["_target_"])
    if args.mode in {"sweep", "preserve", "fixed_half"}:
        if not target.endswith("create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle"):
            parser.error("This mode requires a Preserve-mass checkpoint, not old hard-copy")
        if model.get("as_copy_middle_layers") != list(range(30)):
            parser.error("Checkpoint must have been trained with all 30 layers")
        expected_alpha = 0.5 if args.mode == "fixed_half" else 1.0
        if model.get("as_copy_scale") != expected_alpha:
            parser.error(f"This mode expects training alpha={expected_alpha}")
    elif args.mode == "layer":
        if target != "fastwam.models.wan22.yrc_fastwam_as_copy_layer_alpha.create_as_copy_layer_alpha":
            parser.error("Layer mode requires a learned layer-alpha checkpoint")
    elif not target.endswith("create_yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool"):
        parser.error("grid_control requires the original native GridPool checkpoint")
    alphas = [None]
    if args.mode == "sweep":
        try:
            alphas = [float(value) for value in args.alphas.split(",")]
        except ValueError:
            parser.error("--alphas must be comma-separated numbers")
        if not alphas or any(not math.isfinite(a) or not 0 <= a <= 1 for a in alphas):
            parser.error("Each alpha must be finite and in [0,1]")
        if len(set(alphas)) != len(alphas):
            parser.error("Repeated alpha values are not allowed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    local_root = ROOT / "diag_out" / "preserve_alpha_eval"
    oss_root = Path("/mnt/data/oss/data/evaluate_results/robotwin")
    env = dict(os.environ, FASTWAM_LOCAL_RESULTS_ROOT=str(local_root))
    # Diagnostic seed overrides would silently invalidate the declared protocol.
    if env.get("FASTWAM_EVAL_START_SEED", "").strip():
        parser.error("Unset FASTWAM_EVAL_START_SEED to use the declared evaluation seed")
    for alpha in alphas:
        suffix = "" if alpha is None else "_alpha" + format(alpha, ".6g").replace(".", "p")
        tag = f"{args.tag}{suffix}_evalseed{args.seed}"
        local_run, oss_run = local_root / tag / stamp, oss_root / tag / stamp
        rows = []
        for task in dict.fromkeys(args.tasks):
            command = [
                sys.executable, "experiments/robotwin/eval_robotwin_single_yrc.py",
                f"task={TASK_CONFIGS[args.mode]}", f"ckpt={ckpt}",
                f"gpu_id={args.gpu}",
                f"EVALUATION.task_name={task}", "EVALUATION.policy_name=fastwam_policy_yrc",
                "EVALUATION.instruction_type=unseen", f"EVALUATION.eval_num_episodes={args.episodes}",
                "EVALUATION.num_inference_steps=10", "EVALUATION.replan_steps=24",
                f"EVALUATION.dataset_stats_path={stats}",
                f"EVALUATION.output_dir={local_run}",
                f"+EVALUATION.ckpt_tag={tag}",
                "+EVALUATION.results_root=/mnt/data/oss/data/evaluate_results/robotwin",
                f"seed={args.seed}", "mixed_precision=bf16",
                "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
            ]
            if alpha is not None:
                command.append(f"model.as_copy_scale={alpha}")
            if args.mode == "layer":
                command.extend([
                    f"model.as_alpha_init={model['as_alpha_init']}",
                    "model.as_alpha_init_checkpoint=null",
                ])
            for domain, task_config in (("clean", "demo_clean"), ("random", "demo_randomized")):
                phase_command = [*command, f"EVALUATION.task_config={task_config}"]
                print(f"FASTWAM_LOCAL_RESULTS_ROOT={shlex.quote(str(local_root))} {shlex.join(phase_command)}", flush=True)
                if args.dry_run:
                    continue
                subprocess.run(phase_command, cwd=ROOT, env=env, check=True)
                rate = read_success_rate(local_run / task / f"_result_{domain}.txt")
                rows.append(dict(task=task, domain=domain, success_rate=rate, episodes=args.episodes))
                save_summary(local_run, {
                    "checkpoint": str(ckpt), "mode": args.mode, "alpha": alpha,
                    "seed": args.seed, "requested_tasks": args.tasks,
                    "complete": len(rows) == 2 * len(set(args.tasks)),
                }, rows)
                oss_run.mkdir(parents=True, exist_ok=True)
                for filename in ("alpha_summary.json", "alpha_summary.csv"):
                    shutil.copy2(local_run / filename, oss_run / filename)


if __name__ == "__main__":
    main()
