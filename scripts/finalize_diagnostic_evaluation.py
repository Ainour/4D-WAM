#!/usr/bin/env python3
"""Discover one unique completed diagnostic run and build its final report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastwam.diagnostics.evaluation_report import read_manifest, write_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--diagnostics-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline-csv", type=Path, default=ROOT / ".result_analys/success_rates_latest.csv")
    ap.add_argument("--baseline-experiment", default="omega_perceiver_future_anticollapse_128_step118005")
    args = ap.parse_args()

    tag_root = args.results_root / args.tag
    result_files = []
    seen = set()
    suffix_to_domain = {"_result_clean.txt": "demo_clean", "_result_random.txt": "demo_randomized"}
    for path in sorted(tag_root.rglob("_result_*.txt")):
        domain = suffix_to_domain.get(path.name)
        if domain is None:
            continue
        task = path.parent.name
        cell = task, domain
        if cell in seen:
            raise ValueError(f"Duplicate completed task/domain under unique tag {args.tag}: {cell}")
        seen.add(cell)
        result_files.append({"path": str(path), "task": task, "domain": domain, "episodes": 100})
    expected_tasks = {"hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch"}
    expected = {(task, domain) for task in expected_tasks for domain in suffix_to_domain.values()}
    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    if missing or extra:
        raise RuntimeError(f"Refusing partial/mixed final report; missing={missing}, extra={extra}")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "baseline": "AntiCollapse-128",
        "runs": [
            {
                "name": "AntiCollapse-128",
                "rates_csv": str(args.baseline_csv.resolve()),
                "experiment": args.baseline_experiment,
            },
            {
                "name": "CrossModalPrediction-step118005-new-standard",
                "result_files": result_files,
                "trajectories": [
                    {
                        "path": str(args.diagnostics_root.resolve()),
                        "pair_group": "mix5-unseen-seed42-replan24-denoise10",
                    }
                ],
            },
        ],
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = read_manifest(manifest_path)
    write_report(report, args.out)
    print(f"Final report: {(args.out / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
