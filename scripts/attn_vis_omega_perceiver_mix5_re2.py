#!/usr/bin/env python3
"""Attention visualization for August omega_perceiver_*_mix5_re2 final ckpts.

  conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
  cd /mnt/data/nas/yangrc/project/FastWAM
  PYTHONPATH=src ATTN_VIS_CASES=64,128 python scripts/attn_vis_omega_perceiver_mix5_re2.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Reuse helpers from the existing smoke script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from smoke_attn_vis_two_models import run_case  # noqa: E402
import smoke_attn_vis_two_models as smoke  # noqa: E402

CKPT_ROOT = Path(
    "/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver"
)

# run_id from training logs; all finished at step_118005.pt
CASES = [
    {
        "name": "omega_perceiver_32_mix5_re2",
        "tag": "omega_perceiver_32_mix5_re2",
        "latents": 32,
        "run_id": "2026-08-28_18-26-22",
    },
    {
        "name": "omega_perceiver_64_mix5_re2",
        "tag": "omega_perceiver_64_mix5_re2",
        "latents": 64,
        "run_id": "2026-08-27_00-08-59",
    },
    {
        "name": "omega_perceiver_128_mix5_re2",
        "tag": "omega_perceiver_128_mix5_re2",
        "latents": 128,
        "run_id": "2026-08-28_18-25-53",
    },
    {
        "name": "omega_perceiver_256_mix5_re2",
        "tag": "omega_perceiver_256_mix5_re2",
        "latents": 256,
        "run_id": "2026-08-28_09-06-30",
    },
]


def _expand(case: dict) -> dict:
    run_dir = CKPT_ROOT / case["run_id"]
    ckpt = run_dir / "checkpoints" / "weights" / "step_118005.pt"
    stats = run_dir / "dataset_stats.json"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    if not stats.is_file():
        raise FileNotFoundError(stats)
    return {
        "name": case["name"],
        "tag": case["tag"],
        "task": "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver",
        "ckpt": str(ckpt),
        "stats": str(stats),
        "overrides": [
            "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
            f"model.spatial_perceiver_num_latents={case['latents']}",
        ],
    }


def main():
    which = os.environ.get("ATTN_VIS_CASES", "64,128")
    wanted = {x.strip() for x in which.split(",") if x.strip()}
    selected = []
    for c in CASES:
        key = str(c["latents"])
        if which == "all" or key in wanted or c["name"] in wanted or c["tag"] in wanted:
            selected.append(_expand(c))
    if not selected:
        raise SystemExit(f"No cases matched ATTN_VIS_CASES={which!r}")

    out = Path(os.environ.get("FASTWAM_ATTN_VIS_DIR", str(ROOT / "attn_vis_omega_perceiver_mix5_re2")))
    os.environ["FASTWAM_ATTN_VIS_DIR"] = str(out)
    smoke.VIS_ROOT = out
    out.mkdir(parents=True, exist_ok=True)

    print(f"Output -> {out}")
    for case in selected:
        run_case(case)
    print(f"\nDone. Figures under: {out}")


if __name__ == "__main__":
    main()
