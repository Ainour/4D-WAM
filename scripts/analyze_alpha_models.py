#!/usr/bin/env python3
"""Attention visualization + per-layer alpha statistics for alpha-series checkpoints.

Covers the two finished alpha experiments:
  * layer-alpha   (`robotwin_..._as_copy_layer_alpha`):  one learned logit per layer,
                   alpha = sigmoid(logit), fixed across tasks/heads/queries/frames.
  * dynamic-alpha (`robotwin_..._as_copy_dynamic_alpha`): per-layer MLP gate outputs
                   [B,1,A,1] alpha conditioned on the current frame's full-width features.

What this script does, in a single pass per model (one model load):
  1. Runs ``infer_action`` on several demo frames per task with attention recording
     enabled, dumping the same action->video / action->spatial overlays produced by
     ``scripts/diag_trained_anticollapse_attn.py`` (open-loop, fixed frames).
  2. Collects per-layer alpha statistics.

Outputs (under --out-dir):
  - ``<task>/frame_<idx>/``        attention overlays (image/, latent/, numeric/, overview/)
  - ``alpha_stats.csv``            per-layer alpha table
  - ``alpha_stats.json``           same table + metadata
  - ``alpha_vs_layer.png``         alpha vs layer figure

Interpretation boundaries (see AGENTS.md / docs/as_copy_*_alpha_20261025.md):
  - alpha is the blend coefficient between native spatial distribution and video-guided
    copy distribution (alpha=1 -> all copy), NOT a spatial residual gate.
  - These are open-loop, fixed-demo-frame diagnostics; they are not closed-loop
    success-rate evidence.

Reuses model-loading and frame helpers from ``scripts/diag_trained_anticollapse_attn.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.diag_trained_anticollapse_attn import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_DATA_ROOT,
    _proprio,
    _read_rgb_frame,
    _robotwin_stitch,
    load_model,
)
from scripts.load_text_embed_cache import (  # noqa: E402
    load_task_from_dataset,
    load_text_embed_cache,
)

DEFAULT_TASKS = [
    "hanging_mug",
    "move_stapler_pad",
    "open_microwave",
    "place_can_basket",
    "turn_switch",
]

# Per-layer metric names emitted by MoTActionSpatialLayerAlpha / MoTActionSpatialDynamicAlpha.
DYNAMIC_METRICS = ["alpha_mean", "alpha_std", "alpha_min", "alpha_max", "alpha_slope"]


def _run_frame(
    model,
    processor,
    task_name: str,
    ds: Path,
    cache_dir: Path,
    frame_index: int,
    episode: int,
    camera: str,
    left_wrist_camera: str,
    right_wrist_camera: str,
    horizon: int,
    num_inference_steps: int,
    vis_steps: list[int],
    vis_layers: list[int],
    vis_dir: Path,
    vis_tag: str,
) -> None:
    """Run one infer_action on a single demo frame and write attention overlays."""
    video_root = ds / "videos" / "chunk-000"
    mp4 = video_root / f"observation.images.{camera}" / f"episode_{episode:06d}.mp4"
    left_mp4 = video_root / f"observation.images.{left_wrist_camera}" / f"episode_{episode:06d}.mp4"
    right_mp4 = video_root / f"observation.images.{right_wrist_camera}" / f"episode_{episode:06d}.mp4"

    task_str = load_task_from_dataset(0, ds)
    emb = load_text_embed_cache(task=task_str, cache_dir=str(cache_dir))
    ctx = emb["context"].clone()
    mask = emb["mask"].clone()
    ctx[~mask] = 0.0
    mask = torch.ones_like(mask)
    context = ctx.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
    context_mask = mask.unsqueeze(0).to(device=model.device, dtype=torch.bool)

    rgb = _read_rgb_frame(mp4, frame_index)
    left_rgb = _read_rgb_frame(left_mp4, frame_index)
    right_rgb = _read_rgb_frame(right_mp4, frame_index)
    stitch = _robotwin_stitch(rgb, left_rgb, right_rgb)
    image = (
        torch.from_numpy(stitch).permute(2, 0, 1).unsqueeze(0)
        .to(device=model.device, dtype=model.torch_dtype)
    )
    image = image * (2.0 / 255.0) - 1.0

    cams = torch.stack(
        [
            torch.from_numpy(view).permute(2, 0, 1).contiguous()
            for view in (rgb, left_rgb, right_rgb)
        ],
        dim=0,
    )
    vggt = processor.load_and_preprocess_images(cams)
    if not isinstance(vggt, torch.Tensor):
        vggt = torch.stack(list(vggt), dim=0)
    vggt = vggt.to(device=model.device, dtype=model.torch_dtype)

    vis_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        model.infer_action(
            prompt=None,
            context=context,
            context_mask=context_mask,
            input_image=image,
            action_horizon=int(horizon),
            proprio=_proprio(model, processor),
            num_inference_steps=int(num_inference_steps),
            seed=0,
            rand_device="cpu",
            tiled=False,
            vis_dir=str(vis_dir),
            vis_steps=vis_steps,
            vis_layers=vis_layers,
            vis_tag=vis_tag,
            enable_attn_vis=True,
            vggt_image_is_pad=vggt,
        )


def _read_alpha_metrics(model, num_layers: int, frame_records: dict[int, list[dict]]) -> None:
    """Read the per-layer alpha metrics left behind by the last infer_action call."""
    metrics = getattr(model.mot, "_as_alpha_metrics", {})
    for layer in range(num_layers):
        rec = {}
        for name in DYNAMIC_METRICS:
            key = f"metric_as_dynamic_alpha/{name}/layer_{layer:02d}"
            if key not in metrics:
                raise RuntimeError(f"Missing dynamic-alpha metric {key}; is this a dynamic-alpha model?")
            rec[name] = float(metrics[key].detach().cpu().item())
        frame_records[layer].append(rec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["layer", "dynamic"], required=True)
    parser.add_argument(
        "--eval-config", type=Path, required=True,
        help="Resolved eval YAML saved beside a success-rate result (provides ckpt+stats+model).",
    )
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-indices", type=str, default="0,16,32")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--vis-steps", type=str, default="0,-1")
    parser.add_argument("--vis-layers", type=str, default="0,14,29")
    parser.add_argument("--vis-tag", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    eval_cfg = OmegaConf.load(args.eval_config)
    ckpt = Path(str(OmegaConf.select(eval_cfg, "ckpt")))
    stats = Path(str(OmegaConf.select(eval_cfg, "EVALUATION.dataset_stats_path")))
    horizon = OmegaConf.select(eval_cfg, "EVALUATION.action_horizon") or 32
    vis_tag = args.vis_tag or f"alpha_{args.model}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[alpha] model={args.model} ckpt={ckpt} stats={stats}", flush=True)

    model, processor, _cfg = load_model(
        ckpt, stats, "", 128, args.device, eval_config=args.eval_config
    )
    num_layers = model.mot.num_layers
    print(f"[alpha] loaded, num_layers={num_layers}, device={args.device}", flush=True)

    vis_steps = [int(x) for x in args.vis_steps.split(",") if x.strip() != ""]
    vis_layers = [int(x) for x in args.vis_layers.split(",") if x.strip() != ""]
    frame_indices = [int(x) for x in args.frame_indices.split(",") if x.strip() != ""]

    # ---- layer-alpha: alpha is a fixed per-layer scalar in the checkpoint ----
    layer_alpha: dict[int, float] = {}
    if args.model == "layer":
        logits = model.mot.as_alpha_logits.float()
        layer_alpha = {i: float(torch.sigmoid(logits[i]).item()) for i in range(num_layers)}

    # ---- dynamic-alpha: accumulate per-layer metrics across frames/tasks ----
    frame_records: dict[int, list[dict]] = {i: [] for i in range(num_layers)}

    for task_name in args.tasks:
        ds = args.data_root / task_name
        for frame_index in frame_indices:
            vis_dir = args.out_dir / task_name / f"frame_{frame_index:02d}"
            print(f"[alpha] {task_name} frame={frame_index}", flush=True)
            _run_frame(
                model, processor, task_name, ds, args.cache_dir,
                frame_index=frame_index, episode=args.episode,
                camera="cam_high", left_wrist_camera="cam_left_wrist",
                right_wrist_camera="cam_right_wrist",
                horizon=int(horizon), num_inference_steps=args.num_inference_steps,
                vis_steps=vis_steps, vis_layers=vis_layers, vis_dir=vis_dir,
                vis_tag=f"{vis_tag}_{task_name}_f{frame_index:02d}",
            )
            if args.model == "dynamic":
                _read_alpha_metrics(model, num_layers, frame_records)

    # ---- aggregate and write ----
    rows: list[dict] = []
    for layer in range(num_layers):
        row = {"layer": layer}
        if args.model == "layer":
            row["alpha"] = layer_alpha[layer]
        else:
            samples = frame_records[layer]
            means = [s["alpha_mean"] for s in samples]
            row["alpha_mean"] = statistics.fmean(means)
            row["alpha_mean_std"] = statistics.stdev(means) if len(means) > 1 else 0.0
            row["alpha_min"] = min(s["alpha_min"] for s in samples)
            row["alpha_max"] = max(s["alpha_max"] for s in samples)
            row["alpha_std_typ"] = statistics.fmean(s["alpha_std"] for s in samples)
            row["alpha_slope"] = statistics.fmean(s["alpha_slope"] for s in samples)
            row["n_frames"] = len(samples)
        rows.append(row)

    csv_path = args.out_dir / "alpha_stats.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "model": args.model,
        "checkpoint": str(ckpt),
        "dataset_stats": str(stats),
        "eval_config": str(args.eval_config),
        "frame_indices": frame_indices,
        "tasks": args.tasks,
        "num_inference_steps": args.num_inference_steps,
        "note": "Open-loop, fixed demo frames; alpha is the native/copy blend coefficient, "
                "not a spatial residual gate. Not closed-loop success-rate evidence.",
    }
    json_path = args.out_dir / "alpha_stats.json"
    json_path.write_text(json.dumps({**meta, "layers": rows}, indent=2) + "\n")

    _plot_alpha(rows, args.model, args.out_dir / "alpha_vs_layer.png", num_layers)
    print(f"[alpha] wrote {csv_path}", flush=True)
    print(f"[alpha] wrote {json_path}", flush=True)


def _plot_alpha(rows: list[dict], model: str, out_png: Path, num_layers: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = [r["layer"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    if model == "layer":
        alpha = [r["alpha"] for r in rows]
        ax.plot(layers, alpha, marker="o", markersize=4, linewidth=1.6, label="layer-alpha (fixed per layer)")
        ax.axhline(0.9, color="gray", linestyle="--", linewidth=1, label="init 0.9")
    else:
        mean = np.asarray([r["alpha_mean"] for r in rows], dtype=np.float64)
        lo = np.asarray([r["alpha_min"] for r in rows], dtype=np.float64)
        hi = np.asarray([r["alpha_max"] for r in rows], dtype=np.float64)
        ax.plot(layers, mean, marker="o", markersize=4, linewidth=1.6, label="dynamic-alpha mean")
        ax.fill_between(layers, lo, hi, alpha=0.25, color="tab:blue", label="min/max across frames")
        ax.axhline(0.9, color="gray", linestyle="--", linewidth=1, label="init 0.9")
    ax.set_xlabel("layer")
    ax.set_ylabel("alpha")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(range(0, num_layers, 2))
    ax.set_title(f"alpha vs layer ({model}-alpha)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
