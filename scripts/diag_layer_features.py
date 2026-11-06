#!/usr/bin/env python3
"""Compare hidden video/spatial features across MoT depth.

This diagnostic records the output of every video and spatial expert block
during the one-time video+spatial cache prefill used by ``infer_action``.  It
does not inspect attention probabilities.  Outputs include raw CPU feature
tensors, per-layer statistics, within-modality CKA, cross-modal CKA, and token
RMS maps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from types import MethodType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.diag_trained_anticollapse_attn import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_DATA_ROOT,
    DEFAULT_TASKS,
    _proprio,
    _read_rgb_frame,
    _robotwin_stitch,
    load_model,
)
from scripts.load_text_embed_cache import load_task_from_dataset, load_text_embed_cache  # noqa: E402


DEFAULT_CKPT = Path(
    "/mnt/data/oss/data/ckpt/fastwam/"
    "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid/"
    "2026-10-12_06-18-53/checkpoints/weights/step_118005.pt"
)
DEFAULT_STATS = DEFAULT_CKPT.parents[2] / "dataset_stats.json"
DEFAULT_TASK_CFG = "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid"


def _stats(x: torch.Tensor, x_in: torch.Tensor) -> dict[str, float]:
    """Small scalar summary computed before features are moved to CPU."""
    xf = x.detach().float()
    x0 = x_in.detach().float()
    flat = xf.flatten(1)
    flat0 = x0.flatten(1)
    update = xf - x0
    cosine = torch.nn.functional.cosine_similarity(flat, flat0, dim=-1).mean()
    unit = torch.nn.functional.normalize(xf, dim=-1)
    gram = unit @ unit.transpose(-1, -2)
    n = xf.shape[1]
    offdiag = (
        gram.sum((-1, -2)) - gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    ) / max(n * (n - 1), 1)
    input_rms = x0.square().mean().sqrt()
    relative_update = torch.where(
        input_rms > 1e-8,
        update.square().mean().sqrt() / input_rms,
        torch.full_like(input_rms, float("nan")),
    )
    vals = torch.stack(
        [
            xf.square().mean().sqrt(),
            xf.std(unbiased=False),
            relative_update,
            cosine,
            offdiag.mean(),
        ]
    ).cpu().tolist()
    return dict(
        zip(
            ("rms", "std", "relative_update_rms", "input_output_cosine", "token_offdiag_cosine"),
            vals,
        )
    )


class PrefillFeatureCapture:
    """Instance-local wrapper around MoT post blocks; restores itself on exit."""

    def __init__(self, mot):
        self.mot = mot
        self.original = mot._apply_post_with_optional_checkpoint
        self.outputs: dict[str, list[torch.Tensor | None]] = {
            "video": [None] * mot.num_layers,
            "spatial": [None] * mot.num_layers,
        }
        self.rows: list[dict] = []
        self.block_map = {}
        for modality in self.outputs:
            expert = mot.mixtures[modality]
            for layer, block in enumerate(expert.blocks):
                self.block_map[id(block)] = (modality, layer)

    def __enter__(self):
        capture = self

        def wrapped(
            mot_self,
            block,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
            mixed_slice,
            context_payload,
        ):
            out = capture.original(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed_slice,
                context_payload=context_payload,
            )
            key = capture.block_map.get(id(block))
            if key is not None:
                modality, layer = key
                # Prefill visits each video/spatial block once. Guard against an
                # unexpected second call so the diagnostic cannot silently mix phases.
                if capture.outputs[modality][layer] is not None:
                    raise RuntimeError(f"duplicate {modality} layer {layer} feature capture")
                capture.outputs[modality][layer] = out.detach().to("cpu", dtype=torch.bfloat16)
                slices = [(modality, out, residual_x)]
                if modality == "spatial":
                    if out.shape[1] % 2:
                        raise RuntimeError(f"odd spatial token count at layer {layer}: {out.shape[1]}")
                    half = out.shape[1] // 2
                    slices = [
                        ("spatial_curr", out[:, :half], residual_x[:, :half]),
                        ("spatial_future", out[:, half:], residual_x[:, half:]),
                    ]
                for slice_name, slice_out, slice_in in slices:
                    row = {"modality": slice_name, "layer": layer,
                           "tokens": int(slice_out.shape[1]), "dim": int(slice_out.shape[2])}
                    row.update(_stats(slice_out, slice_in))
                    capture.rows.append(row)
            return out

        self.mot._apply_post_with_optional_checkpoint = MethodType(wrapped, self.mot)
        return self

    def __exit__(self, *exc):
        self.mot._apply_post_with_optional_checkpoint = self.original

    def validate(self):
        missing = [f"{m}:{i}" for m, xs in self.outputs.items() for i, x in enumerate(xs) if x is None]
        if missing:
            raise RuntimeError(f"missing prefill features: {missing}")


def _effective_rank(x: torch.Tensor) -> float:
    x = x.float().squeeze(0)
    x = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s.square()
    mass = p.sum()
    if mass <= 1e-12:
        return 0.0
    p = p / mass
    return float((-(p * p.clamp_min(1e-12).log()).sum()).exp())


def _centered_gram(x: torch.Tensor) -> torch.Tensor:
    x = x.float().reshape(-1, x.shape[-1])
    x = x - x.mean(0, keepdim=True)
    gram = x @ x.T
    gram = gram - gram.mean(0, keepdim=True) - gram.mean(1, keepdim=True) + gram.mean()
    return gram / gram.square().sum().sqrt().clamp_min(1e-12)


def _cka_matrix(left: list[torch.Tensor], right: list[torch.Tensor] | None = None) -> np.ndarray:
    right = left if right is None else right
    lg = [_centered_gram(x) for x in left]
    rg = lg if right is left else [_centered_gram(x) for x in right]
    return np.asarray([[float((a * b).sum()) for b in rg] for a in lg], dtype=np.float32)


def _plot_heatmap(matrix: np.ndarray, path: Path, title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(8.0, 7.0), constrained_layout=True)
    im = ax.imshow(matrix, origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    ticks = np.arange(0, matrix.shape[1], 5)
    yticks = np.arange(0, matrix.shape[0], 5)
    ax.set_xticks(ticks, ticks)
    ax.set_yticks(yticks, yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="linear CKA")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_trajectory(rows: list[dict], path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    metrics = [
        ("rms", "Feature RMS"),
        ("relative_update_rms", "Block update / input RMS"),
        ("input_output_cosine", "Input-output cosine"),
        ("effective_rank", "Centered token effective rank"),
    ]
    for ax, (key, title) in zip(axes.flat, metrics):
        for modality, label in (("video", "video"), ("spatial_curr", "spatial-current"),
                                ("spatial_future", "spatial-future")):
            selected = sorted((r for r in rows if r["modality"] == modality), key=lambda r: r["layer"])
            if not selected:
                continue
            ax.plot([r["layer"] for r in selected], [r[key] for r in selected], marker=".", label=label)
        ax.set_title(title)
        ax.set_xlabel("MoT block output layer")
        ax.grid(alpha=.25)
    axes[0, 0].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_token_maps(features: list[torch.Tensor], hw: tuple[int, int], path: Path, title: str):
    maps = []
    for x in features:
        token_rms = x.float().square().mean(-1).sqrt().mean(0)
        maps.append(token_rms.reshape(*hw).numpy())
    values = np.stack(maps)
    lo, hi = np.quantile(values, [.02, .98])
    fig, axes = plt.subplots(5, 6, figsize=(13, 10), constrained_layout=True)
    for layer, ax in enumerate(axes.flat):
        im = ax.imshow(values[layer], vmin=lo, vmax=hi, cmap="magma", aspect="auto")
        ax.set_title(f"L{layer}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title + " (token feature RMS; common color scale)")
    fig.colorbar(im, ax=axes, shrink=.65)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _channel_fingerprint(features: list[torch.Tensor], path: Path, title: str, bins: int = 128):
    rows = []
    for x in features:
        reduce_dims = tuple(range(x.ndim - 1))
        v = x.float().square().mean(reduce_dims).sqrt()
        usable = (v.numel() // bins) * bins
        rows.append(v[:usable].reshape(bins, -1).mean(1).numpy())
    values = np.stack(rows)
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    im = ax.imshow(values, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel(f"contiguous hidden-channel bin ({bins} bins)")
    ax.set_ylabel("MoT block output layer")
    ax.set_title(title + " channel RMS fingerprint")
    fig.colorbar(im, ax=ax, label="RMS")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--task-cfg", default=DEFAULT_TASK_CFG)
    parser.add_argument("--latents", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument("--num-inference-steps", type=int, default=1)
    parser.add_argument(
        "--out-dir", type=Path,
        default=ROOT / "diag_out" / f"as_copy_grid_layer_features_{datetime.now():%Y%m%d_%H%M%S}",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[features] device={device} ckpt={args.ckpt}")
    model, processor, cfg = load_model(args.ckpt, args.stats, args.task_cfg, args.latents, device)
    proprio = _proprio(model, processor)
    horizon = int(cfg.EVALUATION.action_horizon or 32)
    all_outputs = {"video": [], "spatial_curr": [], "spatial_future": []}
    scalar_rows = []
    task_meta = []

    for task_name in args.tasks:
        print(f"[features] task={task_name}")
        ds = args.data_root / task_name
        video_root = ds / "videos" / "chunk-000"
        paths = [video_root / f"observation.images.{cam}" / f"episode_{args.episode:06d}.mp4"
                 for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
        rgbs = [_read_rgb_frame(path, args.frame_index) for path in paths]
        stitch = _robotwin_stitch(*rgbs)
        image = torch.from_numpy(stitch).permute(2, 0, 1).unsqueeze(0).to(
            device=model.device, dtype=model.torch_dtype
        )
        image = image * (2.0 / 255.0) - 1.0

        # Match the existing evaluation helper: this tensor is temporal, and
        # infer_action consumes index 0 as the current VGGT observation.
        vggt = processor.load_and_preprocess_images(
            torch.stack([torch.from_numpy(rgbs[0]).permute(2, 0, 1).contiguous()] * 3)
        )
        if not isinstance(vggt, torch.Tensor):
            vggt = torch.stack(list(vggt), dim=0)
        vggt = vggt.to(device=model.device, dtype=model.torch_dtype)

        task_str = load_task_from_dataset(0, ds)
        emb = load_text_embed_cache(task=task_str, cache_dir=args.cache_dir)
        ctx = emb["context"].clone()
        mask = emb["mask"].clone()
        ctx[~mask] = 0.0
        context = ctx.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        context_mask = torch.ones_like(mask).unsqueeze(0).to(device=model.device, dtype=torch.bool)

        with torch.no_grad(), PrefillFeatureCapture(model.mot) as capture:
            out = model.infer_action(
                prompt=None, context=context, context_mask=context_mask, input_image=image,
                action_horizon=horizon, proprio=proprio,
                num_inference_steps=args.num_inference_steps, seed=0, rand_device="cpu",
                tiled=False, vggt_image_is_pad=vggt, enable_attn_vis=False,
            )
        capture.validate()
        video = [x for x in capture.outputs["video"] if x is not None]
        spatial = [x for x in capture.outputs["spatial"] if x is not None]
        if spatial[0].shape[1] % 2:
            raise RuntimeError(f"expected [current|future] spatial layout, got {spatial[0].shape}")
        split = spatial[0].shape[1] // 2
        spatial_curr = [x[:, :split] for x in spatial]
        spatial_future = [x[:, split:] for x in spatial]
        all_outputs["video"].append(video)
        all_outputs["spatial_curr"].append(spatial_curr)
        all_outputs["spatial_future"].append(spatial_future)

        base_rows = {(r["modality"], r["layer"]): r for r in capture.rows}
        for modality, xs in (("video", video), ("spatial_curr", spatial_curr),
                             ("spatial_future", spatial_future)):
            for layer, x in enumerate(xs):
                source = base_rows[(modality, layer)]
                row = {"task": task_name, "modality": modality, "layer": layer,
                       "tokens": int(x.shape[1]), "dim": int(x.shape[2]),
                       "rms": float(x.float().square().mean().sqrt()),
                       "std": float(x.float().std(unbiased=False)),
                       "effective_rank": _effective_rank(x),
                       "relative_update_rms": source["relative_update_rms"],
                       "input_output_cosine": source["input_output_cosine"],
                       "token_offdiag_cosine": float(_stats(x, x)["token_offdiag_cosine"])}
                scalar_rows.append(row)
        task_meta.append({"task": task_name, "instruction": task_str,
                          "action_shape": list(out["action"].shape), "videos": [str(p) for p in paths]})

    # [task][layer][B,S,D] -> one sample matrix per layer, concatenating tasks/tokens.
    aggregate = {}
    task_token_features = {}
    for modality, task_layers in all_outputs.items():
        task_token_features[modality] = [
            torch.cat([layers[i] for layers in task_layers], dim=0)
            for i in range(model.mot.num_layers)
        ]
        aggregate[modality] = [x.flatten(0, 1) for x in task_token_features[modality]]

    # Compute CKA within each task before averaging. Pooling all task/token
    # samples lets between-task offsets dominate the centered Gram matrix.
    video_cka = np.mean([_cka_matrix(layers) for layers in all_outputs["video"]], axis=0)
    spatial_cka = np.mean(
        [_cka_matrix(layers) for layers in all_outputs["spatial_curr"]], axis=0
    )
    # First 80 video tokens are the head-camera rows in the 12x10 stitched grid,
    # and align positionally with the 8x10 current spatial grid.
    cross_cka = np.mean(
        [
            _cka_matrix([x[:, :80] for x in video_layers], spatial_layers)
            for video_layers, spatial_layers in zip(
                all_outputs["video"], all_outputs["spatial_curr"]
            )
        ],
        axis=0,
    )

    np.savez(args.out_dir / "cka_matrices.npz", video=video_cka,
             spatial_current=spatial_cka, head_video_to_spatial_current=cross_cka)
    torch.save({"features": all_outputs, "tasks": args.tasks}, args.out_dir / "features_bfloat16.pt")

    with (args.out_dir / "layer_feature_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)

    mean_rows = []
    for modality in ("video", "spatial_curr", "spatial_future"):
        for layer in range(model.mot.num_layers):
            selected = [r for r in scalar_rows if r["modality"] == modality and r["layer"] == layer]
            mean_rows.append({"modality": modality, "layer": layer, **{
                key: float(np.mean([r[key] for r in selected]))
                for key in ("rms", "std", "effective_rank", "relative_update_rms",
                            "input_output_cosine", "token_offdiag_cosine")
            }})
    with (args.out_dir / "five_task_layer_means.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mean_rows[0]))
        writer.writeheader()
        writer.writerows(mean_rows)

    _plot_heatmap(video_cka, args.out_dir / "video_layer_cka.png",
                  "Video hidden-feature similarity across depth", "video layer", "video layer")
    _plot_heatmap(spatial_cka, args.out_dir / "spatial_current_layer_cka.png",
                  "Spatial-current hidden-feature similarity across depth", "spatial layer", "spatial layer")
    _plot_heatmap(cross_cka, args.out_dir / "head_video_to_spatial_cross_cka.png",
                  "Position-aligned head-video vs spatial-current features", "spatial layer", "video layer")
    _plot_trajectory(mean_rows, args.out_dir / "layer_feature_trajectories.png")
    _plot_token_maps(task_token_features["video"], (12, 10),
                     args.out_dir / "video_token_rms_all_layers.png", "Video")
    _plot_token_maps(task_token_features["spatial_curr"], (8, 10),
                     args.out_dir / "spatial_current_token_rms_all_layers.png", "Spatial current")
    _plot_token_maps(task_token_features["spatial_future"], (8, 10),
                     args.out_dir / "spatial_future_token_rms_all_layers.png", "Spatial future")
    _channel_fingerprint(aggregate["video"], args.out_dir / "video_channel_fingerprint.png", "Video")
    _channel_fingerprint(aggregate["spatial_curr"], args.out_dir / "spatial_current_channel_fingerprint.png",
                         "Spatial current")

    summary = {
        "checkpoint": str(args.ckpt), "tasks": task_meta,
        "definition": "post-residual/post-MLP output hidden tokens of each MoT prefill block",
        "attention_used": False,
        "video_layout": "120 tokens = stitched 12x10 grid; first 80 are head camera",
        "spatial_layout": f"{2 * split} tokens = {split} current + {split} zero-initialized future",
        "layers": model.mot.num_layers,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[features] done -> {args.out_dir}")


if __name__ == "__main__":
    main()
