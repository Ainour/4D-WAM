#!/usr/bin/env python3
"""Diagnose whether cached T5 text embeddings can query **RGB image** patches.

Per RoboTwin select task: take one RGB frame → frozen torchvision ViT-B/16
patch tokens (image content) → soft attention from T5 text (pooled / tokens)
via an untrained Linear into ViT dim → heatmap overlays.

This is NOT VGGT. It asks: can *current* T5 caches focus on regions of the
raw camera image under a Seeker-style text→patch readout (before training Seeker).

Example:
  bash scripts/run_diag_text_query_rgb.sh cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
DEFAULT_DATA_ROOT = Path("/mnt/data/oss/data/dataset/robotwin2.0-fastwam-select")
DEFAULT_CACHE = Path("/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test")


def _read_rgb_frame(mp4: Path, frame_index: int) -> np.ndarray:
    import av

    with av.open(str(mp4)) as container:
        stream = container.streams.video[0]
        n = int(stream.frames or 0)
        if frame_index < 0:
            frame_index = int(n // 2) if n > 0 else 30
        idx = 0
        for frame in container.decode(video=0):
            if idx == frame_index:
                return frame.to_ndarray(format="rgb24")
            idx += 1
        raise IndexError(f"frame_index={frame_index} out of range ({idx} frames) in {mp4}")


def _overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    try:
        import matplotlib.cm as cm

        colored = cm.jet(heat)[..., :3]
    except Exception:
        colored = np.stack([heat, np.zeros_like(heat), 1.0 - heat], axis=-1)
    base = rgb.astype(np.float32) / 255.0
    out = (1.0 - alpha) * base + alpha * colored
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def _save_png(path: Path, arr: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _attn_to_heatmap(attn_1d: torch.Tensor, gh: int, gw: int, out_hw: tuple[int, int]) -> np.ndarray:
    a = attn_1d.detach().float().cpu().view(gh, gw)
    a = a - a.min()
    a = a / (a.max() + 1e-8)
    a = F.interpolate(a[None, None], size=out_hw, mode="bilinear", align_corners=False)[0, 0]
    return a.numpy()


def _pool_context(context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(dtype=context.dtype).unsqueeze(-1)
    return (context * m).sum(dim=0) / m.sum().clamp(min=1.0)


def _metrics(attn: torch.Tensor) -> dict:
    p = attn.float().clamp(min=1e-12)
    p = p / p.sum()
    entropy = float((-(p * p.log())).sum().item())
    return {
        "entropy": entropy,
        "max_prob": float(p.max().item()),
        "n_eff": float(math.exp(entropy)),
    }


class VitPatchEncoder(nn.Module):
    """Frozen torchvision ViT-B/16 → patch tokens [B, 196, 768] (14x14 grid)."""

    def __init__(self):
        super().__init__()
        from torchvision.models import ViT_B_16_Weights, vit_b_16
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF

        self.weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.model = vit_b_16(weights=self.weights)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.TF = TF
        self.InterpolationMode = InterpolationMode
        # Official preprocess meta
        meta = self.weights.meta
        self.mean = meta.get("mean", (0.485, 0.456, 0.406))
        self.std = meta.get("std", (0.229, 0.224, 0.225))
        self.resize_size = 256
        self.crop_size = 224
        self.grid = 14  # 224/16

    @torch.no_grad()
    def preprocess(self, rgb: np.ndarray) -> torch.Tensor:
        """rgb HWC uint8 → [1,3,224,224] float."""
        from PIL import Image

        img = Image.fromarray(rgb)
        t = self.TF.to_tensor(img)  # [3,H,W] 0-1
        t = self.TF.resize(t, self.resize_size, interpolation=self.InterpolationMode.BILINEAR)
        t = self.TF.center_crop(t, [self.crop_size, self.crop_size])
        t = self.TF.normalize(t, mean=self.mean, std=self.std)
        return t.unsqueeze(0)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B,3,224,224] → patch tokens [B,196,768] (drop CLS)."""
        # Match torchvision ViT forward up to encoder output
        x = self.model._process_input(x)
        n = x.shape[0]
        batch_class_token = self.model.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.model.encoder(x)
        return x[:, 1:, :]  # drop CLS


def _text_to_patch_attn(
    text_tokens: torch.Tensor,
    text_mask: torch.Tensor,
    patches: torch.Tensor,
    proj: nn.Linear,
    mode: str = "pooled",
    temperature: float = 0.07,
) -> torch.Tensor:
    patches_n = F.normalize(patches.float(), dim=-1)
    if mode == "pooled":
        q = proj(_pool_context(text_tokens, text_mask).unsqueeze(0)).float()
        q = F.normalize(q, dim=-1)
        scores = (q @ patches_n.T) / max(temperature, 1e-6)
        return scores.softmax(dim=-1).squeeze(0)
    valid = text_tokens[text_mask.bool()]
    q = F.normalize(proj(valid.float()), dim=-1)
    scores = (q @ patches_n.T) / max(temperature, 1e-6)
    return scores.softmax(dim=-1).mean(dim=0)


def _pos_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = (a - b).clamp(min=0)
    s = float(d.sum())
    return d / s if s > 1e-8 else a


def main() -> None:
    parser = argparse.ArgumentParser(description="T5 text → RGB image (ViT patches) query diagnostic")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=-1, help="-1 = middle frame")
    parser.add_argument("--camera", type=str, default="cam_high")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--mode", choices=["pooled", "tokens"], default="pooled")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "diag_out" / f"text_query_rgb_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[diag-rgb] device={device} out={args.out_dir}")
    print("[diag-rgb] image encoder = torchvision ViT-B/16 (ImageNet), NOT VGGT")

    encoder = VitPatchEncoder().to(device)
    proj: nn.Linear | None = None

    summary: dict = {
        "config": {
            "tasks": args.tasks,
            "episode": args.episode,
            "frame_index": args.frame_index,
            "camera": args.camera,
            "mode": args.mode,
            "temperature": args.temperature,
            "seed": args.seed,
            "image_encoder": "torchvision.vit_b_16.IMAGENET1K_V1",
            "text": "FastWAM T5 cache (4096-d)",
            "note": (
                "Text→ViT Linear is randomly initialized (fixed seed). "
                "Image patches come from a pretrained ViT on RGB. "
                "Prefer vs_uniform / vs_other_tasks diffs over absolute heatmaps."
            ),
        },
        "tasks": {},
    }

    cached = []
    with torch.no_grad():
        for task_name in args.tasks:
            ds = args.data_root / task_name
            mp4 = (
                ds
                / "videos"
                / "chunk-000"
                / f"observation.images.{args.camera}"
                / f"episode_{args.episode:06d}.mp4"
            )
            if not mp4.exists():
                raise FileNotFoundError(mp4)

            task_str = load_task_from_dataset(0, ds)
            emb = load_text_embed_cache(task=task_str, cache_dir=args.cache_dir)
            ctx = emb["context"].clone()
            mask = emb["mask"].clone()
            ctx[~mask] = 0.0

            rgb = _read_rgb_frame(mp4, args.frame_index)
            x = encoder.preprocess(rgb).to(device)
            patches = encoder(x).squeeze(0)  # [196, 768]
            n_patch, d_v = patches.shape
            gh = gw = encoder.grid
            assert n_patch == gh * gw, (n_patch, gh, gw)

            if proj is None:
                torch.manual_seed(args.seed)
                d_t = int(ctx.shape[-1])
                proj = nn.Linear(d_t, d_v, bias=False).to(device)
                nn.init.normal_(proj.weight, std=1.0 / math.sqrt(d_t))
                proj.eval()
                for p in proj.parameters():
                    p.requires_grad_(False)
                print(f"[diag-rgb] text_dim={d_t} vit_dim={d_v} n_patch={n_patch} grid={gh}x{gw}")

            attn = _text_to_patch_attn(
                ctx.to(device),
                mask.to(device),
                patches,
                proj,
                mode=args.mode,
                temperature=args.temperature,
            )
            cached.append(
                {
                    "task_name": task_name,
                    "task_str": task_str,
                    "prompt": emb["prompt"],
                    "mp4": str(mp4),
                    "rgb": rgb,
                    "attn": attn.cpu(),
                    "n_patch": n_patch,
                    "gh": gh,
                    "gw": gw,
                }
            )
            print(f"[diag-rgb] encoded {task_name}")

    for i, c in enumerate(cached):
        attn = c["attn"]
        uniform = torch.full_like(attn, 1.0 / attn.numel())
        others = [cached[j]["attn"] for j in range(len(cached)) if j != i]
        cross = torch.stack(others, 0).mean(0)
        cross = cross / cross.sum().clamp(min=1e-8)

        rgb = c["rgb"]
        gh, gw = c["gh"], c["gw"]
        heat = _attn_to_heatmap(attn, gh, gw, (rgb.shape[0], rgb.shape[1]))
        heat_u = _attn_to_heatmap(_pos_diff(attn, uniform), gh, gw, (rgb.shape[0], rgb.shape[1]))
        heat_x = _attn_to_heatmap(_pos_diff(attn, cross), gh, gw, (rgb.shape[0], rgb.shape[1]))

        out_t = args.out_dir / c["task_name"]
        _save_png(out_t / "rgb.png", rgb)
        _save_png(out_t / "attn_task_overlay.png", _overlay(rgb, heat))
        _save_png(out_t / "attn_diff_vs_uniform_overlay.png", _overlay(rgb, heat_u))
        _save_png(out_t / "attn_diff_vs_other_tasks_overlay.png", _overlay(rgb, heat_x))
        _save_png(out_t / "attn_task_heat.png", (heat * 255).astype(np.uint8))

        m = _metrics(attn)
        cos_u = float(F.cosine_similarity(attn[None], uniform[None], dim=-1).item())
        cos_x = float(F.cosine_similarity(attn[None], cross[None], dim=-1).item())
        rec = {
            "task_name": c["task_name"],
            "task_instruction": c["task_str"],
            "prompt": c["prompt"],
            "mp4": c["mp4"],
            "n_patch": c["n_patch"],
            "grid": [gh, gw],
            "metrics_task": m,
            "vs_uniform_cosine": cos_u,
            "vs_uniform_l1": float((attn - uniform).abs().sum().item()),
            "vs_other_tasks_cosine": cos_x,
            "vs_other_tasks_l1": float((attn - cross).abs().sum().item()),
        }
        summary["tasks"][c["task_name"]] = rec
        with (out_t / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        print(
            f"[diag-rgb] {c['task_name']}: entropy={m['entropy']:.3f} max_p={m['max_prob']:.4f} "
            f"vs_uniform_cos={cos_u:.3f} vs_others_cos={cos_x:.3f}"
        )

    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = [
        "# Text → RGB image query diagnostic (ViT patches, not VGGT)",
        "",
        summary["config"]["note"],
        "",
        "| task | entropy | max_p | vs_uniform cos | vs_other_tasks cos |",
        "|------|---------|-------|----------------|--------------------|",
    ]
    for t, rec in summary["tasks"].items():
        lines.append(
            f"| {t} | {rec['metrics_task']['entropy']:.3f} | "
            f"{rec['metrics_task']['max_prob']:.4f} | "
            f"{rec['vs_uniform_cosine']:.3f} | "
            f"{rec['vs_other_tasks_cosine']:.3f} |"
        )
    lines += [
        "",
        "Per task: `rgb.png`, `attn_task_overlay.png`, "
        "`attn_diff_vs_uniform_overlay.png`, `attn_diff_vs_other_tasks_overlay.png`.",
    ]
    (args.out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[diag-rgb] done → {args.out_dir}")


if __name__ == "__main__":
    main()
