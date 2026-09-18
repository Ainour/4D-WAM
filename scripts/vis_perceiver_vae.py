#!/usr/bin/env python3
"""Visualize SpatialPerceiverVAE reconstruction quality on VGGT patch grids.

Saves side-by-side panels (no matplotlib):
  RGB | target PCA→RGB | recon PCA→RGB | cosine heatmap | MSE heatmap | attn coverage
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
os.chdir(REPO_ROOT)

from fastwam.models.wan22.yrc_spatial_perceiver import SpatialPerceiverVAE
from fastwam.models.wan22.yrc_vggt_loader import load_vggt
from fastwam.utils.logging_config import get_logger, setup_logging

logger = get_logger(__name__)


def factor_grid(n: int, aspect_hw: float) -> tuple[int, int]:
    """Pick (H, W) with H*W=n closest to image aspect (H/W)."""
    best = None
    for h in range(1, int(n**0.5) + 1):
        if n % h:
            continue
        w = n // h
        for hh, ww in ((h, w), (w, h)):
            score = abs((hh / ww) - aspect_hw)
            if best is None or score < best[0]:
                best = (score, hh, ww)
    assert best is not None
    return best[1], best[2]


def to_uint8_rgb(chw: torch.Tensor) -> np.ndarray:
    """chw float in ~[0,1] or [-1,1] or [0,255] -> HxWx3 uint8."""
    x = chw.detach().float().cpu()
    if x.ndim != 3:
        raise ValueError(x.shape)
    if x.shape[0] in (1, 3):
        x = x.permute(1, 2, 0)
    if float(x.min()) < -0.1:
        x = (x + 1.0) * 0.5
    if float(x.max()) <= 1.5:
        x = x * 255.0
    x = x.clamp(0, 255).numpy().astype(np.uint8)
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return x


def pca_to_rgb(tokens: torch.Tensor, grid_hw: tuple[int, int], ref_basis=None):
    """
    tokens: [N, D] -> HxWx3 uint8 via top-3 PCA.
    If ref_basis=(mean, V) given, project into that basis for aligned coloring.
    """
    x = tokens.float().cpu()
    n, d = x.shape
    if ref_basis is None:
        mean = x.mean(dim=0)
        xc = x - mean
        # q=min(3,n,d)
        q = min(3, n, d)
        _, _, v = torch.pca_lowrank(xc, q=q)
        basis = v[:, :q]
        if q < 3:
            pad = torch.zeros(d, 3 - q)
            basis = torch.cat([basis, pad], dim=1)
    else:
        mean, basis = ref_basis
        xc = x - mean
    z = xc @ basis[:, :3]  # [N,3]
    # robust normalize per channel
    rgb = []
    for c in range(3):
        col = z[:, c]
        lo, hi = torch.quantile(col, 0.02), torch.quantile(col, 0.98)
        if float(hi - lo) < 1e-6:
            ch = torch.zeros_like(col)
        else:
            ch = ((col - lo) / (hi - lo)).clamp(0, 1)
        rgb.append(ch)
    img = torch.stack(rgb, dim=-1).reshape(grid_hw[0], grid_hw[1], 3).numpy()
    return (img * 255).astype(np.uint8), (mean, basis[:, :3])


def heatmap_to_rgb(values: np.ndarray, grid_hw: tuple[int, int], vmin=None, vmax=None, cmap="turbo") -> np.ndarray:
    h, w = grid_hw
    v = values.reshape(h, w).astype(np.float32)
    lo = float(np.min(v) if vmin is None else vmin)
    hi = float(np.max(v) if vmax is None else vmax)
    if hi - lo < 1e-8:
        norm = np.zeros_like(v, dtype=np.float32)
    else:
        norm = (v - lo) / (hi - lo)
    norm_u8 = (norm * 255).clip(0, 255).astype(np.uint8)
    if cmap == "turbo":
        colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    else:
        colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def resize_nn(img: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat_r = resize_nn(heat, rgb.shape[:2])
    out = (rgb.astype(np.float32) * (1 - alpha) + heat_r.astype(np.float32) * alpha).clip(0, 255)
    return out.astype(np.uint8)


def label_panel(img: np.ndarray, text: str) -> np.ndarray:
    canvas = np.full((img.shape[0] + 28, img.shape[1], 3), 245, dtype=np.uint8)
    canvas[28:] = img
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    draw.text((6, 6), text, fill=(20, 20, 20), font=font)
    return np.asarray(pil)


def hstack(imgs: list[np.ndarray], gap: int = 6) -> np.ndarray:
    h = max(i.shape[0] for i in imgs)
    w = sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1)
    canvas = np.full((h, w, 3), 230, dtype=np.uint8)
    x = 0
    for im in imgs:
        canvas[: im.shape[0], x : x + im.shape[1]] = im
        x += im.shape[1] + gap
    return canvas


def vstack(imgs: list[np.ndarray], gap: int = 8) -> np.ndarray:
    w = max(i.shape[1] for i in imgs)
    h = sum(i.shape[0] for i in imgs) + gap * (len(imgs) - 1)
    canvas = np.full((h, w, 3), 230, dtype=np.uint8)
    y = 0
    for im in imgs:
        canvas[y : y + im.shape[0], : im.shape[1]] = im
        y += im.shape[0] + gap
    return canvas


def build_model(cfg, device):
    mcfg = cfg.model
    model = SpatialPerceiverVAE(
        dim=int(mcfg.get("spatial_feature_dim", 2048)),
        encoder_depth=int(mcfg.get("spatial_perceiver_depth", 6)),
        decoder_depth=int(mcfg.get("decoder_depth", 4)),
        dim_head=int(mcfg.get("spatial_perceiver_dim_head", 64)),
        heads=int(mcfg.get("spatial_perceiver_heads", 8)),
        num_latents=int(mcfg.get("spatial_perceiver_num_latents", 64)),
        max_num_patches=int(mcfg.get("max_num_patches", 2048)),
        ff_mult=4,
        use_vae=bool(mcfg.get("use_vae", True)),
    ).to(device)
    return model


@torch.no_grad()
def encode_vggt(vggt, frame_bchw: torch.Tensor, device):
    """frame [B,C,H,W] -> patch tokens [B,N,D], ps_idx."""
    imgs = frame_bchw.unsqueeze(1).to(device=device).float()
    aggregated, ps_idx = vggt.aggregator(imgs)
    tokens = aggregated[-1][:, 0, ps_idx:, :]
    return tokens, int(ps_idx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="/mnt/data/oss/data/model/vggt-omega-perceiver/2026-09-08_15-26-26/checkpoints/weights/perceiver_vae_final.pt",
    )
    parser.add_argument(
        "--config",
        default="/mnt/data/oss/data/model/vggt-omega-perceiver/2026-09-08_15-26-26/config.yaml",
    )
    parser.add_argument(
        "--output_dir",
        default="/mnt/data/nas/yangrc/project/FastWAM/evaluate_results/perceiver_vae/2026-09-08_15-26-26/vis",
    )
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    setup_logging()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(args.config)
    stats = Path(args.config).parent / "dataset_stats.json"
    if stats.exists() and cfg.data.get("val") is not None:
        cfg.data.val.pretrained_norm_stats = str(stats)
        cfg.data.val.is_training_set = False

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    val_cfg = cfg.data.val if cfg.data.get("val") is not None else cfg.data.train
    ds = instantiate(val_cfg)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    vggt = load_vggt(cfg.model.vggt_pretrained_path, vggt_type=str(cfg.model.get("vggt_type", "auto")))
    vggt = vggt.to(device).eval()

    model = build_model(cfg, device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["perceiver_vae"], strict=True)
    model.to(dtype=dtype).eval()

    rows = []
    metrics = []
    shared_basis = None

    with torch.no_grad():
      for i, batch in enumerate(loader):
        if i >= args.num_samples:
            break
        # use first frame of window
        frame = batch["vggt_image_is_pad"][0, 0]  # [C,H,W]
        rgb = to_uint8_rgb(frame)
        h_img, w_img = rgb.shape[:2]

        tokens, _ = encode_vggt(vggt, frame.unsqueeze(0), device)
        tokens = tokens.to(dtype=dtype)
        out = model(tokens, sample=False)
        recon = out["recon"]
        # encoder attn coverage
        _, attn = model.encoder(tokens, return_attn=True)  # [B,M,N] or None
        if attn is not None:
            coverage = attn[0].detach().float().sum(dim=0).cpu().numpy()  # [N]
            coverage = coverage / (coverage.max() + 1e-8)
        else:
            coverage = None

        t = tokens[0].detach().float().cpu()
        r = recon[0].detach().float().cpu()
        cos = F.cosine_similarity(t, r, dim=-1).detach().numpy()
        mse = ((t - r) ** 2).mean(dim=-1).detach().numpy()

        n = t.shape[0]
        gh, gw = factor_grid(n, aspect_hw=h_img / max(w_img, 1))
        logger.info("sample %d: image=%dx%d patches=%d grid=%dx%d mean_cos=%.3f mean_mse=%.3f",
                    i, h_img, w_img, n, gh, gw, float(cos.mean()), float(mse.mean()))

        if shared_basis is None:
            tgt_rgb, shared_basis = pca_to_rgb(t, (gh, gw), ref_basis=None)
        else:
            tgt_rgb, _ = pca_to_rgb(t, (gh, gw), ref_basis=shared_basis)
        rec_rgb, _ = pca_to_rgb(r, (gh, gw), ref_basis=shared_basis)

        # upsample patch grids to image size for viewing
        tgt_u = resize_nn(tgt_rgb, (h_img, w_img))
        rec_u = resize_nn(rec_rgb, (h_img, w_img))
        cos_h = heatmap_to_rgb(cos, (gh, gw), vmin=0.0, vmax=1.0)
        mse_h = heatmap_to_rgb(mse, (gh, gw), vmin=0.0, vmax=float(np.quantile(mse, 0.95)))
        cos_u = resize_nn(cos_h, (h_img, w_img))
        mse_u = resize_nn(mse_h, (h_img, w_img))
        cos_ov = overlay(rgb, cos_u, 0.5)

        panels = [
            label_panel(rgb, f"#{i} RGB"),
            label_panel(tgt_u, "VGGT tokens (PCA→RGB)"),
            label_panel(rec_u, "Recon tokens (same PCA)"),
            label_panel(cos_u, f"cosine (mean={cos.mean():.2f})"),
            label_panel(mse_u, f"per-token MSE (mean={mse.mean():.1f})"),
            label_panel(cos_ov, "RGB ⊕ cosine"),
        ]
        if coverage is not None:
            cov_h = heatmap_to_rgb(coverage, (gh, gw), vmin=0.0, vmax=1.0)
            panels.append(label_panel(resize_nn(cov_h, (h_img, w_img)), "encoder attn coverage"))

        row = hstack(panels)
        rows.append(row)
        metrics.append(
            {
                "idx": i,
                "mean_cos": float(cos.mean()),
                "mean_mse": float(mse.mean()),
                "grid": [gh, gw],
            }
        )

        # also save individual
        Image.fromarray(row).save(out_dir / f"sample_{i:02d}.png")

    grid = vstack(rows)
    out_path = out_dir / "perceiver_vae_recon_grid.png"
    Image.fromarray(grid).save(out_path)

    # summary strip: histogram-like bar of mean cosines
    import json

    with open(out_dir / "vis_metrics.json", "w") as f:
        json.dump({"samples": metrics, "grid_image": str(out_path)}, f, indent=2)
    logger.info("wrote %s (%d samples)", out_path, len(rows))


if __name__ == "__main__":
    main()
