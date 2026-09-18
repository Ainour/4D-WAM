#!/usr/bin/env python3
"""Evaluate a pretrained SpatialPerceiverVAE on RoboTwin val frames.

Reports token reconstruction quality vs a randomly-initialized baseline and
writes plots + metrics.json under --output_dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from hydra.utils import instantiate

# Allow `python scripts/eval_perceiver_vae.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
os.chdir(REPO_ROOT)

from fastwam.models.wan22.yrc_spatial_perceiver import SpatialPerceiverVAE
from fastwam.models.wan22.yrc_vggt_loader import load_vggt
from fastwam.utils.logging_config import setup_logging, get_logger

logger = get_logger(__name__)


def select_frames(vggt_images: torch.Tensor, mode: str) -> torch.Tensor:
    if vggt_images.ndim != 5:
        raise ValueError(f"Expected [B,T,C,H,W], got {tuple(vggt_images.shape)}")
    if mode == "first":
        return vggt_images[:, 0]
    if mode == "last":
        return vggt_images[:, -1]
    if mode == "first_last":
        return torch.cat([vggt_images[:, 0], vggt_images[:, -1]], dim=0)
    if mode == "random":
        b, t = vggt_images.shape[:2]
        idx = torch.randint(0, t, (b,), device=vggt_images.device)
        return vggt_images[torch.arange(b, device=vggt_images.device), idx]
    raise ValueError(f"Unknown frames_per_sample={mode!r}")


@torch.no_grad()
def encode_vggt(vggt, frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    imgs = frames.unsqueeze(1).to(device=device).float()
    aggregated_tokens_list, ps_idx = vggt.aggregator(imgs)
    return aggregated_tokens_list[-1][:, 0, ps_idx:, :]


def build_model(cfg, device: torch.device) -> SpatialPerceiverVAE:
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


def load_ckpt(model: SpatialPerceiverVAE, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "perceiver_vae" in ckpt:
        model.load_state_dict(ckpt["perceiver_vae"], strict=True)
    elif isinstance(ckpt, dict) and "spatial_perceiver" in ckpt:
        model.encoder.load_state_dict(ckpt["spatial_perceiver"], strict=True)
        logger.warning("Loaded encoder-only weights; decoder stays random.")
    else:
        raise ValueError(f"Unrecognized checkpoint keys: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")


@torch.no_grad()
def metric_batch(model, target: torch.Tensor, cosine_weight: float, kl_beta: float, keep_tensors: bool = False) -> dict:
    out = model(target, sample=False)
    recon = out["recon"]
    mse = F.mse_loss(recon.float(), target.float())
    pred_n = F.normalize(recon.float(), dim=-1)
    tgt_n = F.normalize(target.float(), dim=-1)
    cos_sim = (pred_n * tgt_n).sum(dim=-1)  # [B, N]
    cos_dist = (1.0 - cos_sim).mean()
    recon_loss = mse + float(cosine_weight) * cos_dist
    kl = torch.zeros((), device=target.device)
    if out["logvar"] is not None:
        kl = SpatialPerceiverVAE.kl_loss(out["mu"], out["logvar"])
    mu = out["mu"].float()
    row = {
        "mse": float(mse.item()),
        "cosine_sim": float(cos_sim.mean().item()),
        "cosine_dist": float(cos_dist.item()),
        "recon_loss": float(recon_loss.item()),
        "kl": float(kl.item()),
        "loss": float((recon_loss + kl_beta * kl).item()),
        "mu_norm": float(mu.norm(dim=-1).mean().item()),
        "mu_std": float(mu.std().item()),
        "cos_sim_tokens": cos_sim.detach().cpu(),  # [B,N]
        "n_patches": int(target.shape[1]),
        "n_latents": int(mu.shape[1]),
    }
    if keep_tensors:
        row["recon"] = recon.detach().cpu()
        row["target"] = target.detach().cpu()
        row["mu"] = mu.detach().cpu()
    return row


def aggregate(rows: list[dict]) -> dict:
    keys = ["mse", "cosine_sim", "cosine_dist", "recon_loss", "kl", "loss", "mu_norm", "mu_std"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["n_batches"] = len(rows)
    out["n_frames"] = int(sum(r["cos_sim_tokens"].shape[0] for r in rows))
    out["n_patches"] = int(rows[0]["n_patches"])
    out["n_latents"] = int(rows[0]["n_latents"])
    out["compression_ratio"] = out["n_patches"] / max(1, out["n_latents"])
    return out


def save_artifact_arrays(pretrained_rows, random_rows, out_dir: Path) -> Path:
    """Save token-level cosine arrays + a tiny PCA projection (no matplotlib)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def gather_cos(rows):
        return torch.cat([r["cos_sim_tokens"].reshape(-1) for r in rows]).numpy()

    cos_p = gather_cos(pretrained_rows)
    cos_r = gather_cos(random_rows)
    frame_cos_p = torch.cat([r["cos_sim_tokens"].mean(dim=-1) for r in pretrained_rows]).numpy()
    frame_cos_r = torch.cat([r["cos_sim_tokens"].mean(dim=-1) for r in random_rows]).numpy()

    sample = next(r for r in pretrained_rows if "target" in r)
    tgt = sample["target"].float().reshape(-1, sample["target"].shape[-1])
    rec = sample["recon"].float().reshape(-1, sample["recon"].shape[-1])
    n = min(2000, tgt.shape[0])
    idx = torch.randperm(tgt.shape[0])[:n]
    X = torch.cat([tgt[idx], rec[idx]], dim=0)
    X = X - X.mean(dim=0, keepdim=True)
    _, _, V = torch.pca_lowrank(X, q=2)
    Z = (X @ V[:, :2]).numpy()

    path = out_dir / "perceiver_vae_eval.npz"
    np.savez_compressed(
        path,
        cos_token_pretrained=cos_p,
        cos_token_random=cos_r,
        cos_frame_pretrained=frame_cos_p,
        cos_frame_random=frame_cos_r,
        pca_xy=Z,
        pca_split=n,
        cos_p_quantiles=np.quantile(cos_p, [0.1, 0.25, 0.5, 0.75, 0.9]),
        cos_r_quantiles=np.quantile(cos_r, [0.1, 0.25, 0.5, 0.75, 0.9]),
    )
    return path


def evaluate_model(model, vggt, loader, device, frames_mode, cosine_weight, kl_beta, max_batches, dtype):
    model.eval()
    rows = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        frames = select_frames(batch["vggt_image_is_pad"], frames_mode)
        target = encode_vggt(vggt, frames, device).to(dtype=dtype)
        rows.append(
            metric_batch(
                model,
                target,
                cosine_weight,
                kl_beta,
                keep_tensors=(i == 0),
            )
        )
        logger.info(
            "batch %d/%d mse=%.4f cos=%.4f recon=%.4f kl=%.4f",
            i + 1,
            max_batches,
            rows[-1]["mse"],
            rows[-1]["cosine_sim"],
            rows[-1]["recon_loss"],
            rows[-1]["kl"],
        )
    return rows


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
        default="/mnt/data/nas/yangrc/project/FastWAM/evaluate_results/perceiver_vae/2026-09-08_15-26-26",
    )
    parser.add_argument("--max_batches", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    setup_logging()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(args.config)
    # Prefer run-local dataset stats if present.
    stats = Path(args.config).parent / "dataset_stats.json"
    if stats.exists():
        if cfg.data.get("val") is not None:
            cfg.data.val.pretrained_norm_stats = str(stats)
        cfg.data.train.pretrained_norm_stats = str(stats)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    frames_mode = str(cfg.get("frames_per_sample", "first_last"))
    cosine_weight = float(cfg.get("cosine_weight", 0.5))
    kl_beta = float(cfg.get("kl_beta", 1e-4))

    logger.info("Building val dataset...")
    val_cfg = cfg.data.val if cfg.data.get("val") is not None else cfg.data.train
    # force validation mode if field exists
    if "is_training_set" in val_cfg:
        val_cfg.is_training_set = False
    val_ds = instantiate(val_cfg)
    loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    logger.info("Loading VGGT...")
    vggt = load_vggt(cfg.model.vggt_pretrained_path, vggt_type=str(cfg.model.get("vggt_type", "auto")))
    vggt = vggt.to(device).eval()

    logger.info("Evaluating pretrained ckpt: %s", args.ckpt)
    model_p = build_model(cfg, device)
    load_ckpt(model_p, args.ckpt)
    model_p.to(dtype=dtype)
    pretrained_rows = evaluate_model(
        model_p, vggt, loader, device, frames_mode, cosine_weight, kl_beta, args.max_batches, dtype
    )

    logger.info("Evaluating random-init baseline...")
    # re-create loader iterator by building a fresh DataLoader (same order)
    loader_r = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    model_r = build_model(cfg, device).to(dtype=dtype)
    random_rows = evaluate_model(
        model_r, vggt, loader_r, device, frames_mode, cosine_weight, kl_beta, args.max_batches, dtype
    )

    summary = {
        "ckpt": args.ckpt,
        "config": args.config,
        "frames_per_sample": frames_mode,
        "max_batches": args.max_batches,
        "batch_size": args.batch_size,
        "pretrained": aggregate(pretrained_rows),
        "random_init": aggregate(random_rows),
    }
    # relative improvement
    p, r = summary["pretrained"], summary["random_init"]
    summary["delta"] = {
        "mse": r["mse"] - p["mse"],
        "cosine_sim": p["cosine_sim"] - r["cosine_sim"],
        "recon_loss": r["recon_loss"] - p["recon_loss"],
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    art_path = save_artifact_arrays(pretrained_rows, random_rows, out_dir)
    summary["artifacts"] = {"metrics_json": str(metrics_path), "arrays_npz": str(art_path)}
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("=== Summary ===")
    logger.info(
        "compression: %d patches -> %d latents (%.1fx)",
        p["n_patches"],
        p["n_latents"],
        p["compression_ratio"],
    )
    logger.info(
        "pretrained: mse=%.4f cos=%.4f recon=%.4f kl=%.4f (n_frames=%d)",
        p["mse"],
        p["cosine_sim"],
        p["recon_loss"],
        p["kl"],
        p["n_frames"],
    )
    logger.info(
        "random:     mse=%.4f cos=%.4f recon=%.4f",
        r["mse"],
        r["cosine_sim"],
        r["recon_loss"],
    )
    logger.info(
        "delta vs random: mse↓%.4f cos↑%.4f recon↓%.4f",
        summary["delta"]["mse"],
        summary["delta"]["cosine_sim"],
        summary["delta"]["recon_loss"],
    )
    logger.info("wrote %s and %s", metrics_path, art_path)


if __name__ == "__main__":
    main()
