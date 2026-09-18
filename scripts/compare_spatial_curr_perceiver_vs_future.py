#!/usr/bin/env python3
"""Compare spatial_curr (VGGT-Ω → Perceiver) between non-future vs future models.

Same head-camera frames through both checkpoints; measure whether future's
spatial_curr latents / perceiver maps are flatter.

  conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
  cd /mnt/data/nas/yangrc/project/FastWAM
  PYTHONPATH=src python scripts/compare_spatial_curr_perceiver_vs_future.py
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import get_method, instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastwam.models.wan22.yrc_mot_attn_vis import (  # noqa: E402
    _infer_patch_grid,
    _overlay_heatmap_sharp,
    _to_uint8_image,
)

OUT = Path(
    os.environ.get(
        "SPATIAL_CURR_COMPARE_DIR",
        str(ROOT / "attn_compare_spatial_curr_perceiver_vs_future"),
    )
)

CASES = [
    {
        "name": "perceiver_64",
        "label": "non-future (perceiver_64)",
        "task": "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver",
        "ckpt": (
            "/mnt/data/oss/data/ckpt/fastwam/"
            "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/"
            "2026-08-13_08-57-49/checkpoints/weights/omega_perceiver_64_mix5_re.pt"
        ),
        "stats": (
            "/mnt/data/oss/data/ckpt/fastwam/"
            "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/"
            "2026-08-13_08-57-49/dataset_stats.json"
        ),
        "overrides": [
            "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
            "model.spatial_perceiver_num_latents=64",
        ],
    },
    {
        "name": "perceiver_future_64",
        "label": "future (perceiver_future_64)",
        "task": "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future",
        "ckpt": (
            "/mnt/data/oss/data/ckpt/fastwam/"
            "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/"
            "2026-09-02_13-31-43/checkpoints/weights/step_118005.pt"
        ),
        "stats": (
            "/mnt/data/oss/data/ckpt/fastwam/"
            "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future/"
            "2026-09-02_13-31-43/dataset_stats.json"
        ),
        "overrides": [
            "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
            "model.spatial_perceiver_num_latents=64",
        ],
    },
]

VIDEO_CANDIDATES = [
    ROOT
    / "evaluate_results/robotwin/omega_perceiver_future_64/20260906_204451/hanging_mug/episode10_randomized-false_success-true.mp4",
    ROOT
    / "evaluate_results/robotwin/omega_perceiver_64_mix5_re/20260823_112300/hanging_mug/episode0_randomized-false_success-true.mp4",
]


def _load_frames(n_pick: int = 4) -> list[np.ndarray]:
    import imageio.v2 as imageio

    mp4 = next((p for p in VIDEO_CANDIDATES if p.exists()), None)
    if mp4 is None:
        raise FileNotFoundError("No hanging_mug mp4 found for frames")
    reader = imageio.get_reader(str(mp4))
    try:
        n = int(reader.count_frames())
    except Exception:
        n = sum(1 for _ in reader)
        reader.close()
        reader = imageio.get_reader(str(mp4))
    idxs = sorted({0, n // 3, (2 * n) // 3, max(n - 1, 0)})[:n_pick]
    frames = [np.asarray(reader.get_data(i)) for i in idxs]
    reader.close()
    print(f"[info] frames from {mp4.name}: idxs={idxs} shape={frames[0].shape}")
    return frames


def build_vggt_head(processor, frame: np.ndarray, device: str, dtype: torch.dtype):
    """Match deploy_policy: VGGT gets head camera only → [1,C,H,W]."""
    head = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).contiguous()
    vggt = processor.load_and_preprocess_images(head)
    if not isinstance(vggt, torch.Tensor):
        vggt = torch.stack(list(vggt), dim=0)
    vggt = vggt.to(device=device, dtype=dtype)
    if vggt.ndim == 3:
        vggt = vggt.unsqueeze(0)
    return vggt


def load_model(case: dict):
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None)
    overrides = [
        f"task={case['task']}",
        f"ckpt={case['ckpt']}",
        f"EVALUATION.dataset_stats_path={case['stats']}",
    ] + list(case["overrides"])
    cfg = compose(config_name="sim_robotwin", overrides=overrides)

    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = False
    model_cfg.skip_dit_load_from_pretrain = True
    target = model_cfg.pop("_target_")
    factory = get_method(target)
    allowed = set(inspect.signature(factory).parameters.keys())
    filtered = {k: v for k, v in model_cfg.items() if k in allowed}
    model = factory(**filtered, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(case["ckpt"])
    model = model.to("cuda").eval()

    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(case["stats"]))
    return model, processor


def encode_spatial_curr(model, vggt: torch.Tensor):
    """Match each model's infer_action spatial_curr path."""
    with torch.no_grad():
        if hasattr(model, "_encode_vggt_spatial"):
            x = vggt if vggt.ndim == 5 else vggt.unsqueeze(0)
            out = model._encode_vggt_spatial(x[:, 0:1].contiguous(), return_attn=True)
            if isinstance(out, tuple) and len(out) == 3:
                latents, l2p, n_raw = out
            else:
                latents, l2p = out
                n_raw = int(l2p.shape[-1])
        else:
            aggregated_tokens_list, ps_idx = model.vggt.aggregator(
                vggt[0].unsqueeze(0).unsqueeze(0)
            )
            spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
            latents, l2p = model.spatial_perceiver(spatial_raw, return_attn=True)
            latents = latents.to(dtype=model.torch_dtype)
            n_raw = int(spatial_raw.shape[1])
    return latents[0].float().cpu(), l2p[0].float().cpu(), int(n_raw)


def token_stats(lat: torch.Tensor) -> dict:
    x = lat.float()
    xn = F.normalize(x, dim=-1)
    sim = (xn @ xn.T).numpy()
    m = sim.shape[0]
    off = sim[~np.eye(m, dtype=bool)]
    norms = x.norm(dim=-1).numpy()
    return {
        "token_norm_mean": float(norms.mean()),
        "token_norm_std": float(norms.std()),
        "feat_std_mean": float(x.std(dim=0).mean()),
        "offdiag_cos_mean": float(off.mean()),
        "offdiag_cos_std": float(off.std()),
        "diversity_1_minus_offdiag": float(1.0 - off.mean()),
        "pairwise_sim": sim,
    }


def l2p_stats(l2p: torch.Tensor) -> dict:
    a = np.clip(l2p.float().numpy(), 0, None)
    a = a / (a.sum(axis=-1, keepdims=True) + 1e-8)
    ent = -(a * np.log(a + 1e-8)).sum(axis=-1) / np.log(a.shape[1])
    mass = a.mean(axis=0)
    mass = mass / (mass.sum() + 1e-8)
    return {
        "latent_attn_entropy_mean": float(ent.mean()),
        "latent_attn_entropy_std": float(ent.std()),
        "patch_mass_max": float(mass.max()),
        "mean_l2p": mass,
    }


def save_side_by_side(path: Path, frame_u8: np.ndarray, rows: list[dict]):
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.4 * n), squeeze=False)
    for r, row in enumerate(rows):
        vggt_u8 = _to_uint8_image(row["vggt"])
        mass = row["mass"]
        grid = _infer_patch_grid(mass.size, (vggt_u8.shape[0], vggt_u8.shape[1]))
        axes[r, 0].imshow(frame_u8)
        axes[r, 0].set_ylabel(row["label"], fontsize=9)
        axes[r, 0].set_title("source RGB" if r == 0 else "")
        axes[r, 0].axis("off")
        if grid is not None:
            ph, pw = grid
            chunk = mass[: ph * pw].reshape(ph, pw)
            im = axes[r, 1].imshow(chunk, cmap="magma", interpolation="nearest")
            axes[r, 1].set_title("mean latent→patch" if r == 0 else "")
            fig.colorbar(im, ax=axes[r, 1], fraction=0.046)
            axes[r, 2].imshow(_overlay_heatmap_sharp(vggt_u8, chunk))
            axes[r, 2].set_title("overlay on VGGT" if r == 0 else "")
            axes[r, 2].axis("off")
        else:
            axes[r, 1].axis("off")
            axes[r, 2].axis("off")
        ims = axes[r, 3].imshow(row["sim"], cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
        st, lp = row["stats"], row["l2p"]
        axes[r, 3].set_title(
            f"latent pairwise cos\n"
            f"offdiag={st['offdiag_cos_mean']:.3f} div={st['diversity_1_minus_offdiag']:.3f}\n"
            f"H(l2p)={lp['latent_attn_entropy_mean']:.3f}"
        )
        fig.colorbar(ims, ax=axes[r, 3], fraction=0.046)
    fig.suptitle("spatial_curr: same frame → VGGT-Ω → Perceiver", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def also_compare_existing_attn_collect(out_dir: Path):
    nonfut = (
        ROOT
        / "attn_collect_omega_perceiver_64_mix5_re_hanging_mug_demo_clean_20260903_134358"
        / "infer_action_ep0001_r0288_success/image/ep0001_r0288_step00_layer00_spatial.png"
    )
    fut = (
        ROOT
        / "attn_collect_omega_perceiver_future_64_hanging_mug_demo_clean_novideo_20260908_100433"
        / "infer_action_ep0001_r0288_success/image/ep0001_r0288_step00_layer00_spatial.png"
    )
    if not (nonfut.exists() and fut.exists()):
        print("[warn] skip existing attn collect collage")
        return
    a = np.asarray(Image.open(nonfut).convert("RGB"))
    b = np.asarray(Image.open(fut).convert("RGB"))
    h, w = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])

    def pad(x):
        out = np.zeros((h, w, 3), dtype=np.uint8)
        out[: x.shape[0], : x.shape[1]] = x
        return out

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(pad(a))
    axes[0].set_title("non-future collect · action→spatial")
    axes[0].axis("off")
    axes[1].imshow(pad(b))
    axes[1].set_title("future collect · action→spatial (mostly curr)")
    axes[1].axis("off")
    fig.suptitle("Reference only (action attn ≠ raw spatial_curr)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "ref_existing_action_to_spatial_collect.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = _load_frames(4)
    summary = {"frames": [], "models": [c["name"] for c in CASES]}

    loaded = []
    for case in CASES:
        print("=" * 72)
        print(f"Loading {case['name']} ...")
        model, processor = load_model(case)
        loaded.append((case, model, processor))

    for fi, frame in enumerate(frames):
        print(f"\n--- frame {fi} ---")
        rows = []
        frame_stats = {"frame_idx": fi, "models": {}}
        latents_by_name = {}
        for case, model, processor in loaded:
            vggt = build_vggt_head(processor, frame, device=model.device, dtype=model.torch_dtype)
            lat, l2p, n_raw = encode_spatial_curr(model, vggt)
            st = token_stats(lat)
            lp = l2p_stats(l2p)
            print(
                f"  {case['name']}: M={lat.shape[0]} D={lat.shape[1]} N={n_raw} "
                f"offdiag_cos={st['offdiag_cos_mean']:.4f} "
                f"div={st['diversity_1_minus_offdiag']:.4f} "
                f"feat_std={st['feat_std_mean']:.4f} "
                f"H_l2p={lp['latent_attn_entropy_mean']:.4f}"
            )
            (OUT / case["name"]).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                OUT / case["name"] / f"frame{fi:02d}_spatial_curr.npz",
                latents=lat.numpy().astype(np.float32),
                l2p=l2p.numpy().astype(np.float32),
                mean_l2p=lp["mean_l2p"].astype(np.float32),
                pairwise_sim=st["pairwise_sim"].astype(np.float32),
            )
            rows.append(
                {
                    "label": case["label"],
                    "mass": lp["mean_l2p"],
                    "vggt": vggt[0],
                    "sim": st["pairwise_sim"],
                    "stats": st,
                    "l2p": lp,
                }
            )
            frame_stats["models"][case["name"]] = {
                k: v for k, v in {**st, **lp}.items() if not isinstance(v, np.ndarray)
            }
            latents_by_name[case["name"]] = lat

        if len(latents_by_name) == 2:
            a = latents_by_name[CASES[0]["name"]]
            b = latents_by_name[CASES[1]["name"]]
            if a.shape == b.shape:
                an = F.normalize(a.float(), dim=-1)
                bn = F.normalize(b.float(), dim=-1)
                cross = float((an * bn).sum(dim=-1).mean())
                frame_stats["cross_model_token_cos_mean"] = cross
                print(f"  cross-model mean token cos(spatial_curr)={cross:.4f}")
            save_side_by_side(OUT / f"side_by_side_frame{fi:02d}.png", frame, rows)
        summary["frames"].append(frame_stats)

    keys = [
        "offdiag_cos_mean",
        "diversity_1_minus_offdiag",
        "feat_std_mean",
        "latent_attn_entropy_mean",
        "token_norm_std",
    ]
    agg = {
        case["name"]: {
            k: float(np.mean([f["models"][case["name"]][k] for f in summary["frames"]]))
            for k in keys
        }
        for case in CASES
    }
    summary["aggregate_mean_over_frames"] = agg
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    also_compare_existing_attn_collect(OUT)

    print("\n===== aggregate (mean over frames) =====")
    for name, d in agg.items():
        print(name, d)
    a, b = CASES[0]["name"], CASES[1]["name"]
    print(
        f"\nFlatness: higher offdiag_cos / higher H(l2p) / lower diversity ⇒ flatter.\n"
        f"  {a}: offdiag={agg[a]['offdiag_cos_mean']:.4f} H={agg[a]['latent_attn_entropy_mean']:.4f} "
        f"div={agg[a]['diversity_1_minus_offdiag']:.4f}\n"
        f"  {b}: offdiag={agg[b]['offdiag_cos_mean']:.4f} H={agg[b]['latent_attn_entropy_mean']:.4f} "
        f"div={agg[b]['diversity_1_minus_offdiag']:.4f}"
    )
    print(f"\nDone → {OUT}")


if __name__ == "__main__":
    main()
