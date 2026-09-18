#!/usr/bin/env python3
"""Seeker-style **text → image** and **text → spatial** attention overlays.

Not action→vision. Mirrors ``yrc_spatial_focus_seeker``:
  TaskProprioQueryComposer(T5) → SoftIntentRefiner over media tokens.

- **image**: frozen ViT-B/16 patches on raw RGB (same spirit as text_query_rgb)
- **spatial**: VGGT patch tokens from the loaded FastWAM (trained anticollapse
  VGGT + Perceiver latents; Seeker intent/query heads are the new modules)

Default ckpt = future_anticollapse step_118005 loaded into the Seeker factory
(``strict=False`` on perceiver so intent_refiner / query_composer stay init).

Example:
  bash scripts/run_diag_seeker_text_image_spatial.sh cuda:0
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import get_method, instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.load_text_embed_cache import load_task_from_dataset, load_text_embed_cache  # noqa: E402
from fastwam.models.wan22.yrc_spatial_focus_seeker import (  # noqa: E402
    SoftIntentRefiner,
    TaskProprioQueryComposer,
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
DEFAULT_CKPT = Path(
    "/mnt/data/oss/data/ckpt/fastwam/"
    "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/"
    "2026-09-08_14-56-47/checkpoints/weights/step_118005.pt"
)
DEFAULT_STATS = Path(
    "/mnt/data/oss/data/ckpt/fastwam/"
    "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse/"
    "2026-09-08_14-56-47/dataset_stats.json"
)
# Use Seeker factory so spatial path exposes IntentRefiner attn
DEFAULT_TASK_CFG = "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_seeker"
DEFAULT_VGGT = "/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt"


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
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def _heat_from_attn(attn_mn: torch.Tensor) -> np.ndarray:
    """attn [B,M,N] or [B,N] → normalized [N] numpy."""
    a = attn_mn.detach().float()
    if a.ndim == 3:
        a = a.mean(dim=1)  # mean over latent queries
    a = a[0]
    a = a / a.sum().clamp(min=1e-8)
    return a.cpu().numpy()


def _reshape_grid(vec: np.ndarray) -> tuple[np.ndarray, int, int]:
    n = int(vec.shape[0])
    gh = int(math.floor(math.sqrt(n)))
    while gh > 1 and n % gh != 0:
        gh -= 1
    gw = n // gh
    return vec.reshape(gh, gw), gh, gw


def _upsample_heat(grid: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    t = torch.from_numpy(grid.astype(np.float32))[None, None]
    t = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)[0, 0]
    h = t.numpy()
    h = h - h.min()
    if h.max() > 0:
        h = h / h.max()
    return h


def _entropy(p: np.ndarray) -> float:
    p = p.astype(np.float64)
    p = p / max(p.sum(), 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum())


class VitPatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ViT_B_16_Weights, vit_b_16

        weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.vit = vit_b_16(weights=weights)
        self.vit.heads = nn.Identity()
        # torchvision Weights.meta may omit mean/std depending on version
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        meta = getattr(weights, "meta", None) or {}
        if isinstance(meta, dict):
            mean = meta.get("mean", mean)
            std = meta.get("std", std)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.img_size = 224
        self.patch = 16
        self.dim = 768

    @torch.no_grad()
    def forward(self, rgb_hwc: np.ndarray, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
        pil = Image.fromarray(rgb_hwc.astype(np.uint8)).resize(
            (self.img_size, self.img_size), Image.BILINEAR
        )
        rgb_r = np.asarray(pil, dtype=np.uint8)
        x = torch.from_numpy(rgb_r).permute(2, 0, 1).float() / 255.0
        x = x.unsqueeze(0).to(device)
        x = (x - self.mean.to(device)) / self.std.to(device)
        # torchvision vit forward_features → tokens including CLS
        feats = self.vit._process_input(x)
        n = feats.shape[0]
        batch_class = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class, feats], dim=1)
        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder.dropout(x)
        x = self.vit.encoder.layers(x)
        x = self.vit.encoder.ln(x)
        patches = x[:, 1:, :]  # drop CLS → [B,196,768]
        return patches, rgb_r


def load_seeker_model(ckpt: Path, stats: Path, task_cfg: str, latents: int, device: str):
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None)
    cfg = compose(
        config_name="sim_robotwin",
        overrides=[
            f"task={task_cfg}",
            f"ckpt={ckpt}",
            f"EVALUATION.dataset_stats_path={stats}",
            f"model.vggt_pretrained_path={DEFAULT_VGGT}",
            f"model.spatial_perceiver_num_latents={latents}",
            "model.load_text_encoder=false",
            "model.skip_dit_load_from_pretrain=true",
        ],
    )
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    target = model_cfg.pop("_target_")
    factory = get_method(target)
    allowed = set(inspect.signature(factory).parameters.keys())
    filtered = {k: v for k, v in model_cfg.items() if k in allowed}
    model = factory(**filtered, model_dtype=torch.bfloat16, device=device)
    model.load_checkpoint(str(ckpt))
    model = model.to(device).eval()

    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
    return model, processor, cfg


@torch.no_grad()
def seeker_attn_over_media(
    media: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    *,
    latents: torch.Tensor | None,
    num_latents: int,
    dim: int,
    context_dim: int,
    proprio: torch.Tensor | None,
    seeker_iters: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Run TaskProprioQueryComposer + SoftIntentRefiner; return attn [B,M,N]."""
    composer = TaskProprioQueryComposer(
        dim=dim, proprio_dim=None if proprio is None else int(proprio.shape[-1]), context_dim=context_dim
    ).to(device=device, dtype=dtype)
    refiner = SoftIntentRefiner(dim=dim, num_heads=min(8, dim // 64 if dim >= 64 else 1), num_iters=seeker_iters).to(
        device=device, dtype=dtype
    )
    # Prefer matching head count
    heads = 8 if dim % 8 == 0 else (4 if dim % 4 == 0 else 1)
    refiner = SoftIntentRefiner(dim=dim, num_heads=heads, num_iters=seeker_iters).to(
        device=device, dtype=dtype
    )

    if latents is None:
        lat = torch.randn(1, num_latents, dim, device=device, dtype=dtype) * 0.02
    else:
        lat = latents.to(device=device, dtype=dtype)
        if lat.ndim == 2:
            lat = lat.unsqueeze(0)

    base_q = composer(context.to(dtype=dtype), context_mask, proprio)
    _, attn = refiner(media.to(dtype=dtype), lat + base_q.unsqueeze(1))
    return attn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--task-cfg", type=str, default=DEFAULT_TASK_CFG)
    parser.add_argument("--latents", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument("--camera", type=str, default="cam_high")
    parser.add_argument("--seeker-iters", type=int, default=2)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT
        / "diag_out"
        / f"seeker_text_image_spatial_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[seeker-diag] device={device}")
    print(f"[seeker-diag] ckpt={args.ckpt}")
    print(f"[seeker-diag] out={args.out_dir}")

    model, processor, _cfg = load_seeker_model(
        args.ckpt, args.stats, args.task_cfg, args.latents, str(device)
    )
    vit = VitPatchEncoder().to(device).eval()
    gallery = args.out_dir / "_gallery"
    gallery.mkdir(parents=True, exist_ok=True)

    summary = {
        "ckpt": str(args.ckpt),
        "note": (
            "Seeker-style text→image (ViT RGB) and text→spatial (VGGT). "
            "Not action attention. IntentRefiner/QueryComposer are init "
            "(anticollapse ckpt has no Seeker heads); Perceiver latents from ckpt."
        ),
        "tasks": {},
    }

    # Trained perceiver latents (shared init queries for spatial Seeker)
    perc_latents = model.spatial_perceiver.latents.detach()

    for task_name in args.tasks:
        print("=" * 60, task_name)
        ds = args.data_root / task_name
        mp4 = (
            ds
            / "videos"
            / "chunk-000"
            / f"observation.images.{args.camera}"
            / f"episode_{args.episode:06d}.mp4"
        )
        task_str = load_task_from_dataset(0, ds)
        emb = load_text_embed_cache(task=task_str, cache_dir=args.cache_dir)
        ctx = emb["context"].clone()
        mask = emb["mask"].clone()
        ctx[~mask] = 0.0
        mask = torch.ones_like(mask)
        context = ctx.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        context_mask = mask.unsqueeze(0).to(device=device, dtype=torch.bool)
        context_dim = int(context.shape[-1])

        rgb = _read_rgb_frame(mp4, args.frame_index)
        task_dir = args.out_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        _save_png(task_dir / "rgb.png", rgb)

        # ---- image: ViT patches + Seeker IntentRefiner ----
        img_tokens, rgb_224 = vit(rgb, device)
        img_dim = int(img_tokens.shape[-1])
        attn_img = seeker_attn_over_media(
            img_tokens.to(dtype=torch.float32),
            context.to(dtype=torch.float32),
            context_mask,
            latents=None,
            num_latents=min(16, args.latents),
            dim=img_dim,
            context_dim=context_dim,
            proprio=None,
            seeker_iters=args.seeker_iters,
            device=device,
            dtype=torch.float32,
        )
        vec_img = _heat_from_attn(attn_img)
        grid_img, gh_i, gw_i = _reshape_grid(vec_img)
        heat_img = _upsample_heat(grid_img, (rgb.shape[0], rgb.shape[1]))
        heat_img_224 = _upsample_heat(grid_img, (rgb_224.shape[0], rgb_224.shape[1]))
        overlay_img = _overlay(rgb, heat_img)
        _save_png(task_dir / "text_to_image_attn_grid.png", (grid_img / (grid_img.max() + 1e-8) * 255).astype(np.uint8))
        _save_png(task_dir / "text_to_image_overlay.png", overlay_img)
        _save_png(task_dir / "text_to_image_overlay_224.png", _overlay(rgb_224, heat_img_224))
        _save_png(gallery / f"{task_name}__text_to_image_overlay.png", overlay_img)

        # ---- spatial: VGGT patches via model + Seeker modules on perceiver ----
        cams = torch.stack(
            [torch.from_numpy(rgb).permute(2, 0, 1).contiguous() for _ in range(3)],
            dim=0,
        )
        vggt = processor.load_and_preprocess_images(cams)
        if not isinstance(vggt, torch.Tensor):
            vggt = torch.stack(list(vggt), dim=0)
        vggt = vggt.to(device=device, dtype=model.torch_dtype)
        # single "frame" with 3 cams: [1,3,C,H,W] expected by aggregator?
        # model._encode_vggt_spatial takes vggt_images like [B,S,C,H,W] or [B,C,H,W]
        if vggt.ndim == 4:
            # [V,C,H,W] → [1,V,C,H,W]
            vggt_in = vggt.unsqueeze(0)
        else:
            vggt_in = vggt

        # Raw VGGT patch tokens (same as Seeker media)
        aggregated_tokens_list, ps_idx = model.vggt.aggregator(vggt_in)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :].to(dtype=torch.float32)
        spat_dim = int(spatial_raw.shape[-1])

        # Prefer model's installed Seeker perceiver if present
        perc = model.spatial_perceiver
        if hasattr(perc, "intent_refiner") and hasattr(perc, "query_composer"):
            model._focus_context = context.to(dtype=model.torch_dtype)
            model._focus_context_mask = context_mask
            model._focus_proprio = None
            _lat, attn_sp = perc(
                spatial_raw.to(dtype=model.torch_dtype),
                context=model._focus_context,
                context_mask=model._focus_context_mask,
                proprio=None,
                return_attn=True,
            )
            # return_attn from SpatialSeekerResampler: after seeker, last layer may overwrite
            # SoftIntentRefiner attn is stored only if we call intent_refiner directly for clarity
            base_q = perc.query_composer(
                model._focus_context, model._focus_context_mask, None
            )
            lat = perc.latents.unsqueeze(0).expand(spatial_raw.shape[0], -1, -1)
            _q, attn_sp = perc.intent_refiner(
                spatial_raw.to(dtype=model.torch_dtype),
                lat.to(dtype=model.torch_dtype) + base_q.unsqueeze(1),
            )
            model._clear_focus()
        else:
            attn_sp = seeker_attn_over_media(
                spatial_raw,
                context.to(dtype=torch.float32),
                context_mask,
                latents=perc_latents.unsqueeze(0).to(dtype=torch.float32),
                num_latents=int(perc_latents.shape[0]),
                dim=spat_dim,
                context_dim=context_dim,
                proprio=None,
                seeker_iters=args.seeker_iters,
                device=device,
                dtype=torch.float32,
            )

        vec_sp = _heat_from_attn(attn_sp.float())
        grid_sp, gh_s, gw_s = _reshape_grid(vec_sp)
        heat_sp = _upsample_heat(grid_sp, (rgb.shape[0], rgb.shape[1]))
        overlay_sp = _overlay(rgb, heat_sp)
        _save_png(task_dir / "text_to_spatial_attn_grid.png", (grid_sp / (grid_sp.max() + 1e-8) * 255).astype(np.uint8))
        _save_png(task_dir / "text_to_spatial_overlay.png", overlay_sp)
        _save_png(gallery / f"{task_name}__text_to_spatial_overlay.png", overlay_sp)

        # Also save a side-by-side panel
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(rgb)
            axes[0].set_title("RGB")
            axes[0].axis("off")
            axes[1].imshow(overlay_img)
            axes[1].set_title(f"text→image (ViT {gh_i}x{gw_i})")
            axes[1].axis("off")
            axes[2].imshow(overlay_sp)
            axes[2].set_title(f"text→spatial (VGGT {gh_s}x{gw_s})")
            axes[2].axis("off")
            fig.suptitle(f"{task_name}: Seeker-style text query attn")
            fig.tight_layout()
            panel = task_dir / "panel_text_image_spatial.png"
            fig.savefig(panel, dpi=140, bbox_inches="tight")
            plt.close(fig)
            import shutil

            shutil.copy2(panel, gallery / f"{task_name}__panel.png")
        except Exception as e:
            print(f"[warn] panel failed: {e}")

        rec = {
            "task_name": task_name,
            "task_instruction": task_str,
            "prompt": emb["prompt"],
            "text_context_shape": list(context.shape),
            "image": {
                "tokens": int(img_tokens.shape[1]),
                "grid": [gh_i, gw_i],
                "entropy": _entropy(vec_img),
                "uniform_entropy": float(math.log(len(vec_img))),
                "vs_uniform": _entropy(vec_img) / max(math.log(len(vec_img)), 1e-8),
            },
            "spatial": {
                "tokens": int(spatial_raw.shape[1]),
                "grid": [gh_s, gw_s],
                "entropy": _entropy(vec_sp),
                "uniform_entropy": float(math.log(len(vec_sp))),
                "vs_uniform": _entropy(vec_sp) / max(math.log(len(vec_sp)), 1e-8),
            },
        }
        summary["tasks"][task_name] = rec
        with (task_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        print(
            f"[seeker-diag] {task_name}: "
            f"img vs_uniform={rec['image']['vs_uniform']:.3f} "
            f"spat vs_uniform={rec['spatial']['vs_uniform']:.3f}"
        )

    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    (args.out_dir / "README.md").write_text(
        "\n".join(
            [
                "# Seeker-style text → image / spatial attention",
                "",
                "This is **not** action→vision.",
                "",
                "Seeker mechanism:",
                "1. Pool T5 context (+ optional proprio FiLM) → base query",
                "2. SoftIntentRefiner: iterative Q=latents+query over media K/V",
                "3. Attn map = mean over heads (and latents) → overlay",
                "",
                "- `text_to_image_*`: media = ViT-B/16 RGB patches",
                "- `text_to_spatial_*`: media = VGGT patches (FastWAM spatial)",
                "- `_gallery/`: quick copies",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[seeker-diag] done → {args.out_dir}")


if __name__ == "__main__":
    main()
