#!/usr/bin/env python3
"""Diagnose whether cached T5 text embeddings can query VGGT image patches.

For each RoboTwin select task, take **one frame**, load the task's precomputed
T5 context, encode the frame with frozen VGGT-Ω, then compute soft attention
from text → patches (Seeker-style readout, **untrained** linear map into VGGT
space). Saves RGB + heatmaps + a small JSON summary.

This does **not** train Seeker. It answers: given *current* T5 caches and VGGT
patches, does a simple text query produce a spatially structured / instruction-
sensitive map (vs a control prompt), before you invest in Seeker training.

Example:
  PYTHONPATH=src python scripts/diag_text_query_image.py \\
    --device cuda:0 \\
    --out-dir diag_out/text_query_image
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.load_text_embed_cache import (  # noqa: E402
    DEFAULT_PROMPT,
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
DEFAULT_VGGT = Path("/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt")
def _read_rgb_frame(mp4: Path, frame_index: int) -> np.ndarray:
    import av

    with av.open(str(mp4)) as container:
        stream = container.streams.video[0]
        n = stream.frames or 0
        # Prefer a mid-episode frame when index < 0
        if frame_index < 0:
            if n > 0:
                frame_index = int(n // 2)
            else:
                frame_index = 30
        idx = 0
        for frame in container.decode(video=0):
            if idx == frame_index:
                return frame.to_ndarray(format="rgb24")
            idx += 1
        raise IndexError(f"frame_index={frame_index} out of range (got {idx} frames) in {mp4}")


def _vggt_preprocess_rgb(rgb: np.ndarray, target_size: int = 518) -> torch.Tensor:
    """Match FastWAMProcessor.load_and_preprocess_images crop mode (approx)."""
    from PIL import Image
    import torchvision.transforms.functional as TF

    img = Image.fromarray(rgb)
    w, h = img.size
    new_w = target_size
    new_h = int(h * (new_w / w))
    new_h = max(14, (new_h // 14) * 14)
    img = img.resize((new_w, new_h), Image.BICUBIC)
    if new_h > target_size:
        top = (new_h - target_size) // 2
        img = img.crop((0, top, new_w, top + target_size))
        new_h = target_size
    t = TF.to_tensor(img)  # [3,H,W] in [0,1]
    return t


def _guess_patch_grid(n_patch: int, h: int, w: int, patch: int = 14) -> tuple[int, int]:
    gh, gw = h // patch, w // patch
    if gh * gw == n_patch:
        return gh, gw
    # fallback: near-square
    side = int(round(math.sqrt(n_patch)))
    for a in range(side, 0, -1):
        if n_patch % a == 0:
            return a, n_patch // a
    return 1, n_patch


def _attn_to_heatmap(attn_1d: torch.Tensor, gh: int, gw: int, out_hw: tuple[int, int]) -> np.ndarray:
    """attn [N] → float heatmap [H,W] in [0,1]."""
    a = attn_1d.detach().float().cpu().view(gh, gw)
    a = a - a.min()
    a = a / (a.max() + 1e-8)
    a = F.interpolate(a[None, None], size=out_hw, mode="bilinear", align_corners=False)[0, 0]
    return a.numpy()


def _overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    try:
        import matplotlib.cm as cm

        colored = cm.jet(heat)[..., :3]  # RGBA→RGB float
    except Exception:
        colored = np.stack([heat, np.zeros_like(heat), 1.0 - heat], axis=-1)
    base = rgb.astype(np.float32) / 255.0
    out = (1 - alpha) * base + alpha * colored
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def _save_png(path: Path, arr: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _pool_context(context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(dtype=context.dtype).unsqueeze(-1)
    return (context * m).sum(dim=0) / m.sum().clamp(min=1.0)


def _text_to_patch_attn(
    text_tokens: torch.Tensor,
    text_mask: torch.Tensor,
    patches: torch.Tensor,
    proj: torch.nn.Linear,
    mode: str = "pooled",
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    text_tokens [L,Dt], patches [N,Dv] → attn [N] (sums to 1).
    mode:
      - pooled: mean-pool valid text → one query
      - tokens: each valid token queries patches, then mean over tokens
    """
    patches_n = F.normalize(patches.float(), dim=-1)
    if mode == "pooled":
        q = proj(_pool_context(text_tokens, text_mask).unsqueeze(0)).float()  # [1,Dv]
        q = F.normalize(q, dim=-1)
        scores = (q @ patches_n.T) / max(temperature, 1e-6)  # [1,N]
        return scores.softmax(dim=-1).squeeze(0)
    # tokens
    valid = text_tokens[text_mask.bool()]
    if valid.numel() == 0:
        raise ValueError("empty text mask")
    q = F.normalize(proj(valid.float()), dim=-1)  # [Lv,Dv]
    scores = (q @ patches_n.T) / max(temperature, 1e-6)  # [Lv,N]
    attn = scores.softmax(dim=-1).mean(dim=0)
    return attn


def _metrics(attn: torch.Tensor) -> dict:
    p = attn.float().clamp(min=1e-12)
    p = p / p.sum()
    entropy = float((-(p * p.log())).sum().item())
    max_p = float(p.max().item())
    # effective number of patches
    n_eff = float(math.exp(entropy))
    topk = torch.topk(p, k=min(10, p.numel()))
    return {
        "entropy": entropy,
        "max_prob": max_p,
        "n_eff": n_eff,
        "top10_indices": topk.indices.tolist(),
        "top10_probs": [float(x) for x in topk.values.tolist()],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Text→image query diagnostic (T5 cache × VGGT patches)")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--vggt-ckpt", type=Path, default=DEFAULT_VGGT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--episode", type=int, default=0, help="episode index under chunk-000")
    parser.add_argument(
        "--frame-index",
        type=int,
        default=-1,
        help="frame index in mp4; -1 = middle frame",
    )
    parser.add_argument("--camera", type=str, default="cam_high")
    parser.add_argument("--seed", type=int, default=0, help="seed for text→VGGT projection")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument(
        "--mode",
        choices=["pooled", "tokens"],
        default="pooled",
        help="pooled text vector vs mean over token-wise attentions",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "diag_out" / f"text_query_image_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument(
        "--control-task",
        type=str,
        default="",
        help="optional control instruction if its T5 cache exists; else use uniform + cross-task mean",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[diag] device={device} out={args.out_dir}")

    from fastwam.models.wan22.yrc_vggt_loader import load_vggt

    vggt = load_vggt(str(args.vggt_ckpt), vggt_type="auto").to(device=device).float().eval()

    proj: torch.nn.Linear | None = None
    summary: dict = {
        "config": {
            "tasks": args.tasks,
            "episode": args.episode,
            "frame_index": args.frame_index,
            "camera": args.camera,
            "mode": args.mode,
            "temperature": args.temperature,
            "seed": args.seed,
            "control_task": args.control_task or None,
            "cache_dir": str(args.cache_dir),
            "vggt_ckpt": str(args.vggt_ckpt),
            "note": (
                "Linear text→VGGT map is randomly initialized (fixed seed). "
                "Absolute heatmaps are only weakly meaningful; prefer "
                "task−uniform and task−mean(other tasks) difference maps."
            ),
        },
        "tasks": {},
    }

    control_ctx = control_mask = None
    if args.control_task:
        try:
            control_emb = load_text_embed_cache(task=args.control_task, cache_dir=args.cache_dir)
            control_ctx = control_emb["context"].clone()
            control_mask = control_emb["mask"].clone()
            control_ctx[~control_mask] = 0.0
            print(f"[diag] using control_task={args.control_task!r}")
        except FileNotFoundError:
            print(f"[diag] control cache missing for {args.control_task!r}; using uniform + cross-task mean")

    # Pass 1: encode all tasks
    cached = []  # list of dicts with tensors on CPU for attn, rgb, etc.
    with torch.no_grad():
        for task_name in args.tasks:
            ds = args.data_root / task_name
            ep = f"episode_{args.episode:06d}.mp4"
            mp4 = ds / "videos" / "chunk-000" / f"observation.images.{args.camera}" / ep
            if not mp4.exists():
                raise FileNotFoundError(mp4)

            task_str = load_task_from_dataset(0, ds)
            emb = load_text_embed_cache(task=task_str, cache_dir=args.cache_dir)
            ctx = emb["context"].clone()
            mask = emb["mask"].clone()
            ctx[~mask] = 0.0

            rgb = _read_rgb_frame(mp4, args.frame_index)
            vggt_img = _vggt_preprocess_rgb(rgb)
            imgs = vggt_img.unsqueeze(0).unsqueeze(0).to(device=device)

            aggregated, ps_idx = vggt.aggregator(imgs)
            patches = aggregated[-1][:, 0, ps_idx:, :].squeeze(0).float()
            n_patch, d_v = patches.shape
            h, w = int(vggt_img.shape[1]), int(vggt_img.shape[2])
            gh, gw = _guess_patch_grid(n_patch, h, w)

            if proj is None:
                torch.manual_seed(args.seed)
                d_t = int(ctx.shape[-1])
                proj = torch.nn.Linear(d_t, d_v, bias=False).to(device)
                torch.nn.init.normal_(proj.weight, std=1.0 / math.sqrt(d_t))
                proj.eval()
                for p in proj.parameters():
                    p.requires_grad_(False)
                print(f"[diag] text_dim={d_t} vggt_dim={d_v} n_patch={n_patch} grid={gh}x{gw}")

            attn_task = _text_to_patch_attn(
                ctx.to(device), mask.to(device), patches, proj, mode=args.mode, temperature=args.temperature
            )
            if control_ctx is not None:
                attn_ctrl = _text_to_patch_attn(
                    control_ctx.to(device),
                    control_mask.to(device),
                    patches,
                    proj,
                    mode=args.mode,
                    temperature=args.temperature,
                )
            else:
                attn_ctrl = torch.full_like(attn_task, 1.0 / attn_task.numel())

            cached.append(
                {
                    "task_name": task_name,
                    "task_str": task_str,
                    "prompt": emb["prompt"],
                    "mp4": str(mp4),
                    "rgb": rgb,
                    "attn_task": attn_task.cpu(),
                    "attn_ctrl": attn_ctrl.cpu(),
                    "n_patch": n_patch,
                    "gh": gh,
                    "gw": gw,
                }
            )
            print(f"[diag] encoded {task_name} n_patch={n_patch}")

    # Pass 2: cross-task mean baseline + save
    for i, c in enumerate(cached):
        task_name = c["task_name"]
        attn_task = c["attn_task"]
        attn_uniform = torch.full_like(attn_task, 1.0 / attn_task.numel())
        attn_ctrl = c["attn_ctrl"]
        # leave-one-out mean of other tasks (same N assumed; if mismatch, skip)
        others = [cached[j]["attn_task"] for j in range(len(cached)) if j != i]
        if others and all(o.shape == attn_task.shape for o in others):
            attn_cross = torch.stack(others, dim=0).mean(dim=0)
            attn_cross = attn_cross / attn_cross.sum().clamp(min=1e-8)
        else:
            attn_cross = attn_uniform

        def _pos_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            d = (a - b).clamp(min=0)
            s = float(d.sum())
            return d / s if s > 1e-8 else a

        diff_ctrl = _pos_diff(attn_task, attn_ctrl)
        diff_uniform = _pos_diff(attn_task, attn_uniform)
        diff_cross = _pos_diff(attn_task, attn_cross)

        rgb = c["rgb"]
        gh, gw = c["gh"], c["gw"]
        heat_task = _attn_to_heatmap(attn_task, gh, gw, (rgb.shape[0], rgb.shape[1]))
        heat_diff_u = _attn_to_heatmap(diff_uniform, gh, gw, (rgb.shape[0], rgb.shape[1]))
        heat_diff_x = _attn_to_heatmap(diff_cross, gh, gw, (rgb.shape[0], rgb.shape[1]))
        heat_diff_c = _attn_to_heatmap(diff_ctrl, gh, gw, (rgb.shape[0], rgb.shape[1]))

        out_t = args.out_dir / task_name
        _save_png(out_t / "rgb.png", rgb)
        _save_png(out_t / "attn_task_overlay.png", _overlay(rgb, heat_task))
        _save_png(out_t / "attn_diff_vs_uniform_overlay.png", _overlay(rgb, heat_diff_u))
        _save_png(out_t / "attn_diff_vs_other_tasks_overlay.png", _overlay(rgb, heat_diff_x))
        _save_png(out_t / "attn_diff_vs_control_overlay.png", _overlay(rgb, heat_diff_c))
        _save_png(out_t / "attn_task_heat.png", (heat_task * 255).astype(np.uint8))

        m_task = _metrics(attn_task)
        cos_u = float(F.cosine_similarity(attn_task[None], attn_uniform[None], dim=-1).item())
        cos_x = float(F.cosine_similarity(attn_task[None], attn_cross[None], dim=-1).item())
        l1_u = float((attn_task - attn_uniform).abs().sum().item())
        l1_x = float((attn_task - attn_cross).abs().sum().item())

        rec = {
            "task_name": task_name,
            "task_instruction": c["task_str"],
            "prompt": c["prompt"],
            "mp4": c["mp4"],
            "n_patch": c["n_patch"],
            "grid": [gh, gw],
            "metrics_task": m_task,
            "vs_uniform_cosine": cos_u,
            "vs_uniform_l1": l1_u,
            "vs_other_tasks_cosine": cos_x,
            "vs_other_tasks_l1": l1_x,
        }
        summary["tasks"][task_name] = rec
        with (out_t / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)

        print(
            f"[diag] {task_name}: entropy={m_task['entropy']:.3f} max_p={m_task['max_prob']:.4f} "
            f"vs_uniform_cos={cos_u:.3f} vs_others_cos={cos_x:.3f}"
        )

    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = [
        "# Text → image query diagnostic",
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
        "",
        "Reading tips:",
        "- Low entropy / high max_p → query concentrates on few patches.",
        "- vs_other_tasks cos ≪ 1 and diff overlay on objects → T5 dirs differ across tasks.",
        "- Maps look random/noise → need a *learned* Seeker query (this Linear is untrained).",
    ]
    (args.out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[diag] done → {args.out_dir}")

if __name__ == "__main__":
    main()
