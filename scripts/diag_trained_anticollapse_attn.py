#!/usr/bin/env python3
"""Visualize trained FastWAM attention on RGB (one frame / task).

Loads omega_perceiver_future_anticollapse (default step_118005, lat=128), runs a
short ``infer_action`` with MoT attn dump, and writes image overlays under
``diag_out/trained_anticollapse_attn_<ts>/``.

This uses the model's real action→vision / action→spatial attention (text is
already conditioning the network), not an untrained T5→ViT probe.

Example:
  bash scripts/run_diag_trained_anticollapse_attn.sh cuda:0
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import get_method, instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.load_text_embed_cache import load_task_from_dataset, load_text_embed_cache  # noqa: E402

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
DEFAULT_TASK_CFG = "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_anticollapse"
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


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    # size_wh = (W, H) for PIL
    return np.asarray(
        Image.fromarray(image.astype(np.uint8)).resize(size_wh, Image.BILINEAR),
        dtype=np.uint8,
    )


def _robotwin_stitch(
    head_hwc: np.ndarray,
    left_wrist_hwc: np.ndarray,
    right_wrist_hwc: np.ndarray,
) -> np.ndarray:
    """Match FastWAM robotwin concat: head 320x256 + wrists 160x128 → 320x384."""
    head = _resize_rgb(head_hwc, (320, 256))
    left = _resize_rgb(left_wrist_hwc, (160, 128))
    right = _resize_rgb(right_wrist_hwc, (160, 128))
    return np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)


def load_model(
    ckpt: Path,
    stats: Path,
    task_cfg: str,
    latents: int,
    device: str,
    model_overrides: list[str] | None = None,
    eval_config: Path | None = None,
):
    if eval_config is not None:
        cfg = OmegaConf.load(eval_config)
        if str(OmegaConf.select(cfg, "ckpt")) != str(ckpt):
            raise ValueError(f"Checkpoint mismatch: {eval_config} vs {ckpt}")
        if str(OmegaConf.select(cfg, "EVALUATION.dataset_stats_path")) != str(stats):
            raise ValueError(f"Dataset stats mismatch: {eval_config} vs {stats}")
        if model_overrides:
            raise ValueError("--eval-config already fixes model settings; do not add --model-override")
        OmegaConf.update(cfg, "model.load_text_encoder", False, merge=False)
        OmegaConf.update(cfg, "model.skip_dit_load_from_pretrain", True, merge=False)
        if OmegaConf.select(cfg, "model.vggt_pretrained_path") is not None:
            OmegaConf.update(cfg, "model.vggt_pretrained_path", DEFAULT_VGGT, merge=False)
    else:
        GlobalHydra.instance().clear()
        initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None)
        video_action_only = task_cfg.endswith("_direct_control")
        overrides = [
            f"task={task_cfg}",
            f"ckpt={ckpt}",
            f"EVALUATION.dataset_stats_path={stats}",
            "model.load_text_encoder=false",
            "model.skip_dit_load_from_pretrain=true",
        ]
        if not video_action_only:
            overrides.append(f"model.vggt_pretrained_path={DEFAULT_VGGT}")
        overrides.extend(model_overrides or [])
        cfg = compose(config_name="sim_robotwin", overrides=overrides)
    # Pure Direct models intentionally have no Perceiver.  Keep the CLI
    # override for Perceiver variants, but do not inject a foreign field into
    # Direct's structured Hydra config.
    if eval_config is None and OmegaConf.select(cfg, "model.spatial_perceiver_num_latents") is not None:
        OmegaConf.update(
            cfg,
            "model.spatial_perceiver_num_latents",
            int(latents),
            merge=False,
        )
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    target = model_cfg.pop("_target_")
    factory = get_method(target)
    signature = inspect.signature(factory)
    accepts_extra = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    allowed = set(signature.parameters.keys())
    filtered = (
        dict(model_cfg)
        if accepts_extra
        else {k: v for k, v in model_cfg.items() if k in allowed}
    )
    dropped = [] if accepts_extra else sorted(set(model_cfg.keys()) - allowed)
    if dropped:
        print(f"[info] drop unused model keys: {dropped}")
    model = factory(**filtered, model_dtype=torch.bfloat16, device=device)
    model.load_checkpoint(str(ckpt))
    model = model.to(device).eval()

    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
    return model, processor, cfg


def _proprio(model, processor) -> torch.Tensor:
    proprio_dim = int(getattr(model, "proprio_dim", None) or 14)
    proprio = torch.zeros((proprio_dim,), device=model.device, dtype=model.torch_dtype)
    try:
        state_key = processor.shape_meta["state"][0]["key"]
        state_batch = {"state": {state_key: torch.zeros((1, proprio_dim), dtype=torch.float32)}}
        state_batch = processor.action_state_transform(state_batch)
        state_batch = processor.normalizer.forward(state_batch)
        proprio = state_batch["state"][state_key][0].to(
            device=model.device, dtype=model.torch_dtype
        )
    except Exception as e:
        print(f"[warn] proprio normalize failed ({e}); zeros")
    return proprio


def _collect_gallery(task_vis: Path, gallery: Path, task_name: str) -> list[str]:
    """Copy a few representative image overlays into a flat gallery."""
    image_dir = task_vis / "image"
    if not image_dir.is_dir():
        # infer_action may nest under infer_action_* /
        cands = list(task_vis.glob("**/image"))
        image_dir = cands[0] if cands else None
    copied = []
    if image_dir is None or not image_dir.is_dir():
        return copied
    gallery.mkdir(parents=True, exist_ok=True)
    # Prefer last denoising step, middle layer if present
    pngs = sorted(image_dir.glob("*.png"))
    # Keep video/spatial related names
    prefer = [p for p in pngs if "video" in p.name or "spatial" in p.name or "vision" in p.name]
    picks = prefer if prefer else pngs
    # Limit to a handful
    for p in picks[:6]:
        dst = gallery / f"{task_name}__{p.name}"
        shutil.copy2(p, dst)
        copied.append(str(dst))
    return copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--task-cfg", type=str, default=DEFAULT_TASK_CFG)
    parser.add_argument("--eval-config", type=Path, default=None,
                        help="Use the exact resolved eval YAML used for success-rate testing.")
    parser.add_argument("--latents", type=int, default=128)
    parser.add_argument(
        "--model-override", action="append", default=[],
        help="Hydra model override; repeat for checkpoint-specific training settings.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument("--camera", type=str, default="cam_high")
    parser.add_argument("--left-wrist-camera", type=str, default="cam_left_wrist")
    parser.add_argument("--right-wrist-camera", type=str, default="cam_right_wrist")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--vis-steps", type=str, default="0,-1")
    parser.add_argument("--vis-layers", type=str, default="0,14,29")
    parser.add_argument(
        "--vis-tag",
        type=str,
        default="anticollapse",
        help="Label used in attention dump directories and filenames.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT
        / "diag_out"
        / f"trained_anticollapse_attn_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[trained-attn] device={device}")
    print(f"[trained-attn] ckpt={args.ckpt}")
    print(f"[trained-attn] out={args.out_dir}")

    model, processor, cfg = load_model(
        args.ckpt, args.stats, args.task_cfg, args.latents, device,
        model_overrides=args.model_override,
        eval_config=args.eval_config,
    )
    proprio = _proprio(model, processor)
    horizon = cfg.EVALUATION.action_horizon
    if horizon is None:
        horizon = 32

    vis_steps = [int(x) for x in args.vis_steps.split(",") if x.strip() != ""]
    vis_layers = [int(x) for x in args.vis_layers.split(",") if x.strip() != ""]

    summary = {
        "ckpt": str(args.ckpt),
        "latents": OmegaConf.select(cfg, "model.spatial_perceiver_num_latents") or args.latents,
        "num_inference_steps": args.num_inference_steps,
        "vis_steps": vis_steps,
        "vis_layers": vis_layers,
        "vis_tag": args.vis_tag,
        "model_overrides": args.model_override,
        "eval_config": str(args.eval_config) if args.eval_config else None,
        "tasks": {},
    }
    gallery = args.out_dir / "_gallery"

    for task_name in args.tasks:
        print("=" * 60, task_name)
        ds = args.data_root / task_name
        video_root = ds / "videos" / "chunk-000"
        mp4 = video_root / f"observation.images.{args.camera}" / f"episode_{args.episode:06d}.mp4"
        left_mp4 = video_root / f"observation.images.{args.left_wrist_camera}" / f"episode_{args.episode:06d}.mp4"
        right_mp4 = video_root / f"observation.images.{args.right_wrist_camera}" / f"episode_{args.episode:06d}.mp4"
        task_str = load_task_from_dataset(0, ds)
        emb = load_text_embed_cache(task=task_str, cache_dir=args.cache_dir)
        ctx = emb["context"].clone()
        mask = emb["mask"].clone()
        ctx[~mask] = 0.0
        mask = torch.ones_like(mask)  # match dataset Wan2.2 convention
        context = ctx.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        context_mask = mask.unsqueeze(0).to(device=model.device, dtype=torch.bool)

        rgb = _read_rgb_frame(mp4, args.frame_index)
        left_rgb = _read_rgb_frame(left_mp4, args.frame_index)
        right_rgb = _read_rgb_frame(right_mp4, args.frame_index)
        stitch = _robotwin_stitch(rgb, left_rgb, right_rgb)
        image = (
            torch.from_numpy(stitch)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=model.device, dtype=model.torch_dtype)
        )
        image = image * (2.0 / 255.0) - 1.0

    # Preserve actual camera identity/order for VGGT instead of repeating the
    # head image. This matters for spatial attention and patch projection.
        cams = torch.stack(
        [
            torch.from_numpy(view).permute(2, 0, 1).contiguous()
            for view in (rgb, left_rgb, right_rgb)
        ],
            dim=0,
        )
        infer_parameters = inspect.signature(model.infer_action).parameters
        if "vggt_image_is_pad" in infer_parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in infer_parameters.values()
        ):
            vggt = processor.load_and_preprocess_images(cams)
            if not isinstance(vggt, torch.Tensor):
                vggt = torch.stack(list(vggt), dim=0)
            vggt = vggt.to(device=model.device, dtype=model.torch_dtype)
        else:
            vggt = None

        task_vis = args.out_dir / task_name
        task_vis.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(task_vis / "rgb_cam_high.png")
        Image.fromarray(left_rgb).save(task_vis / "rgb_cam_left_wrist.png")
        Image.fromarray(right_rgb).save(task_vis / "rgb_cam_right_wrist.png")
        Image.fromarray(stitch).save(task_vis / "rgb_stitch_robotwin.png")

        with torch.no_grad():
            infer_kwargs = dict(
                prompt=None,
                context=context,
                context_mask=context_mask,
                input_image=image,
                action_horizon=int(horizon),
                proprio=proprio,
                num_inference_steps=int(args.num_inference_steps),
                seed=0,
                rand_device="cpu",
                tiled=False,
                vis_dir=str(task_vis),
                vis_steps=vis_steps,
                vis_layers=vis_layers,
                vis_tag=f"{args.vis_tag}_{task_name}",
                enable_attn_vis=True,
            )
            if vggt is not None:
                infer_kwargs["vggt_image_is_pad"] = vggt
            out = model.infer_action(**infer_kwargs)

        copied = _collect_gallery(task_vis, gallery, task_name)
        rec = {
            "task_name": task_name,
            "task_instruction": task_str,
            "prompt": emb["prompt"],
            "mp4": str(mp4),
            "left_wrist_mp4": str(left_mp4),
            "right_wrist_mp4": str(right_mp4),
            "vis_dir": str(task_vis),
            "gallery_copies": copied,
            "action_shape": list(out["action"].shape) if isinstance(out, dict) and "action" in out else None,
        }
        summary["tasks"][task_name] = rec
        with (task_vis / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        print(f"[trained-attn] {task_name}: wrote {task_vis} gallery={len(copied)}")

    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    readme = [
        f"# Trained {args.vis_tag} attention on RGB",
        "",
        f"- ckpt: `{args.ckpt}`",
        f"- latents: {args.latents}",
        "- What you see: MoT **action → video / spatial** attention overlaid on",
        "  the stitched robotwin image / VGGT view (text already conditions the model).",
        "",
        "Per task: `rgb_cam_high.png`, `rgb_stitch_robotwin.png`, plus `image/` from attn dump.",
        "Flat copies: `_gallery/`.",
        "",
        "Compare to untrained T5→ViT probe under `diag_out/text_query_rgb_*`.",
    ]
    (args.out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"[trained-attn] done → {args.out_dir}")


if __name__ == "__main__":
    # Avoid accidental unlimited dumps from env
    os.environ.pop("FASTWAM_ATTN_VIS_DIR", None)
    main()
