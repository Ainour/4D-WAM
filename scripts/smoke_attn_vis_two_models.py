#!/usr/bin/env python3
"""Smoke-run MoT attention visualization: FastWAM-MoT vs omega_perceiver.

Uses one hanging_mug frame + a short infer_action (10 steps) with selected layers.

  conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
  cd /mnt/data/nas/yangrc/project/FastWAM
  PYTHONPATH=src python scripts/smoke_attn_vis_two_models.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

VIS_ROOT = Path(os.environ.get("FASTWAM_ATTN_VIS_DIR", str(ROOT / "attn_vis_mot_smoke")))

CASES = [
    {
        "name": "fastwam_mot_dit",
        "tag": "omega_mot_dit_mix5",
        "task": "final_robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_select",
        "ckpt": "/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_select/2026-08-07_22-34-48/checkpoints/weights/omega_mot_dit_mix5.pt",
        "stats": "/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_select/2026-08-07_22-34-48/dataset_stats.json",
        "overrides": [
            "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
        ],
    },
    {
        "name": "omega_perceiver",
        "tag": "omega_perceiver_64_mix5_re",
        "task": "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver",
        "ckpt": "/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-13_08-57-49/checkpoints/weights/omega_perceiver_64_mix5_re.pt",
        "stats": "/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver/2026-08-13_08-57-49/dataset_stats.json",
        "overrides": [
            "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
            "model.spatial_perceiver_num_latents=64",
        ],
    },
]


def _frame_from_eval_mp4() -> np.ndarray:
    mp4 = (
        ROOT
        / "evaluate_results/robotwin/omega_mot_dit_mix5/20260810_114704/hanging_mug/episode0_randomized-false_success-true.mp4"
    )
    if mp4.exists():
        try:
            import imageio.v2 as imageio

            reader = imageio.get_reader(str(mp4))
            frame = reader.get_data(0)
            reader.close()
            return np.asarray(frame)
        except Exception as e:
            print(f"[warn] cannot read mp4 ({e}); using synthetic image")
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack(
        [
            (xx * 255 / w).astype(np.uint8),
            (yy * 255 / h).astype(np.uint8),
            np.full((h, w), 128, dtype=np.uint8),
        ],
        axis=-1,
    )


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(image.astype(np.uint8)).resize(size_wh, Image.BILINEAR),
        dtype=np.uint8,
    )


def build_inputs(processor, device: str, dtype: torch.dtype):
    frame = _frame_from_eval_mp4()  # HWC uint8
    head = _resize_rgb(frame, (320, 256))
    left = _resize_rgb(frame, (160, 128))
    right = _resize_rgb(frame, (160, 128))
    stitch = np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)
    image = torch.from_numpy(stitch).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    image = image * (2.0 / 255.0) - 1.0

    # processor expects a batched CHW tensor [N,3,H,W] (it checks image_list.shape)
    cams = torch.stack(
        [torch.from_numpy(frame).permute(2, 0, 1).contiguous() for _ in range(3)],
        dim=0,
    )
    vggt = processor.load_and_preprocess_images(cams)
    if not isinstance(vggt, torch.Tensor):
        vggt = torch.stack(list(vggt), dim=0)
    vggt = vggt.to(device=device, dtype=dtype)
    return image, vggt


def load_model(case: dict):
    import inspect

    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None)
    overrides = [
        f"task={case['task']}",
        f"ckpt={case['ckpt']}",
        f"EVALUATION.dataset_stats_path={case['stats']}",
    ] + list(case["overrides"])
    cfg = compose(config_name="sim_robotwin", overrides=overrides)

    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = True
    model_cfg.skip_dit_load_from_pretrain = True

    # Drop keys not accepted by the factory (e.g. vggt_type is consumed inside loader).
    target = model_cfg.pop("_target_")
    # resolve callable
    from hydra.utils import get_method

    factory = get_method(target)
    allowed = set(inspect.signature(factory).parameters.keys())
    filtered = {k: v for k, v in model_cfg.items() if k in allowed}
    dropped = sorted(set(model_cfg.keys()) - allowed)
    if dropped:
        print(f"[info] dropping unused model cfg keys: {dropped}")

    model = factory(**filtered, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(case["ckpt"])
    model = model.to("cuda").eval()

    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(case["stats"]))
    return model, processor, cfg


def run_case(case: dict):
    print("=" * 80)
    print(f"Running {case['name']}  tag={case['tag']}")
    print("=" * 80)
    model, processor, cfg = load_model(case)
    image, vggt = build_inputs(processor, device=model.device, dtype=model.torch_dtype)

    proprio_dim = int(getattr(model, "proprio_dim", None) or 14)
    proprio = torch.zeros((proprio_dim,), device=model.device, dtype=model.torch_dtype)
    try:
        state_key = processor.shape_meta["state"][0]["key"]
        state_batch = {
            "state": {state_key: torch.zeros((1, proprio_dim), dtype=torch.float32)}
        }
        state_batch = processor.action_state_transform(state_batch)
        state_batch = processor.normalizer.forward(state_batch)
        proprio = state_batch["state"][state_key][0].to(
            device=model.device, dtype=model.torch_dtype
        )
    except Exception as e:
        print(f"[warn] proprio normalize failed ({e}); using zeros")

    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    vis_dir = str(VIS_ROOT / case["name"])
    os.makedirs(vis_dir, exist_ok=True)

    if vggt.ndim == 5:
        vggt_in = vggt[0]
    else:
        vggt_in = vggt

    horizon = cfg.EVALUATION.action_horizon
    if horizon is None:
        horizon = 32

    with torch.no_grad():
        out = model.infer_action(
            prompt=DEFAULT_PROMPT.format(task="hanging_mug"),
            input_image=image,
            action_horizon=int(horizon),
            proprio=proprio,
            num_inference_steps=10,
            seed=0,
            rand_device="cpu",
            tiled=False,
            vggt_image_is_pad=vggt_in,
            vis_dir=vis_dir,
            vis_steps=[0, -1],
            vis_layers=[0, 14, 29],
            vis_tag=case["tag"],
        )
    print(f"action shape={tuple(out['action'].shape)}  vis -> {vis_dir}")
    for root, _, files in os.walk(vis_dir):
        for f in sorted(files):
            if f.endswith(".png"):
                print(" ", Path(root) / f)
    del model
    torch.cuda.empty_cache()


def main():
    VIS_ROOT.mkdir(parents=True, exist_ok=True)
    which = os.environ.get("ATTN_VIS_CASES", "all")
    cases = (
        CASES
        if which == "all"
        else [c for c in CASES if c["name"] in which.split(",")]
    )
    for case in cases:
        run_case(case)
    print(f"\nDone. Figures under: {VIS_ROOT}")


if __name__ == "__main__":
    main()
