#!/usr/bin/env python3
"""Run one checkpoint inference on a recorded RoboTwin frame and dump deformable weights."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
TASK = "robotwin_uncond_3cam_384_1e-4_select_yrc_multiscale_deformable_fusion"
CKPT = Path("/mnt/data/oss/data/ckpt/fastwam/robotwin_uncond_3cam_384_1e-4_select_yrc_multiscale_deformable_fusion/2026-10-06_22-05-06/checkpoints/weights/step_118005.pt")
STATS = CKPT.parents[2] / "dataset_stats.json"
VGGT = Path("/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt")
DEFAULT_VIDEO = ROOT / "evaluate_results/robotwin/aaaaresults/select_depth/20260605_222122/open_microwave/episode0_randomized-false_success-true.mp4"


def resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(image.astype(np.uint8)).resize(size, Image.Resampling.BILINEAR))


def main() -> None:
    video_path = Path(os.environ.get("FASTWAM_DEFORMABLE_SOURCE_VIDEO", str(DEFAULT_VIDEO)))
    capture_dir = Path(os.environ.get("FASTWAM_DEFORMABLE_ATTN_DIR", str(ROOT / "multiscale_deformable_attention_capture/open_microwave")))
    frame_index = int(os.environ.get("FASTWAM_DEFORMABLE_SOURCE_FRAME", "0"))
    reader = imageio.get_reader(str(video_path))
    frame = np.asarray(reader.get_data(frame_index))
    reader.close()
    frame = frame[..., :3]
    # RoboTwin's saved preview is a stacked multi-view montage. Use only its
    # upper panel as the head-view smoke input; never feed the montage itself
    # as if it were a single camera image. Live policy capture uses raw RGB.
    head_frame = frame[: max(1, frame.shape[0] // 2)]

    head = resize(head_frame, (320, 256))
    left = resize(head_frame, (160, 128))
    right = resize(head_frame, (160, 128))
    mosaic = np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)
    image = torch.from_numpy(mosaic).permute(2, 0, 1).unsqueeze(0).cuda().to(torch.bfloat16)
    image = image * (2.0 / 255.0) - 1.0

    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3")
    cfg = compose(config_name="sim_robotwin", overrides=[
        f"task={TASK}", f"ckpt={CKPT}", f"EVALUATION.dataset_stats_path={STATS}",
        f"model.vggt_pretrained_path={VGGT}", "model.spatial_perceiver_num_latents=128",
    ])
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = True
    model_cfg.skip_dit_load_from_pretrain = True
    model = instantiate(model_cfg, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(str(CKPT))
    model = model.to("cuda").eval()

    processor = instantiate(cfg.data.train.processor).eval()
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(STATS)))
    camera_batch = torch.stack([
        torch.from_numpy(head_frame).permute(2, 0, 1).contiguous() for _ in range(3)
    ])
    vggt_input = processor.load_and_preprocess_images(camera_batch).to(device="cuda", dtype=torch.bfloat16)
    if vggt_input.ndim == 5:
        vggt_input = vggt_input[0]

    proprio_dim = int(getattr(model, "proprio_dim", None) or 14)
    state_key = processor.shape_meta["state"][0]["key"]
    state_batch = {"state": {state_key: torch.zeros((1, proprio_dim), dtype=torch.float32)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    proprio = state_batch["state"][state_key][0].to(device="cuda", dtype=torch.bfloat16)

    os.environ["FASTWAM_DEFORMABLE_ATTN_DIR"] = str(capture_dir)
    os.environ["FASTWAM_DEFORMABLE_ATTN_MAX_FRAMES"] = "1"
    action_horizon = int(cfg.EVALUATION.action_horizon or 32)
    with torch.no_grad():
        result = model.infer_action(
            prompt=DEFAULT_PROMPT.format(task="open_microwave"),
            input_image=image,
            action_horizon=action_horizon,
            proprio=proprio,
            num_inference_steps=10,
            seed=0,
            rand_device="cpu",
            tiled=False,
            vggt_image_is_pad=vggt_input,
            deformable_attn_image=head_frame,
            deformable_attn_image_source="offline_video_upper_panel_assumed_head_camera",
        )
    print(f"Captured action={tuple(result['action'].shape)} from {video_path} frame {frame_index} -> {capture_dir}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
