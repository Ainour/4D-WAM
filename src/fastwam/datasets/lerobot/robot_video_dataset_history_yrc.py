import hashlib
import os
from typing import Optional
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F

from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate

from .base_lerobot_dataset_yrc import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc
from accelerate import PartialState

logger = get_logger(__name__)

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        num_history_frames: int = 0,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal",
        override_instruction: Optional[str] = None,
    ):
        self.num_frames = int(num_frames)
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        self.num_history_frames = int(num_history_frames)

        if self.action_video_freq_ratio <= 0:
            raise ValueError(f"`action_video_freq_ratio` must be positive, got {self.action_video_freq_ratio}")
        if self.num_history_frames < 0:
            raise ValueError(f"`num_history_frames` must be non-negative, got {self.num_history_frames}")

        self.past_obs_size = self.num_history_frames * self.action_video_freq_ratio
        self.current_video_index = self.num_history_frames

        shape_meta_container = (
            OmegaConf.to_container(shape_meta, resolve=True)
            if isinstance(shape_meta, DictConfig)
            else shape_meta
        )

        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=shape_meta_container,
            obs_size=self.num_frames,
            action_size=self.num_frames - 1,
            past_obs_size=self.past_obs_size,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
        )

        assert (self.num_frames - 1) % self.action_video_freq_ratio == 0, (
            f"num_frames-1 must be divisible by action_video_freq_ratio, "
            f"got {self.num_frames - 1} and {self.action_video_freq_ratio}"
        )

        future_video_transitions = (self.num_frames - 1) // self.action_video_freq_ratio
        total_video_transitions = self.num_history_frames + future_video_transitions
        assert total_video_transitions % 4 == 0, (
            f"total video transitions must be divisible by 4 for tokenization, "
            f"got history={self.num_history_frames}, future={future_video_transitions}, "
            f"total={total_video_transitions}"
        )

        self.video_sample_indices = list(
            range(0, self.past_obs_size + self.num_frames, self.action_video_freq_ratio)
        )

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )

        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)

            if hasattr(processor, "set_past_obs_size"):
                processor.set_past_obs_size(self.past_obs_size)

            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError(
                        "pretrained_norm_stats must be provided for validation/test sets "
                        "since we don't want to calculate stats on them."
                    )
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None

                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

    def __len__(self):
        return len(self.lerobot_dataset)

    def _get(self, idx):
        sample_idx = idx
        sample = None

        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]

            if self.past_obs_size > 0:
                image_is_pad_for_retry = image_is_pad[self.past_obs_size:]
                proprio_is_pad_for_retry = proprio_is_pad[self.past_obs_size:]
            else:
                image_is_pad_for_retry = image_is_pad
                proprio_is_pad_for_retry = proprio_is_pad

            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad_for_retry.any().item()):
                has_pad = True
            if bool(proprio_is_pad_for_retry.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))

        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :]
            T_video, C, H, W = video.shape

        image_is_pad = image_is_pad[self.video_sample_indices].bool()

        video_cond_mask = torch.zeros_like(image_is_pad, dtype=torch.bool)
        video_cond_mask[: self.current_video_index + 1] = ~image_is_pad[: self.current_video_index + 1]

        vggt_image_is_pad = sample["processed_vggt_images"][
            self.lerobot_dataset.image_meta[0]["key"]
        ][self.video_sample_indices].to(torch.bfloat16)

        lam_images = sample.get("lam_images", None)
        if lam_images is not None and torch.is_tensor(lam_images):
            if lam_images.shape[0] == len(self.video_sample_indices):
                pass
            elif lam_images.shape[0] >= self.video_sample_indices[-1] + 1:
                lam_images = lam_images[self.video_sample_indices]

        video = video.reshape(num_cameras, T_video, C, H, W)

        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )

            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )

            bottom = torch.cat([cam_left, cam_right], dim=-1)
            video = torch.cat([cam_top, bottom], dim=-2)

        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)

        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        video = video.permute(1, 0, 2, 3)  # [C, T_video, H, W]

        action = sample["action"]

        proprio_start = self.past_obs_size
        proprio_end = proprio_start + self.num_frames - 1
        proprio = sample["proprio"][proprio_start:proprio_end, :]
        proprio_is_pad = sample["proprio_is_pad"][proprio_start:proprio_end]

        if video.shape[1] <= self.num_history_frames + 1:
            raise ValueError(f"`video` must include history/current/future frames, got shape {tuple(video.shape)}")

        future_video_transitions = video.shape[1] - 1 - self.num_history_frames
        if future_video_transitions <= 0:
            raise ValueError(
                f"`video` must have at least one future transition, got shape {tuple(video.shape)} "
                f"and num_history_frames={self.num_history_frames}"
            )

        if action.shape[0] % future_video_transitions != 0:
            raise ValueError(
                f"`action` horizon must be divisible by future video transitions, "
                f"got action horizon={action.shape[0]}, future video transitions={future_video_transitions}"
            )

        task = sample["instruction"]
        if self.override_instruction is not None:
            task = self.override_instruction

        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "video_cond_mask": video_cond_mask,
            "vggt_image_is_pad": vggt_image_is_pad,
            "lam_images": lam_images,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": proprio_is_pad,
        }
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")

        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")

        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )

        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()

        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data