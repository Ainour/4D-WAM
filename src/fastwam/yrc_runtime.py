import logging
import os
import inspect
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image
import numpy as np
from einops import repeat
from omegaconf import OmegaConf

from .yrc_trainer_dit import Wan22Trainer
from .utils.logging_config import get_logger, setup_logging
from .utils.video_io import save_mp4
from .utils import misc

logger = get_logger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    if not isinstance(mixed_precision, str):
        raise ValueError(f"`mixed_precision` must be str, got {type(mixed_precision)}")
    key = mixed_precision.strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def create_wan22_model(
    model_id: str,
    tokenizer_model_id: str,
    dit_config,
    tokenizer_max_len: int = 512,
    train_shift: float = 5.0,
    infer_shift: float = 5.0,
    num_train_timesteps: int = 1000,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.wan22 import Wan22Core

    if isinstance(dit_config, DictConfig):
        dit_config = OmegaConf.to_container(dit_config, resolve=True)
    if not isinstance(dit_config, dict):
        raise ValueError(f"`dit_config` must resolve to a dict, got {type(dit_config)}")

    return Wan22Core.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        redirect_common_files=bool(redirect_common_files),
        dit_config=dit_config,
        train_shift=float(train_shift),
        infer_shift=float(infer_shift),
        num_train_timesteps=int(num_train_timesteps),
    )


def create_fastwam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam import FastWAM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_fastwam_joint(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam_joint import FastWAMJoint

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAMJoint.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_fastwam_idm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam_idm import (
        FastWAMIDM,
    )

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAMIDM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_yrc_fastwam_vggt(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None, 
):
    from .models.wan22.yrc_fastwam_vggt import FastWAM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        vggt_pretrained_path=vggt_pretrained_path, 
    )


def create_yrc_fastwam_vggt_mot(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None, 
):
    from .models.wan22.yrc_fastwam_vggt_mot import FastWAM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        vggt_pretrained_path=vggt_pretrained_path, 
    )

def _cfg_to_dict(cfg, name: str, *, allow_none: bool = True):
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    if cfg is None:
        if allow_none:
            return {}
        raise ValueError(f"`{name}` is required for FastWAM.")
    if not isinstance(cfg, dict):
        raise ValueError(f"`{name}` must resolve to a dict, got {type(cfg)}")
    return cfg


def _instantiate_yrc_fastwam(
    fastwam_cls,
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    **extra,
):
    """Shared Hydra factory body; forwards only kwargs accepted by `from_wan22_pretrained`."""
    video_dit_config = _cfg_to_dict(video_dit_config, "video_dit_config", allow_none=False)
    action_dit_config = _cfg_to_dict(action_dit_config, "action_dit_config")
    spatial_dit_config = _cfg_to_dict(spatial_dit_config, "spatial_dit_config")
    video_scheduler = _cfg_to_dict(video_scheduler, "video_scheduler")
    action_scheduler = _cfg_to_dict(action_scheduler, "action_scheduler", allow_none=False)
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )
    spatial_scheduler = _cfg_to_dict(spatial_scheduler, "spatial_scheduler")
    loss = _cfg_to_dict(loss, "loss")

    kwargs = {
        "device": device,
        "torch_dtype": model_dtype,
        "model_id": model_id,
        "tokenizer_model_id": tokenizer_model_id,
        "tokenizer_max_len": int(tokenizer_max_len),
        "load_text_encoder": bool(load_text_encoder),
        "proprio_dim": (None if proprio_dim is None else int(proprio_dim)),
        "redirect_common_files": bool(redirect_common_files),
        "video_dit_config": video_dit_config,
        "action_dit_config": action_dit_config,
        "spatial_dit_config": spatial_dit_config,
        "action_dit_pretrained_path": action_dit_pretrained_path,
        "skip_dit_load_from_pretrain": bool(skip_dit_load_from_pretrain),
        "mot_checkpoint_mixed_attn": bool(mot_checkpoint_mixed_attn),
        "video_train_shift": float(video_scheduler.get("train_shift", 5.0)),
        "video_infer_shift": float(video_scheduler.get("infer_shift", 5.0)),
        "video_num_train_timesteps": int(video_scheduler.get("num_train_timesteps", 1000)),
        "action_train_shift": float(action_scheduler["train_shift"]),
        "action_infer_shift": float(action_scheduler["infer_shift"]),
        "action_num_train_timesteps": int(action_scheduler["num_train_timesteps"]),
        "spatial_train_shift": float(spatial_scheduler.get("train_shift", 5.0)),
        "spatial_infer_shift": float(spatial_scheduler.get("infer_shift", 5.0)),
        "spatial_num_train_timesteps": int(spatial_scheduler.get("num_train_timesteps", 1000)),
        "loss_lambda_video": float(loss.get("lambda_video", 1.0)),
        "loss_lambda_action": float(loss.get("lambda_action", 1.0)),
        "loss_lambda_spatial": float(loss.get("lambda_spatial", 1.0)),
        "loss_lambda_spatial_future": float(loss.get("lambda_spatial_future", 1.0)),
        "loss_lambda_spatial_diversity": float(loss.get("lambda_spatial_diversity", 0.0)),
        "loss_lambda_spatial_variance": float(loss.get("lambda_spatial_variance", 0.0)),
        "loss_lambda_spatial_future_diversity": float(
            loss.get("lambda_spatial_future_diversity", 0.0)
        ),
        "loss_lambda_spatial_future_variance": float(
            loss.get("lambda_spatial_future_variance", 0.0)
        ),
        "detach_spatial_future_gt": bool(loss.get("detach_spatial_future_gt", False)),
        "use_spatial_future_cosine": bool(loss.get("use_spatial_future_cosine", True)),
        "spatial_variance_target": float(loss.get("spatial_variance_target", 1.0)),
        "spatial_future_variance_target": float(
            loss.get("spatial_future_variance_target", 1.0)
        ),
        "loss_lambda_vision_query": float(loss.get("lambda_vision_query", 0.5)),
        "loss_lambda_action_diversity": float(loss.get("lambda_action_diversity", 0.1)),
        "loss_lambda_as_align": float(loss.get("lambda_as_align", 0.1)),
        "loss_lambda_spotlight": float(loss.get("lambda_spotlight", 0.1)),
        "vggt_pretrained_path": vggt_pretrained_path,
        **extra,
    }

    sig = inspect.signature(fastwam_cls.from_wan22_pretrained)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fastwam_cls.from_wan22_pretrained(**kwargs)
    allowed = {name for name in sig.parameters if name != "cls"}
    return fastwam_cls.from_wan22_pretrained(**{k: v for k, v in kwargs.items() if k in allowed})


def create_yrc_fastwam_vggt_mot_dit(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
):
    from .models.wan22.yrc_fastwam_vggt_mot_dit import FastWAM

    return _instantiate_yrc_fastwam(
        FastWAM,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
    )


def _create_yrc_mot_dit_variant(
    module_name: str,
    class_name: str = "FastWAM",
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    **extra,
):
    import importlib

    module = importlib.import_module(f".models.wan22.{module_name}", package=__package__)
    fastwam_cls = getattr(module, class_name)
    return _instantiate_yrc_fastwam(
        fastwam_cls,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        **extra,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 128,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
    )


def create_yrc_fastwam_vggt_mot_dit_register(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_register",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
    )


def create_yrc_fastwam_vggt_mot_dit_register_perceiver(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 128,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_register_perceiver",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_depth(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 128,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_depth",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_delta(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_delta",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future",
        class_name="FastWAMFuture",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_3dmix(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 128,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
):
    """Perceiver MoT + 3D-Mix semantic-conditioned vision↔spatial gate (no gate labels)."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_3dmix",
        class_name="FastWAMPerceiver3DMix",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    """Future MoT + shared Perceiver with anti-collapse spatial losses.

    Config `loss` extras (see model yaml):
      lambda_spatial_diversity, lambda_spatial_variance,
      detach_spatial_future_gt, use_spatial_future_cosine, spatial_variance_target
    """
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse",
        class_name="FastWAMFutureAntiCollapse",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str | None = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 80,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    spatial_pool_input_hw=(24, 32),
    spatial_pool_output_hw=(8, 10),
    spatial_pool_use_norm: bool = True,
):
    """Original future anti-collapse with fixed 2-D raw-Omega pooling."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool",
        class_name="FastWAMFutureAntiCollapseGridPool",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        spatial_pool_input_hw=tuple(int(v) for v in spatial_pool_input_hw),
        spatial_pool_output_hw=tuple(int(v) for v in spatial_pool_output_hw),
        spatial_pool_use_norm=bool(spatial_pool_use_norm),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str | None = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 80,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    spatial_pool_input_hw=(24, 32),
    spatial_pool_output_hw=(8, 10),
    spatial_pool_use_norm: bool = True,
):
    """GridPool future model with anti-collapse on predicted clean future tokens."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti",
        class_name="FastWAMFutureAntiCollapseGridPoolFutureAnti",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        spatial_pool_input_hw=tuple(int(v) for v in spatial_pool_input_hw),
        spatial_pool_output_hw=tuple(int(v) for v in spatial_pool_output_hw),
        spatial_pool_use_norm=bool(spatial_pool_use_norm),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_spotlight(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    spotlight_lambda: float = 0.5,
    spotlight_tau: float = 0.5,
    spotlight_topk: int = 32,
    spotlight_border_dampen: float = 0.1,
    spotlight_hidden: int = 256,
    spotlight_use_student: bool = True,
    spotlight_train_with_student: bool = False,
):
    """Future MoT + anti-collapse + future-visual spotlight (image-diff teacher)."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_spotlight",
        class_name="FastWAMFutureVisualSpotlight",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        spotlight_lambda=float(spotlight_lambda),
        spotlight_tau=float(spotlight_tau),
        spotlight_topk=int(spotlight_topk),
        spotlight_border_dampen=float(spotlight_border_dampen),
        spotlight_hidden=int(spotlight_hidden),
        spotlight_use_student=bool(spotlight_use_student),
        spotlight_train_with_student=bool(spotlight_train_with_student),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_geohat(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    geohat_fourier_bands: int = 8,
    geohat_gate_hidden: int = 256,
):
    """Future MoT + anti-collapse + GeoHAT gated geometry→video fusion.

    Paper has no usable open-source code; this is a FastWAM-mapped adaptation.
    """
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_geohat",
        class_name="FastWAMFutureGeoHAT",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        geohat_fourier_bands=int(geohat_fourier_bands),
        geohat_gate_hidden=int(geohat_gate_hidden),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_vgdp(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    vgdp_dropout_p: float = 0.2,
    vgdp_num_heads: int = 8,
    vgdp_shared_dim: int = 512,
):
    """Future MoT + anti-collapse + VGDP modality dropout + bi-XAttn.

    Paper has no official repo; this is a FastWAM-mapped adaptation.
    """
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_vgdp",
        class_name="FastWAMFutureVGDP",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        vgdp_dropout_p=float(vgdp_dropout_p),
        vgdp_num_heads=int(vgdp_num_heads),
        vgdp_shared_dim=int(vgdp_shared_dim),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_seeker(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    seeker_iters: int = 2,
):
    """Future MoT + anti-collapse + Seeker-conditioned spatial queries (no AVA)."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_seeker",
        class_name="FastWAMFutureSeeker",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        seeker_iters=int(seeker_iters),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_ava(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    """Future MoT + anti-collapse + AVA soft patch gate (no Seeker)."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_ava",
        class_name="FastWAMFutureAVA",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_align(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    as_align_every_n_layers: int = 1,
):
    """Future MoT + anti-collapse + A→S KL-aligned to A→V."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_as_align",
        class_name="FastWAMFutureASAlign",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        as_align_every_n_layers=int(as_align_every_n_layers),
        as_mode="align",
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_bias(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    as_bias_tau: float = 1.0,
):
    """Future MoT + anti-collapse + A→S logit bias from A→V."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_as_bias",
        class_name="FastWAMFutureASBias",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        as_bias_tau=float(as_bias_tau),
        as_mode="bias",
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_route(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    """Future MoT + anti-collapse + A→V routes readout of spatial V."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_as_route",
        class_name="FastWAMFutureASRoute",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        as_mode="route",
    )


def _create_yrc_fastwam_future_as_copy(
    *,
    module_name: str,
    class_name: str,
    copy_mode: str,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int,
    load_text_encoder: bool,
    proprio_dim: int | None,
    action_dit_config,
    action_dit_pretrained_path: str | None,
    skip_dit_load_from_pretrain: bool,
    video_scheduler,
    action_scheduler,
    spatial_scheduler,
    loss,
    mot_checkpoint_mixed_attn: bool,
    redirect_common_files: bool,
    model_dtype: torch.dtype,
    device: str,
    vggt_pretrained_path: str | None,
    spatial_dit_config,
    spatial_perceiver_num_latents: int,
    spatial_perceiver_depth: int,
    spatial_perceiver_heads: int,
    spatial_perceiver_dim_head: int,
    spatial_perceiver_pretrained_path: str | None,
    as_copy_video_grid_hw,
    as_copy_head_grid_hw,
    as_copy_omega_grid_hw,
    as_copy_grid_output_hw,
    as_copy_scale: float,
    as_copy_middle_layers=None,
):
    extra_copy_kwargs = {}
    if as_copy_middle_layers is not None:
        extra_copy_kwargs["as_copy_middle_layers"] = tuple(
            int(layer) for layer in as_copy_middle_layers
        )
    return _create_yrc_mot_dit_variant(
        module_name,
        class_name=class_name,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        as_copy_mode=copy_mode,
        as_copy_video_grid_hw=tuple(int(v) for v in as_copy_video_grid_hw),
        as_copy_head_grid_hw=tuple(int(v) for v in as_copy_head_grid_hw),
        as_copy_omega_grid_hw=tuple(int(v) for v in as_copy_omega_grid_hw),
        as_copy_grid_output_hw=tuple(int(v) for v in as_copy_grid_output_hw),
        as_copy_scale=float(as_copy_scale),
        **extra_copy_kwargs,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_perceiver(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str | None = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 128,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    as_copy_video_grid_hw=(12, 10),
    as_copy_head_grid_hw=(8, 10),
    as_copy_omega_grid_hw=(24, 32),
    as_copy_grid_output_hw=(8, 10),
    as_copy_scale: float = 1.0,
):
    """Copy real joint-softmax A->head-video weights to Perceiver values."""
    return _create_yrc_fastwam_future_as_copy(
        module_name="yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_perceiver",
        class_name="FastWAMFutureASCopyPerceiver",
        copy_mode="perceiver",
        **locals(),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str | None = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 128,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    as_copy_video_grid_hw=(12, 10),
    as_copy_head_grid_hw=(8, 10),
    as_copy_omega_grid_hw=(24, 32),
    as_copy_grid_output_hw=(8, 10),
    as_copy_scale: float = 1.0,
):
    """Copy real joint-softmax A->head-video weights to pooled Omega values."""
    return _create_yrc_fastwam_future_as_copy(
        module_name="yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid",
        class_name="FastWAMFutureASCopyGrid",
        copy_mode="grid",
        **locals(),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str | None = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 80,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    as_copy_video_grid_hw=(12, 10),
    as_copy_head_grid_hw=(8, 10),
    as_copy_omega_grid_hw=(24, 32),
    as_copy_grid_output_hw=(8, 10),
    as_copy_scale: float = 1.0,
    as_copy_middle_layers=(6, 7, 8, 11, 12),
):
    """Copy head-video A->V distribution to A->S only in middle layers."""
    return _create_yrc_fastwam_future_as_copy(
        module_name="yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle",
        class_name="FastWAMFutureASCopyGridMiddle",
        copy_mode="grid",
        **locals(),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_fuse(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    """Future MoT + anti-collapse + fuse spatial into first-frame video tokens."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_as_fuse",
        class_name="FastWAMFutureASFuse",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        as_mode="fuse",
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_shared_k(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    """Future MoT + anti-collapse + shared spatial_curr key space."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_as_shared_k",
        class_name="FastWAMFutureASSharedK",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        as_mode="shared_k",
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_complementary_omega(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    complementary_omega_input_hw=(24, 32),
    complementary_omega_output_hw=(8, 10),
    complementary_modality_dropout: float = 0.1,
):
    """Future MoT with isolated raw-Omega/video complementary residuals."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_complementary_omega",
        class_name="FastWAMFutureComplementaryOmega",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        complementary_omega_input_hw=tuple(int(v) for v in complementary_omega_input_hw),
        complementary_omega_output_hw=tuple(int(v) for v in complementary_omega_output_hw),
        complementary_modality_dropout=float(complementary_modality_dropout),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_complementary_omega_sidecar(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
    sidecar_omega_input_hw=(24, 32),
    sidecar_omega_coarse_hw=(8, 10),
    sidecar_video_grid_hw=(12, 10),
    sidecar_video_head_rows: int = 8,
    sidecar_video_wrist_split_col: int = 5,
    sidecar_modality_dropout: float = 0.1,
    sidecar_enable_video_head: bool = True,
    sidecar_enable_video_left: bool = True,
    sidecar_enable_video_right: bool = True,
    sidecar_enable_omega: bool = True,
    sidecar_enable_common: bool = True,
):
    """Future MoT plus an exact-warm-start raw-Omega sidecar."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_complementary_omega_sidecar",
        class_name="FastWAMFutureComplementaryOmegaSidecar",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        sidecar_omega_input_hw=tuple(int(v) for v in sidecar_omega_input_hw),
        sidecar_omega_coarse_hw=tuple(int(v) for v in sidecar_omega_coarse_hw),
        sidecar_video_grid_hw=tuple(int(v) for v in sidecar_video_grid_hw),
        sidecar_video_head_rows=int(sidecar_video_head_rows),
        sidecar_video_wrist_split_col=int(sidecar_video_wrist_split_col),
        sidecar_modality_dropout=float(sidecar_modality_dropout),
        sidecar_enable_video_head=bool(sidecar_enable_video_head),
        sidecar_enable_video_left=bool(sidecar_enable_video_left),
        sidecar_enable_video_right=bool(sidecar_enable_video_right),
        sidecar_enable_omega=bool(sidecar_enable_omega),
        sidecar_enable_common=bool(sidecar_enable_common),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_video_guided_raw_omega_sidecar(
    **kwargs,
):
    """Future/Perceiver model plus A->head-video-guided raw Omega values."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_video_guided_raw_omega_sidecar",
        class_name="FastWAMFutureVideoGuidedRawOmegaSidecar",
        **kwargs,
    )


def create_yrc_fastwam_vggt_mot_dit_video_guided_raw_omega_direct(**kwargs):
    """Video/action-only model with no spatial expert, Perceiver, or future target."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_video_guided_raw_omega_direct",
        class_name="FastWAMVideoGuidedRawOmegaDirect",
        **kwargs,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_vs_key_alignment(**kwargs):
    """GridPool FutureAnti with direct same-position Video/Spatial key alignment."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_vs_key_alignment",
        class_name="FastWAMFutureVSKeyAlignment",
        **kwargs,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_attn_sharpen(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    attn_temperature: float = 0.5,
    attn_top_k: int = 0,
    attn_sharpen_scope: str = "all",
):
    """Omega-perceiver FastWAM with train-time attn temp/top-k + latent diversity.

    Isolated from base MoT/Perceiver: only this factory swaps in sharpened modules.
    Model yaml knobs: attn_temperature, attn_top_k, attn_sharpen_scope,
    loss.lambda_spatial_diversity / lambda_spatial_variance.
    """
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_attn_sharpen",
        class_name="FastWAMAttnSharpen",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        vggt_type=str(vggt_type),
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        attn_temperature=float(attn_temperature),
        attn_top_k=int(attn_top_k),
        attn_sharpen_scope=str(attn_sharpen_scope),
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_future_joint(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_future_joint",
        class_name="FastWAMFutureJoint",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
    )


def create_yrc_fastwam_vggt_mot_dit_register_perceiver_future(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: str | None = None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_register_perceiver_future",
        class_name="FastWAMRegisterPerceiverFuture",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
    )


def create_yrc_fastwam_vggt_mot_dit_perceiver_multi(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    spatial_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
    spatial_perceiver_num_latents: int = 64,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    vision_query_num_latents: int = 32,
    vision_query_perceiver_depth: int = 4,
    vision_query_perceiver_heads: int = 8,
    vision_query_perceiver_dim_head: int = 64,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_multi",
        class_name="FastWAMFuture",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        spatial_scheduler=spatial_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        vision_query_num_latents=int(vision_query_num_latents),
        vision_query_perceiver_depth=int(vision_query_perceiver_depth),
        vision_query_perceiver_heads=int(vision_query_perceiver_heads),
        vision_query_perceiver_dim_head=int(vision_query_perceiver_dim_head),
    )


def create_yrc_fastwam_vggt_mot_dit_vggt_only(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_vggt_only",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
    )


def create_yrc_fastwam_vggt_mot_dit_entropy(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_entropy",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
    )


def create_yrc_fastwam_vggt_mot_dit_entropy_spatial(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_entropy_spatial",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
    )


def create_yrc_fastwam_vggt_mot_dit_staticQ(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_staticQ",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
    )


def create_yrc_fastwam_vggt_mot_dit_see(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_see",
        "FastWAM_see",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
    )


def create_yrc_fastwam_vggt_depth(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_depth",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        vggt_type=str(vggt_type),
    )


def create_yrc_fastwam_vggt_depth_xwam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    vggt_type: str = "auto",
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_depth_xwam",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        vggt_type=str(vggt_type),
    )


def create_yrc_fastwam_lam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_lam",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
    )


def create_yrc_fastwam_lam_pal(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_lam_pal",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
    )


def create_yrc_fastwam_vdpm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vdpm",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
    )


def create_yrc_fastwam_vggt_geo(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    vggt_pretrained_path: str = None,
    spatial_dit_config=None,
):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_geo",
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        video_scheduler=video_scheduler,
        action_scheduler=action_scheduler,
        loss=loss,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        redirect_common_files=redirect_common_files,
        model_dtype=model_dtype,
        device=device,
        vggt_pretrained_path=vggt_pretrained_path,
        spatial_dit_config=spatial_dit_config,
    )


def build_datasets(data_cfg: DictConfig):
    train_ds = instantiate(data_cfg.train)
    # Ensure rank0 finished writing dataset_stats.json before any rank loads it for val.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if data_cfg.get("val") is None:
        val_ds = train_ds
    else:
        train_stats_path = data_cfg.train.get("pretrained_norm_stats")
        default_stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
        val_stats_path = data_cfg.val.get("pretrained_norm_stats")
        pretrained_norm_stats = val_stats_path or train_stats_path or default_stats_path
        logger.info("Building val dataset with pretrained_norm_stats: %s", pretrained_norm_stats)
        val_ds = instantiate(data_cfg.val, pretrained_norm_stats=pretrained_norm_stats)
    return train_ds, val_ds


def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        return "cuda:0"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank < 0 or local_rank >= device_count:
        return "cuda:0"
    return f"cuda:{local_rank}"


def run_training(cfg: DictConfig):
    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    config_payload = OmegaConf.to_container(cfg, resolve=True)
    rank = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', 0)))
    if rank == 0:
        with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
            OmegaConf.save(config_payload, f)

    model_device = _resolve_train_device()
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    train_ds, val_ds = build_datasets(cfg.data)

    trainer_class = getattr(model, "training_trainer_class", Wan22Trainer)
    trainer = trainer_class(
        cfg=cfg,
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )
    trainer.train()

def run_inference(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)
    inference_cfg = cfg.inference
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(inference_cfg.device))
    checkpoint_path = inference_cfg.get("checkpoint_path")
    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            logger.info("Loading finetuned checkpoint: %s", checkpoint_path)
            model.load_checkpoint(checkpoint_path)
        else:
            logger.warning("Checkpoint not found, skipping load: %s", checkpoint_path)
    model.eval()
    
    def center_crop_resize(img: Image, width: int, height: int) -> Image.Image:
        src_w, src_h = img.size
        scale = max(width / src_w, height / src_h)
        resized = img.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
        rw, rh = resized.size
        left = max((rw - width) // 2, 0)
        top = max((rh - height) // 2, 0)
        return resized.crop((left, top, left + width, top + height))

    input_image = Image.open(str(inference_cfg.input_image_path)).convert("RGB")
    input_image = center_crop_resize(input_image, width=inference_cfg.width, height=inference_cfg.height)
    arr = np.array(input_image, dtype=np.float32)
    x = torch.from_numpy(arr)
    x = x.to(device=model.device, dtype=model.torch_dtype)
    x = x * (2.0 / 255.0) - 1.0
    x = repeat(x, "H W C -> B C H W", B=1)
    output_mp4 = str(inference_cfg.output_mp4)

    infer_kwargs = {
        "prompt": str(inference_cfg.prompt),
        "negative_prompt": str(inference_cfg.negative_prompt),
        "text_cfg_scale": float(inference_cfg.text_cfg_scale),
        "action_cfg_scale": float(inference_cfg.action_cfg_scale),
        "input_image": x,
        "num_frames": int(inference_cfg.num_frames),
        "num_inference_steps": int(inference_cfg.num_inference_steps),
        "sigma_shift": None if inference_cfg.get("sigma_shift") is None else float(inference_cfg.sigma_shift),
        "seed": int(inference_cfg.seed),
        "rand_device": str(inference_cfg.rand_device),
        "tiled": bool(inference_cfg.tiled),
    }

    infer_out = model.infer(**infer_kwargs)
    video = infer_out["video"]
    save_mp4(video, output_mp4, fps=15)
    logger.info("Saved inference video to %s", output_mp4)
    return output_mp4
