"""Uncompressed current-frame Omega in native, decoupled three-expert MoT.

Video reads video; spatial reads spatial; action reads current video, spatial
and action through the ordinary joint softmax. There is no video-guided
readout, V/S exchange, spatial-future stream, pooling or learned Perceiver.
The historical current-spatial cosine reconstruction loss is retained.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import torch

from fastwam.utils.logging_config import get_logger
from .yrc_fastwam_vggt_mot_dit_perceiver import FastWAM as CurrentMoT
from .yrc_spatial_local_tokenizers import SpatialRawOmegaTokenizer, _grid_hw

logger = get_logger(__name__)


class FastWAMRawOmegaCurrent(CurrentMoT):
    """Current-only raw Omega, with native A->S and no V<->S attention edges."""

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        spatial_raw_input_hw: Sequence[int] = (24, 32),
        spatial_raw_use_norm: bool = False,
        **kwargs: Any,
    ) -> "FastWAMRawOmegaCurrent":
        grid = _grid_hw(spatial_raw_input_hw, name="spatial_raw_input_hw")
        if kwargs.get("spatial_perceiver_pretrained_path"):
            raise ValueError("Raw-current MoT has no learned Perceiver to initialize.")
        if any(key.startswith("vgro_") for key in kwargs):
            raise ValueError("Raw-current MoT does not accept video-guided readout options.")
        # Generic runtime passes future-only fields too. Only forward the
        # explicit current-family constructor arguments; no future is created.
        allowed = set(inspect.signature(CurrentMoT.from_wan22_pretrained).parameters) - {"cls"}
        base_kwargs = {key: value for key, value in kwargs.items() if key in allowed}
        base_kwargs.update(spatial_perceiver_num_latents=1, spatial_perceiver_depth=1)
        model = super().from_wan22_pretrained(**base_kwargs)
        model.spatial_perceiver = SpatialRawOmegaTokenizer(
            dim=int(model.spatial_expert.hidden_dim),
            input_grid_hw=grid,
            use_norm=bool(spatial_raw_use_norm),
        ).to(device=model.device, dtype=model.torch_dtype)
        model.spatial_raw_input_hw = grid
        model.spatial_raw_use_norm = bool(spatial_raw_use_norm)
        model.vggt.eval().requires_grad_(False)
        logger.info(
            "Raw-current MoT: %s patches, norm=%s; native A->V/A->S; "
            "no V<->S, no spatial future, current cosine loss weight=1.",
            grid, model.spatial_raw_use_norm,
        )
        return model

    @torch.no_grad()
    def _build_mot_attention_mask_decouple(
        self,
        video_seq_len: int,
        action_seq_len: int,
        spatial_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Validate raw-grid length, then use the native current-only mask."""
        if spatial_seq_len != self.spatial_perceiver.num_latents:
            raise ValueError("Spatial sequence must contain every current Omega patch.")
        return super()._build_mot_attention_mask_decouple(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            spatial_seq_len=spatial_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

    def _current_images(self, images: torch.Tensor | None, *, training: bool) -> torch.Tensor:
        """Normalize input rank and select current only; never encode last frame."""
        if images is None:
            raise ValueError("Raw-current MoT requires vggt_image_is_pad.")
        if training:
            if images.ndim != 5:
                raise ValueError("Training VGGT images must have shape [B,S,3,H,W].")
        else:
            if images.ndim == 3:
                images = images.unsqueeze(0).unsqueeze(0)
            elif images.ndim == 4:
                images = images.unsqueeze(0)
            if images.ndim != 5 or images.shape[0] != 1:
                raise ValueError("Inference VGGT images must be [S,3,H,W] or [1,S,3,H,W].")
        if images.shape[1] < 1 or images.shape[2] != 3:
            raise ValueError("VGGT input needs at least one RGB frame.")
        current = images[:, :1].to(device=self.device, dtype=self.torch_dtype).contiguous()
        # Current-family inference expects [S,3,H,W]; training expects [B,S,3,H,W].
        return current if training else current[0]

    def training_loss(self, sample: dict[str, Any], tiled: bool = False) -> tuple:
        sample = dict(sample)
        sample["vggt_image_is_pad"] = self._current_images(
            sample.get("vggt_image_is_pad"), training=True
        )
        return super().training_loss(sample, tiled=tiled)

    @torch.no_grad()
    def infer_action(
        self, *args: Any, vggt_image_is_pad: torch.Tensor | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        images = self._current_images(vggt_image_is_pad, training=False)
        return super().infer_action(*args, vggt_image_is_pad=images, **kwargs)

    @torch.no_grad()
    def infer_joint(
        self, *args: Any, vggt_image_is_pad: torch.Tensor | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        images = self._current_images(vggt_image_is_pad, training=False)
        compare_action = bool(kwargs.pop("test_action_with_infer_action", False))
        if compare_action:
            bound = inspect.signature(CurrentMoT.infer_joint).bind(
                self, *args, vggt_image_is_pad=images, **kwargs
            ).arguments
            if bound.get("seed") is None:
                raise ValueError("Joint/cached comparison requires a fixed seed.")
            accepted = set(inspect.signature(CurrentMoT.infer_action).parameters) - {"self"}
            cached = self.infer_action(**{k: v for k, v in bound.items() if k in accepted})
        output = super().infer_joint(*args, vggt_image_is_pad=images, **kwargs)
        if compare_action and not torch.allclose(output["action"], cached["action"], atol=1e-2, rtol=1e-2):
            logger.warning("Raw-current joint/cached action difference: %s", (output["action"] - cached["action"]).abs().max().item())
        return output

    def _variant_metadata(self) -> dict[str, Any]:
        return {
            "kind": "raw_omega_current_native_mot",
            "grid_hw": tuple(self.spatial_raw_input_hw),
            "use_norm": self.spatial_raw_use_norm,
            "spatial_future": False,
            "video_spatial_attention": False,
        }

    def save_checkpoint(self, path: str, optimizer: Any = None, step: int | None = None) -> None:
        payload = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "raw_current_meta": self._variant_metadata(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path: str, optimizer: Any = None) -> dict[str, Any]:
        """Strict same-variant restore; reject ambiguous legacy/guided checkpoints."""
        payload = torch.load(path, map_location=self.device)
        if payload.get("raw_current_meta") != self._variant_metadata():
            raise ValueError("Expected a matching raw_omega_current checkpoint, not guided/future/legacy weights.")
        self.mot.load_state_dict(payload["mot"], strict=True)
        self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload


def create_raw_omega_current(**kwargs: Any) -> Any:
    """Independent Hydra entrypoint; no changes to old runtime factories."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_raw_omega_current",
        class_name="FastWAMRawOmegaCurrent", **kwargs,
    )
