"""Video/action FastWAM that directly reads raw Omega with video attention.

This deliberately has no spatial expert, no Perceiver, no spatial diffusion
scheduler, and no spatial-future target.  Frozen Omega is a value memory only;
the existing action-to-head-video attention decides which positions to read.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .fastwam import FastWAM as BaseFastWAM
from .yrc_mot import MoT
from .yrc_vggt_loader import load_vggt
from .yrc_video_guided_raw_omega import upgrade_mot_to_video_guided_raw_omega

logger = get_logger(__name__)


class FastWAMVideoGuidedRawOmegaDirect(BaseFastWAM):
    """Raw Omega value sidecar on the ordinary video/action FastWAM."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        vggt_pretrained_path = kwargs.pop("vggt_pretrained_path", None)
        vggt_type = str(kwargs.pop("vggt_type", "auto"))
        omega_dim = int(kwargs.pop("vgro_omega_dim", 2048))
        omega_grid_hw = tuple(kwargs.pop("vgro_omega_grid_hw", (24, 32)))
        video_grid_hw = tuple(kwargs.pop("vgro_video_grid_hw", (12, 10)))
        head_grid_hw = tuple(kwargs.pop("vgro_head_grid_hw", (8, 10)))
        active_layers = tuple(kwargs.pop("vgro_layers", (6, 7, 8, 11, 12)))
        detach_video_attention = bool(kwargs.pop("vgro_detach_video_attention", True))
        detach_routing_mass = bool(kwargs.pop("vgro_detach_routing_mass", True))
        gate_init = float(kwargs.pop("vgro_gate_init", 0.0))

        # Runtime's generic variant factory also supplies spatial-only fields.
        allowed = set(
            inspect.signature(BaseFastWAM.from_wan22_pretrained).parameters
        ) - {"cls"}
        base_kwargs = {key: value for key, value in kwargs.items() if key in allowed}
        model = super().from_wan22_pretrained(**base_kwargs)

        model.vggt = load_vggt(vggt_pretrained_path, vggt_type=vggt_type)
        model.vggt.eval().to(device=model.device, dtype=model.torch_dtype)
        model.mot = MoT(
            mixtures={"video": model.video_expert, "action": model.action_expert},
            mot_checkpoint_mixed_attn=bool(
                base_kwargs.get("mot_checkpoint_mixed_attn", True)
            ),
        ).to(device=model.device, dtype=model.torch_dtype)
        model.dit = model.mot
        upgrade_mot_to_video_guided_raw_omega(
            model.mot,
            omega_dim=omega_dim,
            omega_grid_hw=omega_grid_hw,
            video_grid_hw=video_grid_hw,
            head_grid_hw=head_grid_hw,
            active_layers=active_layers,
            preserve_spatial_mass=False,
            detach_video_attention=detach_video_attention,
            detach_routing_mass=detach_routing_mass,
            gate_init=gate_init,
            device=model.device,
            dtype=model.torch_dtype,
        )
        model._vgro_capture_depth = 0
        return model

    @torch.no_grad()
    def _encode_raw_omega(self, vggt_images: torch.Tensor) -> torch.Tensor:
        if vggt_images.ndim == 4:
            vggt_images = vggt_images.unsqueeze(0)
        if vggt_images.ndim != 5:
            raise ValueError(
                "`vggt_image_is_pad` must be [B,S,3,H,W] or [S,3,H,W], "
                f"got {tuple(vggt_images.shape)}."
            )
        images = vggt_images[:, 0:1].to(
            device=self.device, dtype=self.torch_dtype
        ).contiguous()
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(images)
        return aggregated_tokens_list[-1][:, 0, ps_idx:, :].detach()

    def _begin_vgro(self, vggt_images: torch.Tensor | None) -> None:
        self._vgro_capture_depth += 1
        if vggt_images is not None:
            self.mot.set_raw_omega(self._encode_raw_omega(vggt_images))
        elif getattr(self.mot, "_vgro_raw_omega", None) is None:
            raise ValueError("`vggt_image_is_pad` is required for direct raw-Omega inference.")

    def _end_vgro(self) -> None:
        self._vgro_capture_depth -= 1
        if self._vgro_capture_depth <= 0:
            self._vgro_capture_depth = 0
            self.mot.clear_raw_omega()

    def training_loss(self, sample, tiled: bool = False):
        if "vggt_image_is_pad" not in sample:
            raise ValueError("Training sample is missing `vggt_image_is_pad`.")
        self._begin_vgro(sample["vggt_image_is_pad"])
        try:
            loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
            metrics = getattr(self.mot, "_vgro_last_metrics", None)
            if metrics:
                loss_dict = dict(loss_dict)
                loss_dict.update(metrics)
            return loss_total, loss_dict
        finally:
            self._end_vgro()

    @torch.no_grad()
    def infer_action(
        self, *args, vggt_image_is_pad: torch.Tensor | None = None, **kwargs
    ) -> dict[str, Any]:
        # Future-family deployment passes these optional diagnostics universally.
        kwargs.pop("deformable_attn_image", None)
        kwargs.pop("deformable_attn_image_source", None)
        self._begin_vgro(vggt_image_is_pad)
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self._end_vgro()

    @torch.no_grad()
    def infer_joint(
        self, *args, vggt_image_is_pad: torch.Tensor | None = None, **kwargs
    ) -> dict[str, Any]:
        self._begin_vgro(vggt_image_is_pad)
        try:
            return super().infer_joint(*args, **kwargs)
        finally:
            self._end_vgro()

    def load_checkpoint(self, path, optimizer=None):
        """Warm-start from video/action or future checkpoints without spatial state."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        has_vgro = any(
            key.startswith("video_guided_raw_omega.") for key in payload["mot"]
        )
        self.mot.load_state_dict(payload["mot"], strict=has_vgro)
        if not has_vgro:
            logger.warning(
                "Legacy checkpoint loaded without spatial modules; zero gate keeps the direct sidecar exact."
            )
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(
                payload["proprio_encoder"], strict=True
            )
            self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)
        if optimizer is not None and "optimizer" in payload:
            if has_vgro:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning("Skipping legacy optimizer state because this variant adds parameters.")
        return payload
