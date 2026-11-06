"""Future/Perceiver baseline plus video-guided access to raw Omega values."""

from __future__ import annotations

from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti as _FutureAntiImplementation,
)
from .yrc_video_guided_raw_omega import upgrade_mot_to_video_guided_raw_omega

logger = get_logger(__name__)


class FastWAMFutureVideoGuidedRawOmegaSidecar(FastWAMFutureAntiCollapse):
    """Keep spatial-current/future prediction and add a raw-Omega value sidecar."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        future_diversity_weight = float(
            kwargs.pop("loss_lambda_spatial_future_diversity", 0.0)
        )
        future_variance_weight = float(
            kwargs.pop("loss_lambda_spatial_future_variance", 0.0)
        )
        future_variance_target = float(
            kwargs.pop("spatial_future_variance_target", 1.0)
        )
        omega_grid_hw = tuple(kwargs.pop("vgro_omega_grid_hw", (24, 32)))
        video_grid_hw = tuple(kwargs.pop("vgro_video_grid_hw", (12, 10)))
        head_grid_hw = tuple(kwargs.pop("vgro_head_grid_hw", (8, 10)))
        active_layers = tuple(kwargs.pop("vgro_layers", (6, 7, 8, 11, 12)))
        detach_video_attention = bool(kwargs.pop("vgro_detach_video_attention", True))
        detach_routing_mass = bool(kwargs.pop("vgro_detach_routing_mass", True))
        gate_init = float(kwargs.pop("vgro_gate_init", 0.0))

        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        omega_dim = int(getattr(model.spatial_perceiver, "dim", 2048))
        upgrade_mot_to_video_guided_raw_omega(
            model.mot,
            omega_dim=omega_dim,
            omega_grid_hw=omega_grid_hw,
            video_grid_hw=video_grid_hw,
            head_grid_hw=head_grid_hw,
            active_layers=active_layers,
            preserve_spatial_mass=True,
            detach_video_attention=detach_video_attention,
            detach_routing_mass=detach_routing_mass,
            gate_init=gate_init,
            device=model.device,
            dtype=model.torch_dtype,
        )
        model._set_spatial_future_anti_config(
            diversity_weight=future_diversity_weight,
            variance_weight=future_variance_weight,
            variance_target=future_variance_target,
        )
        model._vgro_capture_current = False
        model._vgro_capture_depth = 0
        logger.info(
            "%s: future_diversity_λ=%.4f future_variance_λ=%.4f "
            "future_variance_target=%.4f",
            cls.__name__,
            model.loss_lambda_spatial_future_diversity,
            model.loss_lambda_spatial_future_variance,
            model.spatial_future_variance_target,
        )
        return model

    # Reuse the already-tested future anti-collapse objective while retaining
    # the learned Perceiver (the source variant itself uses GridPool).
    _set_spatial_future_anti_config = (
        _FutureAntiImplementation._set_spatial_future_anti_config
    )
    reconstruct_clean_spatial_future = staticmethod(
        _FutureAntiImplementation.reconstruct_clean_spatial_future
    )
    _spatial_future_anti_loss = _FutureAntiImplementation._spatial_future_anti_loss

    def _begin_vgro_capture(self) -> None:
        self._vgro_capture_depth += 1
        self._vgro_capture_current = True
        if self._vgro_capture_depth == 1:
            self.mot.clear_raw_omega()

    def _end_vgro_capture(self) -> None:
        self._vgro_capture_depth -= 1
        if self._vgro_capture_depth <= 0:
            self._vgro_capture_depth = 0
            self._vgro_capture_current = False
            self.mot.clear_raw_omega()

    def _encode_vggt_spatial(
        self, vggt_images: torch.Tensor, return_attn: bool = False
    ):
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        if self._vgro_capture_current:
            # VGGT is frozen; only the new Omega value projection is trainable.
            self.mot.set_raw_omega(spatial_raw.detach())
            self._vgro_capture_current = False
        if return_attn:
            latents, l2p = self.spatial_perceiver(spatial_raw, return_attn=True)
            return latents.to(dtype=self.torch_dtype), l2p, int(spatial_raw.shape[1])
        return self.spatial_perceiver(spatial_raw).to(dtype=self.torch_dtype)

    def training_loss(self, sample, tiled: bool = False):
        self._begin_vgro_capture()
        try:
            loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
            metrics = getattr(self.mot, "_vgro_last_metrics", None)
            if metrics:
                loss_dict = dict(loss_dict)
                loss_dict.update(metrics)
            return loss_total, loss_dict
        finally:
            self._end_vgro_capture()

    @torch.no_grad()
    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        self._begin_vgro_capture()
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self._end_vgro_capture()

    @torch.no_grad()
    def infer_joint(self, *args, **kwargs) -> dict[str, Any]:
        self._begin_vgro_capture()
        try:
            return super().infer_joint(*args, **kwargs)
        finally:
            self._end_vgro_capture()

    def load_checkpoint(self, path, optimizer=None):
        """Load this variant strictly; permit exact-no-op legacy warm starts."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        has_vgro = any(
            key.startswith("video_guided_raw_omega.") for key in payload["mot"]
        )
        self.mot.load_state_dict(payload["mot"], strict=has_vgro)
        if not has_vgro:
            logger.warning(
                "Checkpoint has no video-guided raw-Omega weights; zero gate keeps the warm start exact."
            )

        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(
                payload["spatial_perceiver"], strict=True
            )
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no spatial_perceiver weights; keeping initialization.")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(
                    payload["proprio_encoder"], strict=True
                )
                self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)
            else:
                logger.warning("Checkpoint has no proprio_encoder weights; keeping initialization.")
        if optimizer is not None and "optimizer" in payload:
            if has_vgro:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning("Skipping legacy optimizer state because this variant adds parameters.")
        return payload
