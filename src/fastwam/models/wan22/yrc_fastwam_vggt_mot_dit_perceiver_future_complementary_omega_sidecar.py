"""Future AntiCollapse with an exact-warm-start raw-Omega sidecar."""

from __future__ import annotations

from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_complementary_omega_sidecar import (
    BRANCH_NAMES,
    upgrade_mot_to_complementary_omega_sidecar,
)
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)

logger = get_logger(__name__)


class FastWAMFutureComplementaryOmegaSidecar(FastWAMFutureAntiCollapse):
    """Keep the legacy Perceiver/MoT path and add raw Omega as a sidecar."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        omega_input_hw = tuple(kwargs.pop("sidecar_omega_input_hw", (24, 32)))
        omega_coarse_hw = tuple(kwargs.pop("sidecar_omega_coarse_hw", (8, 10)))
        video_grid_hw = tuple(kwargs.pop("sidecar_video_grid_hw", (12, 10)))
        video_head_rows = int(kwargs.pop("sidecar_video_head_rows", 8))
        video_wrist_split_col = int(kwargs.pop("sidecar_video_wrist_split_col", 5))
        dropout_p = float(kwargs.pop("sidecar_modality_dropout", 0.1))
        enabled_branches = (
            bool(kwargs.pop("sidecar_enable_video_head", True)),
            bool(kwargs.pop("sidecar_enable_video_left", True)),
            bool(kwargs.pop("sidecar_enable_video_right", True)),
            bool(kwargs.pop("sidecar_enable_omega", True)),
            bool(kwargs.pop("sidecar_enable_common", True)),
        )

        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        omega_dim = int(getattr(model.spatial_perceiver, "dim", 2048))
        upgrade_mot_to_complementary_omega_sidecar(
            model.mot,
            omega_dim=omega_dim,
            omega_input_hw=omega_input_hw,
            omega_coarse_hw=omega_coarse_hw,
            video_grid_hw=video_grid_hw,
            video_head_rows=video_head_rows,
            video_wrist_split_col=video_wrist_split_col,
            dropout_p=dropout_p,
            enabled_branches=enabled_branches,
            device=model.device,
            dtype=model.torch_dtype,
        )
        model.sidecar_omega_input_hw = omega_input_hw
        model.sidecar_omega_coarse_hw = omega_coarse_hw
        model.sidecar_video_grid_hw = video_grid_hw
        model.sidecar_video_head_rows = video_head_rows
        model.sidecar_video_wrist_split_col = video_wrist_split_col
        model.sidecar_modality_dropout = dropout_p
        model.sidecar_enabled_branches = dict(zip(BRANCH_NAMES, enabled_branches))
        model._sidecar_expect_curr = False
        model._sidecar_raw_curr = None
        logger.info(
            "%s: Omega %sx%s -> %sx%s; video=%sx%s head_rows=%d wrist_split=%d; "
            "dropout=%.3f branches=%s",
            cls.__name__,
            *omega_input_hw,
            *omega_coarse_hw,
            *video_grid_hw,
            video_head_rows,
            video_wrist_split_col,
            dropout_p,
            model.sidecar_enabled_branches,
        )
        return model

    def _begin_sidecar_capture(self) -> None:
        self._sidecar_expect_curr = True
        self._sidecar_raw_curr = None
        self.mot.clear_raw_omega_sidecar()

    def _end_sidecar_capture(self) -> None:
        self._sidecar_expect_curr = False
        self._sidecar_raw_curr = None
        self.mot.clear_raw_omega_sidecar()

    def _encode_vggt_spatial(
        self, vggt_images: torch.Tensor, return_attn: bool = False
    ):
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        if self._sidecar_expect_curr:
            # VGGT is frozen. Detaching avoids retaining its graph while still
            # allowing gradients into all sidecar projections.
            self._sidecar_raw_curr = spatial_raw.detach()
            self._sidecar_expect_curr = False
        if return_attn:
            latents, l2p = self.spatial_perceiver(spatial_raw, return_attn=True)
            return latents.to(dtype=self.torch_dtype), l2p, int(spatial_raw.shape[1])
        return self.spatial_perceiver(spatial_raw).to(dtype=self.torch_dtype)

    def build_attention_mask(
        self,
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = super().build_attention_mask(
            video_seq_len=video_seq_len,
            spatial_curr_seq_len=spatial_curr_seq_len,
            spatial_future_seq_len=spatial_future_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        self.mot.set_complementary_sidecar_layout(
            video_len=video_seq_len,
            spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len,
            action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        if self._sidecar_raw_curr is not None:
            self.mot.set_raw_omega_sidecar(self._sidecar_raw_curr)
        return mask

    def training_loss(self, sample, tiled: bool = False):
        self._begin_sidecar_capture()
        try:
            loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
            metrics = getattr(self.mot, "_cos_last_metrics", None)
            if metrics:
                loss_dict = dict(loss_dict)
                loss_dict.update(metrics)
            return loss_total, loss_dict
        finally:
            self._end_sidecar_capture()

    @torch.no_grad()
    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        self._begin_sidecar_capture()
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self._end_sidecar_capture()

    @torch.no_grad()
    def infer_joint(self, *args, **kwargs) -> dict[str, Any]:
        self._begin_sidecar_capture()
        try:
            return super().infer_joint(*args, **kwargs)
        finally:
            self._end_sidecar_capture()

    def load_checkpoint(self, path, optimizer=None):
        """Load sidecar checkpoints exactly and legacy checkpoints as warm starts."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        has_sidecar = any(
            key.startswith("complementary_sidecar.") for key in payload["mot"]
        )
        self.mot.load_state_dict(payload["mot"], strict=has_sidecar)
        if not has_sidecar:
            logger.warning(
                "Checkpoint has no complementary-sidecar weights; the zero-init sidecar is an exact no-op."
            )

        if "spatial_perceiver" in payload:
            try:
                self.spatial_perceiver.load_state_dict(
                    payload["spatial_perceiver"], strict=True
                )
            except RuntimeError as exc:
                raise ValueError(
                    "The sidecar variant keeps the standard Perceiver. Warm-start from a compatible "
                    "future/anticollapse checkpoint, not the raw-grid replacement V1 checkpoint."
                ) from exc
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no spatial_perceiver weights; keeping current parameters.")

        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
                self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)
            else:
                logger.warning("Checkpoint has no proprio_encoder weights; keeping current parameters.")
        if optimizer is not None and "optimizer" in payload:
            if has_sidecar:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning(
                    "Skipping legacy optimizer state because the sidecar adds new parameters."
                )
        return payload
