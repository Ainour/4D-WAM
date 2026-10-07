"""FastWAM model wrappers for five isolated image/spatial fusion ablations."""

from __future__ import annotations

from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)
from .yrc_image_spatial_fusion_recommendations import (
    depth_to_head_geometry,
    upgrade_mot_with_fusion_recommendation,
)

logger = get_logger(__name__)


class _ImageSpatialFusionRecommendationBase(FastWAMFutureAntiCollapse):
    """Shared lifecycle only; subclasses select exactly one fusion operator."""

    FUSION_KIND = ""

    def to(self, *args, **kwargs):
        """Move the model while keeping the point3d VGGT geometry path in fp32."""
        super().to(*args, **kwargs)
        if self.FUSION_KIND == "point3d":
            # VGGT-Omega's dense head converts its activations to fp32 before
            # LayerNorm.  Letting a whole-model bf16 move convert the matching
            # parameters therefore produces a Float/BFloat16 dtype mismatch.
            vggt_parameter = next(self.vggt.parameters(), None)
            target_device = self.device if vggt_parameter is None else vggt_parameter.device
            self.vggt.to(device=target_device, dtype=torch.float32)
        return self

    def _ensure_point3d_vggt_fp32(self, device: torch.device) -> None:
        """Undo any later framework-level bf16 conversion of frozen VGGT."""
        geometry_modules = (
            self.vggt.aggregator,
            self.vggt.dense_head,
            self.vggt.camera_head,
        )
        representative_parameters = (
            next(module.parameters(), None) for module in geometry_modules
        )
        if any(
            parameter is not None
            and (parameter.device != device or parameter.dtype != torch.float32)
            for parameter in representative_parameters
        ):
            self.vggt.to(device=device, dtype=torch.float32)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        fusion_tokens = int(kwargs.pop("fusion_num_tokens", 8))
        bilinear_rank = int(kwargs.pop("fusion_bilinear_rank", 32))
        deformable_points = int(kwargs.pop("fusion_deformable_points", 4))
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_mot_with_fusion_recommendation(
            model.mot,
            kind=cls.FUSION_KIND,
            fusion_tokens=fusion_tokens,
            bilinear_rank=bilinear_rank,
            deformable_points=deformable_points,
            device=model.device,
            dtype=model.torch_dtype,
        )
        model.fusion_num_tokens = fusion_tokens
        model.fusion_bilinear_rank = bilinear_rank
        model.fusion_deformable_points = deformable_points
        model._fusion_capture_geometry = False
        model._fusion_geometry = None
        if cls.FUSION_KIND == "point3d" and (
            getattr(model.vggt, "dense_head", None) is None
            or getattr(model.vggt, "camera_head", None) is None
        ):
            raise ValueError("point3d fusion requires VGGT-Omega dense_head and camera_head")
        if cls.FUSION_KIND == "point3d":
            model._ensure_point3d_vggt_fp32(model.device)
        logger.info("Enabled isolated image/spatial fusion variant: %s", cls.FUSION_KIND)
        return model

    def _begin_fusion_call(self) -> None:
        self._fusion_capture_geometry = self.FUSION_KIND == "point3d"
        self._fusion_geometry = None
        self.mot.set_point_geometry(None)

    def _end_fusion_call(self) -> None:
        self._fusion_capture_geometry = False
        self._fusion_geometry = None
        self.mot.set_point_geometry(None)

    def _encode_vggt_spatial(self, vggt_images: torch.Tensor, return_attn: bool = False):
        if not self._fusion_capture_geometry:
            return super()._encode_vggt_spatial(vggt_images, return_attn=return_attn)

        # Accelerate/DeepSpeed may apply dtype conversion after model creation,
        # so enforce this at the actual geometry boundary as well as in to().
        self._ensure_point3d_vggt_fp32(vggt_images.device)
        device_type = vggt_images.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            images_f32 = vggt_images.float()
            aggregated, patch_start = self.vggt.aggregator(images_f32)
            aggregated_f32 = [
                token.float() if isinstance(token, torch.Tensor) else token
                for token in aggregated
            ]
            spatial_raw = aggregated_f32[-1][:, 0, patch_start:, :]
            depth, confidence = self.vggt.dense_head(
                aggregated_f32,
                images=images_f32,
                patch_token_start=patch_start,
            )
            pose_encoding = self.vggt.camera_head(
                aggregated_f32,
                patch_token_start=patch_start,
            )
        self._fusion_geometry = depth_to_head_geometry(
            depth, confidence, fov_hw=pose_encoding[:, 0, 7:9]
        ).detach()
        self._fusion_capture_geometry = False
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
        self.mot.set_fusion_layout(
            video_len=video_seq_len,
            spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len,
            action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        self.mot.set_point_geometry(self._fusion_geometry)
        return mask

    def training_loss(self, sample, tiled: bool = False):
        self._begin_fusion_call()
        try:
            total, metrics = super().training_loss(sample, tiled=tiled)
            diagnostics = getattr(self.mot, "_ifr_last_metrics", None)
            if diagnostics:
                metrics = dict(metrics)
                metrics.update({k: float(v.cpu()) for k, v in diagnostics.items()})
            return total, metrics
        finally:
            self._end_fusion_call()

    @torch.no_grad()
    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        self._begin_fusion_call()
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self._end_fusion_call()

    @torch.no_grad()
    def infer_joint(self, *args, **kwargs) -> dict[str, Any]:
        self._begin_fusion_call()
        try:
            return super().infer_joint(*args, **kwargs)
        finally:
            self._end_fusion_call()

    def load_checkpoint(self, path, optimizer=None):
        """Exact same-variant restore; safe no-op warm start from legacy MoT."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        prefix = "fusion_recommendation."
        has_fusion = any(key.startswith(prefix) for key in payload["mot"])
        self.mot.load_state_dict(payload["mot"], strict=has_fusion)
        if not has_fusion:
            logger.warning("Legacy checkpoint has no %s weights; zero residual preserves its behavior.", self.FUSION_KIND)
        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=True)
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)
        if optimizer is not None and "optimizer" in payload:
            if has_fusion:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning("Skipping legacy optimizer state because the fusion variant adds parameters.")
        return payload


class FastWAMFusionTokens(_ImageSpatialFusionRecommendationBase):
    FUSION_KIND = "fusion_tokens"


class FastWAMBilinearFusion(_ImageSpatialFusionRecommendationBase):
    FUSION_KIND = "bilinear"


class FastWAMBidirectionalCoattention(_ImageSpatialFusionRecommendationBase):
    FUSION_KIND = "bidirectional_coattention"


class FastWAMMultiScaleDeformableFusion(_ImageSpatialFusionRecommendationBase):
    FUSION_KIND = "multiscale_deformable"


class FastWAMPointAligned3DFusion(_ImageSpatialFusionRecommendationBase):
    FUSION_KIND = "point3d"
