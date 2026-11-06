"""Five standalone image/spatial complementarity variants (no hybrids)."""

from __future__ import annotations

import os
from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)
from .yrc_image_spatial_experiments import (
    CrossModalPredictionObjective,
    RawOmegaRelationEncoder,
    upgrade_common_private,
    upgrade_disagreement_refinement,
    upgrade_prediction_level,
)

logger = get_logger(__name__)


class _IsolatedImageSpatialBase(FastWAMFutureAntiCollapse):
    """Checkpoint compatibility shared only by the five new variants."""

    experiment_state_prefixes: tuple[str, ...] = ()

    def load_checkpoint(self, path, optimizer=None):
        # Diagnostic evaluation can coexist with other GPU jobs by staging the
        # checkpoint on CPU instead of allocating a second full GPU copy while
        # the model is already resident. The default remains unchanged.
        map_location = (
            "cpu"
            if os.environ.get("FASTWAM_CHECKPOINT_LOAD_CPU", "0") == "1"
            else self.device
        )
        payload = torch.load(path, map_location=map_location)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        has_experiment = any(
            key.startswith(self.experiment_state_prefixes) for key in payload["mot"]
        )
        self.mot.load_state_dict(payload["mot"], strict=has_experiment)
        if not has_experiment:
            logger.warning(
                "%s warm-started from a legacy checkpoint; "
                "new modules keep their safe initialization.",
                self.__class__.__name__,
            )
        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(
                payload["spatial_perceiver"], strict=True
            )
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no spatial_perceiver weights.")
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)
        if optimizer is not None and "optimizer" in payload:
            if has_experiment:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning(
                    "Skipping legacy optimizer state because this variant adds parameters."
                )
        return payload


class _ActionLayoutVariant(_IsolatedImageSpatialBase):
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
        self.mot.set_image_spatial_layout(
            video_len=video_seq_len,
            spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len,
            action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        return mask


class FastWAMPredictionLevelFusion(_ActionLayoutVariant):
    """#1: Fuse video/spatial experts at the predicted-action level."""

    experiment_state_prefixes = ("mixtures.action.prediction_fusion.",)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        hidden = int(kwargs.pop("prediction_fusion_hidden", 256))
        model = super().from_wan22_pretrained(**kwargs)
        upgrade_prediction_level(
            model.mot, expert_hidden=hidden, device=model.device, dtype=model.torch_dtype
        )
        return model

    def training_loss(self, sample, tiled: bool = False):
        loss, metrics = super().training_loss(sample, tiled=tiled)
        extra = getattr(self.action_expert, "_prediction_last_metrics", None)
        if extra:
            metrics = dict(metrics)
            metrics.update(extra)
        return loss, metrics


class FastWAMCommonPrivate(_ActionLayoutVariant):
    """#2: Common/video-private/spatial-private action readouts."""

    experiment_state_prefixes = ("image_spatial_layers.",)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        lambda_decorrelation = float(kwargs.pop("common_private_lambda_decorrelation", 0.01))
        model = super().from_wan22_pretrained(**kwargs)
        upgrade_common_private(model.mot, device=model.device, dtype=model.torch_dtype)
        model.common_private_lambda_decorrelation = lambda_decorrelation
        return model

    def training_loss(self, sample, tiled: bool = False):
        loss, metrics = super().training_loss(sample, tiled=tiled)
        aux = getattr(self.mot, "_image_spatial_aux_loss", None)
        if aux is not None:
            weighted = self.common_private_lambda_decorrelation * aux
            loss = loss + weighted
            metrics = dict(metrics)
            metrics["loss_common_private_decorrelation"] = float(weighted.detach().item())
            metrics.update(getattr(self.mot, "_image_spatial_metrics", {}))
        return loss, metrics


class FastWAMDisagreementRefinement(_ActionLayoutVariant):
    """#3: Symmetric cross-modal refinement only when readouts disagree."""

    experiment_state_prefixes = ("image_spatial_layers.",)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        model = super().from_wan22_pretrained(**kwargs)
        upgrade_disagreement_refinement(
            model.mot, device=model.device, dtype=model.torch_dtype
        )
        return model

    def training_loss(self, sample, tiled: bool = False):
        loss, metrics = super().training_loss(sample, tiled=tiled)
        extra = getattr(self.mot, "_image_spatial_metrics", None)
        if extra:
            metrics = dict(metrics)
            metrics.update(extra)
        return loss, metrics


class FastWAMSpatialRelations(_IsolatedImageSpatialBase):
    """#5: Enrich raw Omega patches with local 2-D relation features."""

    experiment_state_prefixes = ("raw_relation_encoder.",)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        grid_hw = tuple(kwargs.pop("spatial_relation_grid_hw", (24, 32)))
        hidden = int(kwargs.pop("spatial_relation_hidden", 256))
        model = super().from_wan22_pretrained(**kwargs)
        dim = int(getattr(model.spatial_perceiver, "dim", 2048))
        model.mot.raw_relation_encoder = RawOmegaRelationEncoder(
            dim=dim, grid_hw=grid_hw, hidden_dim=hidden
        ).to(device=model.device, dtype=model.torch_dtype)
        model._relation_last_rms = None
        model._relation_expect_curr = False
        return model

    def _encode_vggt_spatial(self, vggt_images: torch.Tensor, return_attn: bool = False):
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        raw, relation_rms = self.mot.raw_relation_encoder(raw)
        if self._relation_expect_curr or self._relation_last_rms is None:
            self._relation_last_rms = relation_rms
            self._relation_expect_curr = False
        if return_attn:
            latents, l2p = self.spatial_perceiver(raw, return_attn=True)
            return latents.to(dtype=self.torch_dtype), l2p, int(raw.shape[1])
        return self.spatial_perceiver(raw).to(dtype=self.torch_dtype)

    def training_loss(self, sample, tiled: bool = False):
        self._relation_expect_curr = True
        self._relation_last_rms = None
        loss, metrics = super().training_loss(sample, tiled=tiled)
        if self._relation_last_rms is not None:
            metrics = dict(metrics)
            metrics["metric_spatial_relation_rms"] = float(
                self._relation_last_rms.detach().item()
            )
        return loss, metrics


class FastWAMCrossModalPrediction(_IsolatedImageSpatialBase):
    """#8: Bidirectional video/spatial prediction as a train-only objective."""

    experiment_state_prefixes = ("cross_modal_predictor.",)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        shared_dim = int(kwargs.pop("cross_prediction_shared_dim", 256))
        loss_weight = float(kwargs.pop("cross_prediction_loss_weight", 0.05))
        variance_target = float(kwargs.pop("cross_prediction_variance_target", 0.5))
        model = super().from_wan22_pretrained(**kwargs)
        video_dim = int(getattr(model.video_expert, "hidden_dim", 3072))
        spatial_dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
        model.mot.cross_modal_predictor = CrossModalPredictionObjective(
            video_dim=video_dim,
            spatial_dim=spatial_dim,
            shared_dim=shared_dim,
            variance_target=variance_target,
        ).to(device=model.device, dtype=model.torch_dtype)
        model.cross_prediction_loss_weight = loss_weight
        model._cross_prediction_loss = None
        model._cross_prediction_metrics = {}
        return model

    def _fuse_geometry_streams(
        self,
        video_tokens: torch.Tensor,
        spatial_curr: torch.Tensor,
        tokens_per_frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss, parts = self.mot.cross_modal_predictor(
            video_tokens, spatial_curr, tokens_per_frame
        )
        self._cross_prediction_loss = loss
        self._cross_prediction_metrics = parts
        return video_tokens, spatial_curr

    def training_loss(self, sample, tiled: bool = False):
        self._cross_prediction_loss = None
        loss, metrics = super().training_loss(sample, tiled=tiled)
        if self._cross_prediction_loss is not None:
            weighted = self.cross_prediction_loss_weight * self._cross_prediction_loss
            loss = loss + weighted
            metrics = dict(metrics)
            metrics["loss_cross_modal_prediction"] = float(weighted.detach().item())
            for name, value in self._cross_prediction_metrics.items():
                metrics[f"metric_{name}"] = float(value.detach().item())
        return loss, metrics

    @torch.no_grad()
    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        # The auxiliary predictor is intentionally absent from the inference path.
        return super().infer_action(*args, **kwargs)
