"""Isolated future model with complementary video and raw-Omega readouts."""

from __future__ import annotations

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_complementary_omega import (
    SpatialGridPoolResampler,
    upgrade_mot_to_complementary_omega,
)
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)

logger = get_logger(__name__)


class FastWAMFutureComplementaryOmega(FastWAMFutureAntiCollapse):
    """Raw 2-D Omega grid + independent gated A->V and A->Omega readouts."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        input_hw = tuple(kwargs.pop("complementary_omega_input_hw", (24, 32)))
        output_hw = tuple(kwargs.pop("complementary_omega_output_hw", (8, 10)))
        dropout_p = float(kwargs.pop("complementary_modality_dropout", 0.1))
        # A Perceiver checkpoint is intentionally not consumed by the raw-grid
        # resampler.  Reject it rather than silently loading then discarding it.
        if kwargs.get("spatial_perceiver_pretrained_path"):
            raise ValueError(
                "ComplementaryOmega uses raw 2-D pooling and cannot load "
                "spatial_perceiver_pretrained_path. Warm-start the full model checkpoint instead."
            )
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
        model.spatial_perceiver = SpatialGridPoolResampler(
            dim=dim,
            input_grid_hw=input_hw,
            output_grid_hw=output_hw,
        ).to(device=model.device, dtype=model.torch_dtype)
        upgrade_mot_to_complementary_omega(
            model.mot,
            dropout_p=dropout_p,
            device=model.device,
            dtype=model.torch_dtype,
        )
        model.complementary_omega_input_hw = input_hw
        model.complementary_omega_output_hw = output_hw
        model.complementary_modality_dropout = dropout_p
        logger.info(
            "FastWAMFutureComplementaryOmega: raw grid %sx%s -> %sx%s, modality dropout=%.3f",
            *input_hw,
            *output_hw,
            dropout_p,
        )
        return model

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
        self.mot.set_complementary_layout(
            video_len=video_seq_len,
            spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len,
            action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        return mask

    def training_loss(self, sample, tiled: bool = False):
        loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
        metrics = getattr(self.mot, "_co_last_metrics", None)
        if metrics:
            loss_dict = dict(loss_dict)
            loss_dict.update(metrics)
        return loss_total, loss_dict

    def load_checkpoint(self, path, optimizer=None):
        """Load new checkpoints exactly; allow explicit warm-start from old ones."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        has_complementary_weights = any(
            key.startswith("complementary_fusion.") for key in payload["mot"]
        )
        _missing, _unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
        if not has_complementary_weights:
            logger.warning(
                "Checkpoint has no complementary-fusion weights; using zero-init warm start."
            )

        state = payload.get("spatial_perceiver")
        if state is not None:
            expected = self.spatial_perceiver.state_dict()
            compatible = set(state) == set(expected) and all(
                tuple(state[key].shape) == tuple(expected[key].shape) for key in expected
            )
            if compatible:
                self.spatial_perceiver.load_state_dict(state, strict=True)
            else:
                logger.warning(
                    "Ignoring incompatible legacy Perceiver weights; raw-grid pooling has no latent queries."
                )
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            if has_complementary_weights:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning(
                    "Skipping legacy optimizer state because the complementary model has new parameters."
                )
        return payload
