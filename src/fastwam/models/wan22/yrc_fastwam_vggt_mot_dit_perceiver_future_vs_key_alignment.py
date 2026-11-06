"""GridPool FutureAnti model with direct Video/Spatial key correspondence."""

from __future__ import annotations

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)
from .yrc_video_spatial_key_alignment import (
    upgrade_mot_to_video_spatial_key_alignment,
)

logger = get_logger(__name__)


class FastWAMFutureVSKeyAlignment(
    FastWAMFutureAntiCollapseGridPoolFutureAnti
):
    """Supervise same-position native MoT keys; keep spatial values independent."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        active_layers = tuple(kwargs.pop("vska_layers", (25, 26, 27, 29)))
        head_grid_hw = tuple(kwargs.pop("vska_head_grid_hw", (8, 10)))
        video_grid_hw = tuple(kwargs.pop("vska_video_grid_hw", (12, 10)))
        temperature = float(kwargs.pop("vska_temperature", 0.1))
        target_sigma = float(kwargs.pop("vska_target_sigma", 0.75))
        detach_video_key = bool(kwargs.pop("vska_detach_video_key", True))
        gate_init = float(kwargs.pop("vska_gate_init", 0.0))
        loss_weight = float(kwargs.pop("vska_loss_weight", 0.01))
        if loss_weight < 0:
            raise ValueError(f"vska_loss_weight must be non-negative, got {loss_weight}.")

        # Direct correspondence requires the 8x10 fixed-grid representation.
        requested_output = tuple(kwargs.get("spatial_pool_output_hw", (8, 10)))
        if requested_output != head_grid_hw:
            raise ValueError(
                "VS key alignment requires spatial_pool_output_hw == "
                f"vska_head_grid_hw, got {requested_output} and {head_grid_hw}."
            )
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_mot_to_video_spatial_key_alignment(
            model.mot,
            active_layers=active_layers,
            head_grid_hw=head_grid_hw,
            video_grid_hw=video_grid_hw,
            temperature=temperature,
            target_sigma=target_sigma,
            detach_video_key=detach_video_key,
            gate_init=gate_init,
            device=model.device,
            dtype=model.torch_dtype,
        )
        model.vska_loss_weight = loss_weight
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
        self.mot.set_vs_key_alignment_layout(
            video_len=video_seq_len,
            spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len,
            action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        return mask

    def training_loss(self, sample, tiled: bool = False):
        loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
        loss_vs = self.mot.pop_vs_key_alignment_loss()
        if loss_vs is not None and self.vska_loss_weight > 0:
            weighted = self.vska_loss_weight * loss_vs
            loss_total = loss_total + weighted
            loss_dict = dict(loss_dict)
            loss_dict["loss_vs_key_alignment"] = float(weighted.detach().item())
            loss_dict["metric_vs_key_alignment_raw"] = float(
                loss_vs.detach().item()
            )
        metrics = getattr(self.mot, "_vska_last_metrics", None)
        if metrics:
            loss_dict = dict(loss_dict)
            loss_dict.update(metrics)
        return loss_total, loss_dict

    def load_checkpoint(self, path, optimizer=None):
        """Load this variant exactly or warm-start from its GridPool baseline."""
        payload = super().load_checkpoint(path, optimizer=None)
        mot_state = payload.get("mot", {})
        has_vska = any(key.startswith("vska_layer_gate.") for key in mot_state)
        if not has_vska:
            logger.warning(
                "Checkpoint has no VS-key-alignment parameters; zero gates preserve "
                "the GridPool baseline at initialization."
            )
        if optimizer is not None and "optimizer" in payload:
            if has_vska:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning(
                    "Skipping baseline optimizer state because VS key alignment adds parameters."
                )
        return payload
