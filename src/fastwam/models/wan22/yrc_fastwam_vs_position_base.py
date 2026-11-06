"""Lifecycle shared only by the two new position-correspondence experiments."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)
from .yrc_video_spatial_position import upgrade_mot_position_interaction, validate_grid

logger = get_logger(__name__)


class FastWAMVSPositionBase(FastWAMFutureAntiCollapseGridPoolFutureAnti):
    """Keep GridPool, native losses and prefill; change V/S interaction only."""

    POSITION_MODE = ""

    @classmethod
    def from_wan22_pretrained(
        cls, *, vsp_layers: Optional[Sequence[int]] = None,
        vsp_video_grid_hw: Sequence[int] = (12, 10),
        vsp_head_grid_hw: Sequence[int] = (8, 10),
        vsp_video_from_spatial: bool = True,
        vsp_spatial_from_video: bool = True,
        vsp_gate_init: float = 0.0,
        vsp_collect_diagnostics: bool = True,
        **kwargs,
    ) -> "FastWAMVSPositionBase":
        head = validate_grid(vsp_head_grid_hw, "vsp_head_grid_hw")
        pool_output = tuple(kwargs.get("spatial_pool_output_hw", (8, 10)))
        if pool_output != head:
            raise ValueError("spatial_pool_output_hw must equal vsp_head_grid_hw")
        if not math.isfinite(vsp_gate_init):
            raise ValueError("vsp_gate_init must be finite")
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_mot_position_interaction(
            model.mot, mode=cls.POSITION_MODE, active_layers=vsp_layers,
            video_grid_hw=vsp_video_grid_hw, head_grid_hw=head,
            video_from_spatial=vsp_video_from_spatial,
            spatial_from_video=vsp_spatial_from_video,
            gate_init=vsp_gate_init, collect_diagnostics=vsp_collect_diagnostics,
        )
        model.vsp_gate_init = float(vsp_gate_init)
        logger.info(
            "V/S position variant=%s layers=%s head=%s directions(V<-S,S<-V)=%s "
            "gate_init=%s; reuse native post-RoPE Q/K and V; future anti=(%s,%s)",
            cls.POSITION_MODE, sorted(model.mot.vsp_layers), head,
            model.mot.vsp_directions, vsp_gate_init,
            model.loss_lambda_spatial_future_diversity,
            model.loss_lambda_spatial_future_variance,
        )
        return model

    def build_attention_mask(
        self, video_seq_len: int, spatial_curr_seq_len: int,
        spatial_future_seq_len: int, action_seq_len: int,
        video_tokens_per_frame: int, device: torch.device,
    ) -> torch.Tensor:
        mask = super().build_attention_mask(
            video_seq_len=video_seq_len,
            spatial_curr_seq_len=spatial_curr_seq_len,
            spatial_future_seq_len=spatial_future_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame, device=device,
        )
        self.mot.set_position_layout(
            video_len=video_seq_len, spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len, action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        # Layer-specific opening is performed in the new MoT subclass, including
        # prefill. Cached action rows keep the original visibility restrictions.
        return mask

    def training_loss(self, sample, tiled: bool = False):
        total, metrics = super().training_loss(sample, tiled=tiled)
        diagnostics = self.mot._vsp_metrics
        if diagnostics:
            names = list(diagnostics)
            values = torch.stack([diagnostics[name] for name in names]).detach().cpu().tolist()
            metrics = dict(metrics)
            metrics.update(zip(names, values))
        return total, metrics

    def reset_position_diagnostics(self) -> None:
        """Optional episode-reset hook; diagnostics never enter model computation."""
        self.mot.clear_position_diagnostics()

    def position_diagnostics(self) -> dict[int, dict]:
        """Detached CPU maps from the latest observation, suitable for torch.save.

        Replaced on every build_attention_mask/replan, not accumulated across
        episodes. The existing attention recorder also receives these fields.
        """
        return {
            layer: {
                name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for name, value in record.items()
            }
            for layer, record in self.mot._vsp_records.items()
        }

    def load_checkpoint(self, path, optimizer=None):
        """Strict same-variant resume or explicitly checked GridPool warm-start.

        Learned-Perceiver checkpoints are intentionally rejected: silently
        dropping a tokenizer would confound this attention-only experiment.
        """
        payload = torch.load(path, map_location=self.device)
        state = payload.get("mot")
        if state is None:
            raise ValueError("Checkpoint is missing mot weights")
        expected = self.mot.state_dict()
        same_variant = "vsp_signature" in state
        if same_variant and not torch.equal(
            state["vsp_signature"].cpu(), expected["vsp_signature"].cpu()
        ):
            raise ValueError("V/S position checkpoint mode/grid/layers/directions mismatch")
        allowed_missing = set() if same_variant else {
            name for name in expected if name == "vsp_signature" or name.startswith("vsp_gates.")
        }
        missing = set(expected) - set(state)
        unexpected = set(state) - set(expected)
        if missing != allowed_missing or unexpected:
            raise ValueError(
                f"Incompatible MoT checkpoint: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        for name, value in state.items():
            if value.shape != expected[name].shape:
                raise ValueError(f"MoT shape mismatch for {name}")
        pool = payload.get("spatial_perceiver")
        expected_pool = self.spatial_perceiver.state_dict()
        if pool is None or set(pool) != set(expected_pool) or any(
            pool[name].shape != expected_pool[name].shape for name in expected_pool
        ):
            raise ValueError("Expected compatible GridPool weights; learned Perceiver is not supported")
        if self.proprio_encoder is not None and "proprio_encoder" not in payload:
            raise ValueError("Checkpoint is missing proprio_encoder weights")

        self.mot.load_state_dict(state, strict=same_variant)
        self.spatial_perceiver.load_state_dict(pool, strict=True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if not same_variant:
            with torch.no_grad():
                for gate in self.mot.vsp_gates.values():
                    gate.fill_(self.vsp_gate_init)
            logger.warning(
                "GridPool warm-start: initialized missing %s; mask variant changes "
                "behavior immediately, pair preserves it only with zero gates.",
                sorted(allowed_missing),
            )
        if optimizer is not None and "optimizer" in payload:
            if same_variant:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning("Skipping baseline optimizer state for a new position experiment")
        self.reset_position_diagnostics()
        return payload
