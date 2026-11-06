"""Lifecycle for independent attention-only GridPool future-anti variants."""

from __future__ import annotations

from typing import Sequence

import torch

from fastwam.utils.logging_config import get_logger
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)
from .yrc_spatial_readout import DEFAULT_LAYERS, upgrade_spatial_readout

logger = get_logger(__name__)


class FastWAMSpatialReadoutBase(FastWAMFutureAntiCollapseGridPoolFutureAnti):
    """Keep encoder, GridPool, native masks, future prediction and losses."""

    READOUT_MODE = ""

    @classmethod
    def from_wan22_pretrained(
        cls, *, sr_layers: Sequence[int] = DEFAULT_LAYERS,
        sr_video_grid_hw: Sequence[int] = (12, 10),
        sr_head_grid_hw: Sequence[int] = (8, 10),
        sr_prior_smoothing: float = 0.05,
        sr_prior_max_strength: float = 1.0,
        sr_detach_video_prior: bool = True,
        sr_query_rank: int = 16,
        sr_collect_diagnostics: bool = True, **kwargs,
    ) -> "FastWAMSpatialReadoutBase":
        if tuple(kwargs.get("spatial_pool_output_hw", (8, 10))) != tuple(sr_head_grid_hw):
            raise ValueError("spatial_pool_output_hw must equal sr_head_grid_hw")
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_spatial_readout(
            model.mot, mode=cls.READOUT_MODE, layers=sr_layers,
            video_grid_hw=sr_video_grid_hw, head_grid_hw=sr_head_grid_hw,
            prior_smoothing=sr_prior_smoothing, prior_max_strength=sr_prior_max_strength,
            detach_video_prior=sr_detach_video_prior, query_rank=sr_query_rank,
            collect_diagnostics=sr_collect_diagnostics,
        )
        logger.info(
            "Spatial readout mode=%s layers=%s head=%s; zero-init; preserve native "
            "current-S mass; future anti=(%s,%s); settings=%s",
            cls.READOUT_MODE, sorted(model.mot.sr_layers), tuple(sr_head_grid_hw),
            model.loss_lambda_spatial_future_diversity,
            model.loss_lambda_spatial_future_variance,
            bytes(model.mot.sr_signature.cpu().tolist()).decode("utf-8"),
        )
        return model

    def build_attention_mask(
        self, video_seq_len: int, spatial_curr_seq_len: int,
        spatial_future_seq_len: int, action_seq_len: int,
        video_tokens_per_frame: int, device: torch.device,
    ) -> torch.Tensor:
        mask = super().build_attention_mask(
            video_seq_len=video_seq_len, spatial_curr_seq_len=spatial_curr_seq_len,
            spatial_future_seq_len=spatial_future_seq_len, action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame, device=device,
        )
        self.mot.set_spatial_readout_layout(
            video_len=video_seq_len, spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len, action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
        )
        return mask

    def training_loss(self, sample, tiled: bool = False):
        self.mot.reset_spatial_readout()
        total, metrics = super().training_loss(sample, tiled=tiled)
        diagnostics = self.mot._sr_metrics
        if diagnostics:
            names = list(diagnostics)
            # One host transfer for ALL enabled layers, not just the last one.
            values = torch.stack([diagnostics[name] for name in names]).detach().cpu().tolist()
            metrics = dict(metrics)
            metrics.update(zip(names, values))
        return total, metrics

    def reset_spatial_readout(self) -> None:
        """Optional external reset; infer_action also resets unconditionally."""
        self.mot.reset_spatial_readout()

    @torch.no_grad()
    def infer_action(self, *args, **kwargs):
        self.reset_spatial_readout()
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            # Keep detached latest-step metrics for inspection, never features
            # or a routing map. No layout survives across observations/episodes.
            self.mot._sr_layout = None

    def load_checkpoint(self, path, optimizer=None):
        """Strict same-variant resume; checked native GridPool warm-start only.

        Native warm-start is weight initialization, NOT optimizer/step resume.
        Learned Perceiver and other interventions are deliberately rejected.
        """
        payload = torch.load(path, map_location=self.device, weights_only=False)
        spatial_meta = payload.get("spatial_variant_meta")
        if spatial_meta is not None and spatial_meta.get("spatial_rope_mode", "none") != "none":
            raise ValueError("Spatial readout uses native spatial RoPE; cannot warm-start a different RoPE")
        state = payload.get("mot")
        if state is None:
            raise ValueError("Checkpoint is missing mot weights")
        expected = self.mot.state_dict()
        same_variant = "sr_signature" in state
        if same_variant and not torch.equal(state["sr_signature"].cpu(), expected["sr_signature"].cpu()):
            raise ValueError("Spatial readout checkpoint mode/layers/geometry/settings mismatch")
        allowed_missing = set() if same_variant else {name for name in expected if name.startswith("sr_")}
        missing, unexpected = set(expected) - set(state), set(state) - set(expected)
        if missing != allowed_missing or unexpected:
            raise ValueError(f"Incompatible MoT checkpoint: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name, value in state.items():
            if value.shape != expected[name].shape:
                raise ValueError(f"MoT shape mismatch for {name}")
        pool = payload.get("spatial_perceiver")
        expected_pool = self.spatial_perceiver.state_dict()
        if pool is None or set(pool) != set(expected_pool) or any(
            pool[name].shape != expected_pool[name].shape for name in expected_pool
        ):
            raise ValueError("Expected compatible GridPool weights; learned Perceiver is not supported")
        if self.proprio_encoder is not None:
            proprio = payload.get("proprio_encoder")
            expected_proprio = self.proprio_encoder.state_dict()
            if proprio is None or set(proprio) != set(expected_proprio) or any(
                proprio[name].shape != expected_proprio[name].shape for name in expected_proprio
            ):
                raise ValueError("Checkpoint proprio_encoder weights are incompatible")
        self.mot.load_state_dict(state, strict=same_variant)
        self.spatial_perceiver.load_state_dict(pool, strict=True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if not same_variant:
            with torch.no_grad():
                for strength in self.mot.sr_strength.values():
                    strength.zero_()
                for adapter in self.mot.sr_adapters.values():
                    adapter.down.reset_parameters()
                    adapter.up.weight.zero_()
            logger.warning("Native GridPool warm-start: zero-initialized new readout; missing=%s", sorted(missing))
        if optimizer is not None and "optimizer" in payload:
            if same_variant:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning("Skipping native optimizer state for new readout parameters")
        self.reset_spatial_readout()
        return payload
