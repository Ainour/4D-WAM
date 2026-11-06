"""Isolated full-feature dynamic-alpha model; original Preserve-mass losses."""

from __future__ import annotations

from fastwam.utils.logging_config import get_logger
from .yrc_action_spatial_dynamic_alpha import upgrade_to_dynamic_alpha
from .yrc_fastwam_as_copy_layer_alpha import FastWAMASCopyLayerAlpha
from .yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)

logger = get_logger(__name__)


class FastWAMASCopyDynamicAlpha(FastWAMASCopyLayerAlpha):
    """Reuse strict loading/reset/metrics, with per-action feature gates."""

    @classmethod
    def from_wan22_pretrained(
        cls, *, as_dynamic_alpha_hidden_dim: int = 128,
        as_dynamic_alpha_init: float = 0.9, as_dynamic_alpha_min: float = 0.05,
        as_dynamic_alpha_detach_inputs: bool = True, **kwargs,
    ):
        if "as_alpha_init" in kwargs or "as_alpha_init_checkpoint" in kwargs:
            raise ValueError("Use the dynamic-alpha task; static-alpha settings are incompatible")
        # Build the original native-mask model, bypassing the scalar-alpha upgrade.
        model = FastWAMFutureASCopyGridMiddle.from_wan22_pretrained.__func__(cls, **kwargs)
        upgrade_to_dynamic_alpha(
            model.mot, hidden_dim=as_dynamic_alpha_hidden_dim,
            alpha_init=float(as_dynamic_alpha_init), alpha_min=float(as_dynamic_alpha_min),
            detach_inputs=as_dynamic_alpha_detach_inputs,
        )
        logger.info(
            "Dynamic alpha: full input width=%d, %d layers, %d gate parameters, "
            "hidden=%d, init=%.3f, bounds=[%.3f,%.3f], detach_inputs=%s; original losses",
            model.mot.num_heads * model.mot.attn_head_dim, model.mot.num_layers,
            sum(p.numel() for p in model.mot.as_dynamic_alpha_gates.parameters()),
            as_dynamic_alpha_hidden_dim, as_dynamic_alpha_init, as_dynamic_alpha_min,
            1 - as_dynamic_alpha_min, as_dynamic_alpha_detach_inputs,
        )
        return model

    def _load_payload(self, payload, *, warm_start=False, optimizer=None):
        if warm_start:
            raise ValueError("Dynamic alpha supports exact checkpoints only; legacy warm-start is not enabled")
        return super()._load_payload(payload, optimizer=optimizer)

    def warm_start_preserve_mass(self, path):
        raise ValueError("Dynamic alpha uses a fresh training run; legacy warm-start is not enabled")


def create_as_copy_dynamic_alpha(**kwargs):
    """Independent Hydra factory, without changing the shared runtime registry."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_dynamic_alpha",
        class_name="FastWAMASCopyDynamicAlpha", **kwargs,
    )
