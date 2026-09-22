"""AS bridge FastWAM base that uses layout-compatible MoT (stock yrc_mot safe).

Original ``yrc_fastwam_as_bridge_base`` / ``yrc_action_spatial_attn_bridge`` are
unchanged so other pipelines stay isolated. AS train variants inherit this class.
"""

from __future__ import annotations

from fastwam.utils.logging_config import get_logger

from .yrc_action_spatial_attn_bridge_layout import upgrade_mot_to_as_bridge_layout
from .yrc_fastwam_as_bridge_base import FastWAMFutureASBridgeBase

logger = get_logger(__name__)


class FastWAMFutureASBridgeBaseLayout(FastWAMFutureASBridgeBase):
    """Same FastWAM AS hooks as the original base; MoT uses layout-compatible bridge."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        model = super().from_wan22_pretrained(**kwargs)
        # Parent installs the legacy MoT bridge (expects MoT metadata kwargs).
        # Re-bind to layout-compatible class so stock ``yrc_mot`` keeps working.
        upgrade_mot_to_as_bridge_layout(
            model.mot,
            mode=model.as_mode if model.as_mode != "fuse" else "none",
            bias_tau=model.as_bias_tau,
            align_every_n_layers=model.as_align_every_n_layers,
            device=model.device,
            dtype=model.torch_dtype,
        )
        logger.info(
            "%s: using MoTActionSpatialBridgeLayout (stock MoT 4-arg attn)",
            cls.__name__,
        )
        return model
