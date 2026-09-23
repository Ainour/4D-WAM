"""VGDP-style complementarity fusion on FastWAMFutureAntiCollapse.

Paper VGDP / DIPOLE (arxiv:2511.22445) has no official repo. This maps the
published Complementarity-Aware Fusion: modality-wise dropout + light
bidirectional cross-attention between RGB (video first-frame) and geometry
(spatial_curr Perceiver latents).
"""

from __future__ import annotations

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_geo_mod_base import FastWAMFutureGeoModBase
from .yrc_geo_modulators import VGDPComplementarityFusion

logger = get_logger(__name__)


class FastWAMFutureVGDP(FastWAMFutureGeoModBase):
    """AntiCollapse + VGDP modality dropout + bi-directional cross-attn."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        dropout_p = float(kwargs.pop("vgdp_dropout_p", 0.2))
        num_heads = int(kwargs.pop("vgdp_num_heads", 8))
        shared_dim = int(kwargs.pop("vgdp_shared_dim", 512))
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        video_dim, spatial_dim = model._video_spatial_dims()
        model._install_geo_modulator(
            VGDPComplementarityFusion(
                video_dim=video_dim,
                spatial_dim=spatial_dim,
                num_heads=num_heads,
                dropout_p=dropout_p,
                shared_dim=shared_dim,
            )
        )
        logger.info(
            "FastWAMFutureVGDP: dropout_p=%.3f num_heads=%d shared_dim=%d",
            dropout_p,
            num_heads,
            shared_dim,
        )
        return model
