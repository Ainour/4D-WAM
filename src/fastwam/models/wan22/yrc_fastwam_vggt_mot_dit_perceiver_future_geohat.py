"""GeoHAT-style gated geometry→video fusion on FastWAMFutureAntiCollapse.

Paper (arxiv:2606.13394) has no usable open-source training code
(github.com/XiangyuZhu0995/GeoHAT is TODO-only). This maps the published idea:
Fourier geometry encoding + reliability gate + residual inject into semantic
(video first-frame) tokens.
"""

from __future__ import annotations

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_geo_mod_base import FastWAMFutureGeoModBase
from .yrc_geo_modulators import GeoHATGatedFusion

logger = get_logger(__name__)


class FastWAMFutureGeoHAT(FastWAMFutureGeoModBase):
    """AntiCollapse + GeoHAT reliability-gated geometry inject into video."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        fourier_bands = int(kwargs.pop("geohat_fourier_bands", 8))
        gate_hidden = int(kwargs.pop("geohat_gate_hidden", 256))
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        video_dim, spatial_dim = model._video_spatial_dims()
        model._install_geo_modulator(
            GeoHATGatedFusion(
                video_dim=video_dim,
                spatial_dim=spatial_dim,
                fourier_bands=fourier_bands,
                gate_hidden=gate_hidden,
            )
        )
        logger.info(
            "FastWAMFutureGeoHAT: fourier_bands=%d gate_hidden=%d",
            fourier_bands,
            gate_hidden,
        )
        return model
