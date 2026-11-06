"""Future-anticollapse using every raw Omega patch as a spatial token."""

from __future__ import annotations

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_spatial_tokenizer_future_base import (
    FastWAMSpatialTokenizerFutureBase,
)
from .yrc_spatial_local_tokenizers import SpatialRawOmegaTokenizer, _grid_hw

logger = get_logger(__name__)


class FastWAMRawOmegaFuture(FastWAMSpatialTokenizerFutureBase):
    """Keep all current/future Omega patches; preserve future prediction losses."""

    SPATIAL_TOKENIZER_KIND = "raw_omega"

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        input_hw = _grid_hw(
            kwargs.pop("spatial_raw_input_hw", (24, 32)),
            name="spatial_raw_input_hw",
        )
        use_norm = bool(kwargs.pop("spatial_raw_use_norm", True))
        if kwargs.get("spatial_perceiver_pretrained_path"):
            raise ValueError(
                "Raw Omega replaces the Perceiver and cannot load "
                "spatial_perceiver_pretrained_path; use resume for exact restore."
            )

        # Parent constructs only a temporary fixed pool before it is replaced.
        kwargs["spatial_pool_input_hw"] = input_hw
        kwargs["spatial_pool_output_hw"] = (1, 1)
        kwargs["spatial_pool_use_norm"] = False
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        feature_dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
        model.spatial_perceiver = SpatialRawOmegaTokenizer(
            dim=feature_dim,
            input_grid_hw=input_hw,
            use_norm=use_norm,
        ).to(device=model.device, dtype=model.torch_dtype)
        model.spatial_raw_input_hw = input_hw
        model.spatial_raw_use_norm = use_norm
        logger.info(
            "FastWAMRawOmegaFuture: raw Omega %sx%s -> %d tokens for both "
            "current and future; future flow/anti-collapse unchanged",
            *input_hw,
            input_hw[0] * input_hw[1],
        )
        return model
