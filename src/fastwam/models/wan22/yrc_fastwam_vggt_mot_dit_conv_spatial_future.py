"""Future-anticollapse with Wan-style local Conv3D spatial patchification."""

from __future__ import annotations

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_spatial_tokenizer_future_base import (
    FastWAMSpatialTokenizerFutureBase,
)
from .yrc_spatial_local_tokenizers import SpatialConv3dTokenizer, _grid_hw

logger = get_logger(__name__)


class FastWAMConvSpatialFuture(FastWAMSpatialTokenizerFutureBase):
    """Use one shared local Conv3D tokenizer for current and future Omega."""

    SPATIAL_TOKENIZER_KIND = "conv3d_omega"

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        input_hw = _grid_hw(
            kwargs.pop("spatial_conv_input_hw", (24, 32)),
            name="spatial_conv_input_hw",
        )
        kernel_size = tuple(
            int(v) for v in kwargs.pop("spatial_conv_kernel_size", (1, 2, 2))
        )
        stride = tuple(
            int(v) for v in kwargs.pop("spatial_conv_stride", (1, 2, 2))
        )
        use_norm = bool(kwargs.pop("spatial_conv_use_norm", True))
        average_identity_init = bool(
            kwargs.pop("spatial_conv_average_identity_init", True)
        )
        if kwargs.get("spatial_perceiver_pretrained_path"):
            raise ValueError(
                "Conv-Spatial replaces the Perceiver and cannot load "
                "spatial_perceiver_pretrained_path; use resume for exact restore."
            )

        kwargs["spatial_pool_input_hw"] = input_hw
        kwargs["spatial_pool_output_hw"] = (1, 1)
        kwargs["spatial_pool_use_norm"] = False
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        feature_dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
        model.spatial_perceiver = SpatialConv3dTokenizer(
            dim=feature_dim,
            input_grid_hw=input_hw,
            kernel_size=kernel_size,
            stride=stride,
            use_norm=use_norm,
            average_identity_init=average_identity_init,
        ).to(device=model.device, dtype=model.torch_dtype)
        model.spatial_conv_input_hw = input_hw
        model.spatial_conv_kernel_size = kernel_size
        model.spatial_conv_stride = stride
        logger.info(
            "FastWAMConvSpatialFuture: raw Omega %sx%s -> %sx%s (%d tokens) "
            "with Conv3D kernel=%s stride=%s for both current and future; "
            "future flow/anti-collapse unchanged",
            *input_hw,
            *model.spatial_perceiver.output_grid_hw,
            model.spatial_perceiver.num_latents,
            kernel_size,
            stride,
        )
        return model
