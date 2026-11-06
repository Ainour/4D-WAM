"""Grid Omega with video-attention copying restricted to middle layers."""

from fastwam.utils.logging_config import get_logger

from .yrc_action_spatial_attn_middle_copy import (
    upgrade_mot_to_action_spatial_middle_copy,
)
from .yrc_fastwam_as_copy_base import FastWAMFutureASCopyBase

logger = get_logger(__name__)


class FastWAMFutureASCopyGridMiddle(FastWAMFutureASCopyBase):
    """Use native A->S except for selected video-active middle layers."""

    as_copy_mode = "grid"

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        middle_layers = tuple(
            int(layer)
            for layer in kwargs.pop("as_copy_middle_layers", (6, 7, 8, 11, 12))
        )
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model.as_copy_middle_layers = middle_layers

        # The parent copy experiment uses route mode and masks native A->S.
        # This variant needs native A->S in every layer so it can leave all
        # non-middle layers completely untouched.
        model.as_mode = "none"
        upgrade_mot_to_action_spatial_middle_copy(
            model.mot,
            middle_layers=middle_layers,
            video_grid_hw=model.as_copy_video_grid_hw,
            head_grid_hw=model.as_copy_head_grid_hw,
            omega_grid_hw=model.as_copy_omega_grid_hw,
            copy_scale=model.as_copy_scale,
        )
        logger.info(
            "%s: native A->S outside layers=%s; grid-copy inside those layers",
            cls.__name__,
            middle_layers,
        )
        return model
