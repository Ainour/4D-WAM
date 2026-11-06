"""Independent full-training experiment: copy-first spatial content rescore."""

from fastwam.utils.logging_config import get_logger
from .yrc_as_copy_spatial_rescore import upgrade_spatial_rescore
from .yrc_fastwam_as_copy_refinement_base import FastWAMASCopyRefinementBase

logger = get_logger(__name__)


class FastWAMASCopySpatialRescore(FastWAMASCopyRefinementBase):
    @classmethod
    def from_wan22_pretrained(cls, *, as_rescore_logit_bound: float = 1.0, **kwargs):
        model = super().from_wan22_pretrained(**kwargs)
        upgrade_spatial_rescore(model.mot, logit_bound=as_rescore_logit_bound)
        logger.info("Spatial rescore: all layers, |delta|<=%s, zero-init; original Preserve-mass losses", as_rescore_logit_bound)
        return model


def create_as_copy_spatial_rescore(*, as_rescore_logit_bound: float = 1.0, **kwargs):
    """Standalone factory; old runtime targets are unchanged."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_spatial_rescore", class_name="FastWAMASCopySpatialRescore",
        as_rescore_logit_bound=as_rescore_logit_bound, **kwargs,
    )
