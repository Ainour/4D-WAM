"""Independent static-prior plus bounded-correction alpha factory."""
from .yrc_fastwam_dynamic_alpha_variant_base import FastWAMDynamicAlphaVariantBase


class FastWAMAlphaBounded(FastWAMDynamicAlphaVariantBase):
    alpha_variant = "bounded"


def create_alpha_bounded(**kwargs):
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_alpha_bounded", class_name="FastWAMAlphaBounded", **kwargs,
    )
