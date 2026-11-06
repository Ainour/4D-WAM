"""Independent head-wise alpha factory."""
from .yrc_fastwam_dynamic_alpha_variant_base import FastWAMDynamicAlphaVariantBase


class FastWAMAlphaHeadwise(FastWAMDynamicAlphaVariantBase):
    alpha_variant = "headwise"


def create_alpha_headwise(**kwargs):
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_alpha_headwise", class_name="FastWAMAlphaHeadwise", **kwargs,
    )
