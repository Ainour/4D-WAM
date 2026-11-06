"""Independent attention-aware alpha factory."""
from .yrc_fastwam_dynamic_alpha_variant_base import FastWAMDynamicAlphaVariantBase


class FastWAMAlphaAware(FastWAMDynamicAlphaVariantBase):
    alpha_variant = "aware"


def create_alpha_aware(**kwargs):
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_alpha_aware", class_name="FastWAMAlphaAware", **kwargs,
    )
