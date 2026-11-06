"""Hydra factories isolated from the shared runtime registry."""

from fastwam.yrc_runtime import _create_yrc_mot_dit_variant


def create_raw_omega_future(**kwargs):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_raw_omega_future",
        class_name="FastWAMRawOmegaFuture",
        **kwargs,
    )


def create_conv_spatial_future(**kwargs):
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_conv_spatial_future",
        class_name="FastWAMConvSpatialFuture",
        **kwargs,
    )
