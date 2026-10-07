"""Hydra factories kept separate from the shared/legacy runtime registry."""

from fastwam.yrc_runtime import _create_yrc_mot_dit_variant


_MODULE = "yrc_fastwam_image_spatial_fusion_recommendations"


def _create(class_name: str, **kwargs):
    return _create_yrc_mot_dit_variant(_MODULE, class_name=class_name, **kwargs)


def create_fusion_tokens(**kwargs):
    return _create("FastWAMFusionTokens", **kwargs)


def create_bilinear_fusion(**kwargs):
    return _create("FastWAMBilinearFusion", **kwargs)


def create_bidirectional_coattention(**kwargs):
    return _create("FastWAMBidirectionalCoattention", **kwargs)


def create_multiscale_deformable_fusion(**kwargs):
    return _create("FastWAMMultiScaleDeformableFusion", **kwargs)


def create_point_aligned_3d_fusion(**kwargs):
    return _create("FastWAMPointAligned3DFusion", **kwargs)
