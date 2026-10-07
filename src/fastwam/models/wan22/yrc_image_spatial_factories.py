"""Hydra factories isolated from ``fastwam.yrc_runtime``."""

from __future__ import annotations

from fastwam.yrc_runtime import _create_yrc_mot_dit_variant


_MODULE = "yrc_fastwam_image_spatial_variants"


def _create(class_name: str, **kwargs):
    return _create_yrc_mot_dit_variant(_MODULE, class_name=class_name, **kwargs)


def create_prediction_level_fusion(**kwargs):
    return _create("FastWAMPredictionLevelFusion", **kwargs)


def create_common_private(**kwargs):
    return _create("FastWAMCommonPrivate", **kwargs)


def create_disagreement_refinement(**kwargs):
    return _create("FastWAMDisagreementRefinement", **kwargs)


def create_spatial_relations(**kwargs):
    return _create("FastWAMSpatialRelations", **kwargs)


def create_cross_modal_prediction(**kwargs):
    return _create("FastWAMCrossModalPrediction", **kwargs)
