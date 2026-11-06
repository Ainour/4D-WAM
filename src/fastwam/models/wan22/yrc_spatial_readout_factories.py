"""Independent Hydra targets; no edits to the existing runtime registry."""

from typing import Sequence

from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
from .yrc_spatial_readout import DEFAULT_LAYERS


def _create(
    mode: str, *, sr_layers: Sequence[int] = DEFAULT_LAYERS,
    sr_video_grid_hw: Sequence[int] = (12, 10),
    sr_head_grid_hw: Sequence[int] = (8, 10),
    sr_prior_smoothing: float = 0.05, sr_prior_max_strength: float = 1.0,
    sr_detach_video_prior: bool = True, sr_query_rank: int = 16,
    sr_collect_diagnostics: bool = True, **kwargs,
):
    module, name = {
        "soft_video_prior": ("yrc_fastwam_spatial_soft_video_prior", "FastWAMSpatialSoftVideoPrior"),
        "spatial_query": ("yrc_fastwam_spatial_query", "FastWAMSpatialQuery"),
    }[mode]
    return _create_yrc_mot_dit_variant(
        module, class_name=name, sr_layers=sr_layers,
        sr_video_grid_hw=sr_video_grid_hw, sr_head_grid_hw=sr_head_grid_hw,
        sr_prior_smoothing=sr_prior_smoothing, sr_prior_max_strength=sr_prior_max_strength,
        sr_detach_video_prior=sr_detach_video_prior, sr_query_rank=sr_query_rank,
        sr_collect_diagnostics=sr_collect_diagnostics, **kwargs,
    )


def create_spatial_soft_video_prior(**kwargs):
    """A: additive log-prior with zero-initialized per-layer/head strength."""
    return _create("soft_video_prior", **kwargs)


def create_spatial_query(**kwargs):
    """B: zero-output bottleneck on native post-RoPE action Q for S only."""
    return _create("spatial_query", **kwargs)
