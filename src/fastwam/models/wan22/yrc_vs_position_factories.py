"""New Hydra entry points; the existing runtime registry is untouched."""

from typing import Optional, Sequence

from fastwam.yrc_runtime import _create_yrc_mot_dit_variant


def _create(
    mode: str, *, vsp_layers: Optional[Sequence[int]] = None,
    vsp_video_grid_hw: Sequence[int] = (12, 10),
    vsp_head_grid_hw: Sequence[int] = (8, 10),
    vsp_video_from_spatial: bool = True,
    vsp_spatial_from_video: bool = True,
    vsp_gate_init: float = 0.0,
    vsp_collect_diagnostics: bool = True,
    **kwargs,
):
    return _create_yrc_mot_dit_variant(
        f"yrc_fastwam_vggt_mot_dit_vs_position_{mode}",
        class_name=f"FastWAMVSPosition{mode.title()}",
        vsp_layers=vsp_layers,
        vsp_video_grid_hw=vsp_video_grid_hw,
        vsp_head_grid_hw=vsp_head_grid_hw,
        vsp_video_from_spatial=vsp_video_from_spatial,
        vsp_spatial_from_video=vsp_spatial_from_video,
        vsp_gate_init=vsp_gate_init,
        vsp_collect_diagnostics=vsp_collect_diagnostics,
        **kwargs,
    )


def create_vs_position_mask(**kwargs):
    """Open corresponding V/S edges, with no extra trainable parameters."""
    return _create("mask", **kwargs)


def create_vs_position_pair(**kwargs):
    """Add per-layer/per-head directed gates to a separate two-token softmax."""
    return _create("pair", **kwargs)
