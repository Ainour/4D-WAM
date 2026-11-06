"""Hydra entry point for the spatial-expert init / RoPE variant.

The shared runtime registry is untouched; configs target this module directly.
"""

from typing import Optional, Sequence

from fastwam.yrc_runtime import _create_yrc_mot_dit_variant


def create_spatial_future_anti(
    *,
    spatial_dit_pretrained_path: Optional[str] = None,
    spatial_rope_mode: str = "none",
    spatial_rope_video_grid_hw: Sequence[int] = (12, 10),
    spatial_rope_future_latent_frame: int = 8,
    spatial_perceiver_num_latents: int = 80,
    spatial_perceiver_depth: int = 6,
    spatial_perceiver_heads: int = 8,
    spatial_perceiver_dim_head: int = 64,
    spatial_perceiver_pretrained_path: Optional[str] = None,
    spatial_pool_input_hw: Sequence[int] = (24, 32),
    spatial_pool_output_hw: Sequence[int] = (8, 10),
    spatial_pool_use_norm: bool = True,
    **kwargs,
):
    """GridPool + predicted-future anti-collapse with explicit spatial init/RoPE."""
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_spatial_future_anti",
        class_name="FastWAMSpatialFutureAnti",
        spatial_dit_pretrained_path=spatial_dit_pretrained_path,
        spatial_rope_mode=str(spatial_rope_mode),
        spatial_rope_video_grid_hw=tuple(int(v) for v in spatial_rope_video_grid_hw),
        spatial_rope_future_latent_frame=int(spatial_rope_future_latent_frame),
        spatial_perceiver_num_latents=int(spatial_perceiver_num_latents),
        spatial_perceiver_depth=int(spatial_perceiver_depth),
        spatial_perceiver_heads=int(spatial_perceiver_heads),
        spatial_perceiver_dim_head=int(spatial_perceiver_dim_head),
        spatial_perceiver_pretrained_path=spatial_perceiver_pretrained_path,
        spatial_pool_input_hw=tuple(int(v) for v in spatial_pool_input_hw),
        spatial_pool_output_hw=tuple(int(v) for v in spatial_pool_output_hw),
        spatial_pool_use_norm=bool(spatial_pool_use_norm),
        **kwargs,
    )
