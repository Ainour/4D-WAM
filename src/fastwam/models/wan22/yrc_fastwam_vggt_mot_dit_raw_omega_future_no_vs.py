"""Raw Omega current/future prediction with video-spatial attention disabled."""

from __future__ import annotations

import torch

from .yrc_fastwam_vggt_mot_dit_raw_omega_future import FastWAMRawOmegaFuture


class FastWAMRawOmegaFutureNoVS(FastWAMRawOmegaFuture):
    """Predict future raw Omega while keeping video and spatial streams isolated."""

    SPATIAL_TOKENIZER_KIND = "raw_omega_future_no_video_spatial"

    @torch.no_grad()
    def build_attention_mask(
        self,
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Video/spatial are isolated; future reads current spatial, never video."""
        layout = self._compute_sequence_layout(
            video_seq_len,
            spatial_curr_seq_len,
            spatial_future_seq_len,
            action_seq_len,
        )
        mask = torch.zeros((layout.total_len, layout.total_len), dtype=torch.bool, device=device)
        mask[layout.video, layout.video] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        first_video = slice(layout.video.start, layout.video.start + first_frame_tokens)

        # Current Omega represents the observation; future Omega predicts its
        # later representation using current spatial context and itself.
        mask[layout.spatial_curr, layout.spatial_curr] = True
        mask[layout.spatial_future, layout.spatial_future] = True
        mask[layout.spatial_future, layout.spatial_curr] = True

        # Action uses only observed video, observed spatial, and action tokens.
        mask[layout.action, layout.action] = True
        mask[layout.action, first_video] = True
        mask[layout.action, layout.spatial_curr] = True
        return mask


def create_raw_omega_future_no_vs(**kwargs):
    """Hydra factory isolated from existing raw Omega future experiments."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_raw_omega_future_no_vs",
        class_name="FastWAMRawOmegaFutureNoVS",
        **kwargs,
    )
