"""
FastWAM MoT variant – spatial future + paper-style joint action conditioning.

Same streams as `FastWAMFuture`, but action attends to **all** video latent tokens
(like `FastWAMJoint`) instead of first-frame video only. Spatial streams unchanged:
  spatial_curr   : first-frame VGGT (self-attn only)
  spatial_future : attends self + full video + spatial_curr
  action         : self + full video + spatial_curr (NOT spatial_future)
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from .yrc_fastwam_vggt_mot_dit_perceiver_future import FastWAMFuture


class FastWAMFutureJoint(FastWAMFuture):
    """Perceiver-future variant where action attends to all video latent tokens."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        video_dit_config = kwargs.get("video_dit_config")
        if not isinstance(video_dit_config, dict):
            raise ValueError("`video_dit_config` must be provided as dict for FastWAMFutureJoint.")
        if bool(video_dit_config.get("action_conditioned", False)):
            raise ValueError(
                "FastWAMFutureJoint requires `video_dit_config['action_conditioned']=false`."
            )
        return super().from_wan22_pretrained(**kwargs)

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
        layout = self._compute_sequence_layout(
            video_seq_len, spatial_curr_seq_len, spatial_future_seq_len, action_seq_len
        )
        mask = torch.zeros((layout.total_len, layout.total_len), dtype=torch.bool, device=device)

        mask[layout.video, layout.video] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

        # spatial_curr: self only
        mask[layout.spatial_curr, layout.spatial_curr] = True

        # spatial_future: self + full video + spatial_curr
        mask[layout.spatial_future, layout.spatial_future] = True
        mask[layout.spatial_future, layout.video] = True
        mask[layout.spatial_future, layout.spatial_curr] = True

        # action: self + full video + spatial_curr (paper joint; NOT spatial_future)
        mask[layout.action, layout.action] = True
        mask[layout.action, layout.video] = True
        mask[layout.action, layout.spatial_curr] = True

        return mask

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        vggt_image_is_pad: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Joint infer (video + spatial_future + action); returns action only."""
        del negative_prompt, text_cfg_scale
        result = self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            vggt_image_is_pad=vggt_image_is_pad,
        )
        return {"action": result["action"]}
