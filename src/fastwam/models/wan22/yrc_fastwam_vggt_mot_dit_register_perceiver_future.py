"""
FastWAM MoT – register+perceiver spatial encoding on top of future prediction.

Same streams / masks / losses as `FastWAMFuture`, but each VGGT frame is encoded as:
  spatial = [registers (raw)] + [patches -> Perceiver]
instead of patches-only Perceiver.

Streams:
  video          : full video latent tokens (causal self-attn)
  spatial_curr   : first-frame register+perceiver (clean), self-attn only
  spatial_future : last-frame register+perceiver + flow noise; attends self + video + spatial_curr
  action         : absolute action; attends self + first-frame video + spatial_curr (NOT future)
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from .yrc_fastwam_vggt_mot_dit_perceiver_future import FastWAMFuture


class FastWAMRegisterPerceiverFuture(FastWAMFuture):
    """Future MoT with spatial = raw registers + Perceiver(patches)."""

    def _encode_vggt_spatial(
        self,
        vggt_images: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], int]]:
        """registers (no Perceiver) + patch tokens compressed by Perceiver.

        If return_attn=True, also returns (spatial_tokens, latent_to_patch_attn, n_registers).
        latent_to_patch_attn is padded with zeros on register rows so shape is (M_spatial, N_patches).
        """
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        tokens = aggregated_tokens_list[-1][:, 0]  # [B, N, D], selected frame
        if ps_idx < 2:
            raise ValueError(
                f"`patch_token_start`={ps_idx} is too small to extract register tokens "
                "(expected camera + >=1 register)."
            )
        dtype = self.torch_dtype
        # [camera] + [registers] + [patches]
        registers = tokens[:, 1:ps_idx, :].to(dtype=dtype)
        patches = tokens[:, ps_idx:, :].to(dtype=dtype)
        n_reg = int(registers.shape[1])
        if return_attn:
            patch_latents, l2p = self.spatial_perceiver(patches, return_attn=True)
            if l2p is not None:
                pad = torch.zeros(
                    (l2p.shape[0], n_reg, l2p.shape[2]),
                    device=l2p.device,
                    dtype=l2p.dtype,
                )
                l2p = torch.cat([pad, l2p], dim=1)
            spatial = torch.cat([registers, patch_latents], dim=1)
            return spatial, l2p, n_reg
        patch_latents = self.spatial_perceiver(patches)
        return torch.cat([registers, patch_latents], dim=1)
