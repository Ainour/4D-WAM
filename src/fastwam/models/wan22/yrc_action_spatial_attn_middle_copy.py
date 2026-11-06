"""Use head-video attention for spatial readout only in selected middle layers.

Unlike the all-layer copy experiment, this variant keeps native action-to-spatial
attention everywhere.  In selected layers it replaces only the *conditional*
distribution over spatial keys with the head-video distribution while
preserving the native action-to-spatial routing mass.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .yrc_action_spatial_attn_copy import (
    MoTActionSpatialCopy,
    copy_head_attention_to_spatial,
    upgrade_mot_to_action_spatial_copy,
)
from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT

logger = get_logger(__name__)


def match_video_distribution_to_spatial_mass(
    video_attention: torch.Tensor,
    native_spatial_attention: torch.Tensor,
) -> torch.Tensor:
    """Copy the video distribution without changing spatial routing mass.

    Both tensors are ``[B, H, A, S]``.  The returned tensor has video's
    conditional distribution over ``S`` and native spatial attention's total
    mass for every batch/head/action-query row.
    """
    if video_attention.shape != native_spatial_attention.shape:
        raise ValueError(
            "Video and spatial attention must have identical grid shapes, got "
            f"{tuple(video_attention.shape)} and "
            f"{tuple(native_spatial_attention.shape)}."
        )
    video = video_attention.float()
    native = native_spatial_attention.float()
    video_conditional = video / video.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    spatial_mass = native.sum(dim=-1, keepdim=True)
    return video_conditional * spatial_mass


def upgrade_mot_to_action_spatial_middle_copy(
    mot: MoT,
    *,
    middle_layers: Sequence[int],
    video_grid_hw: tuple[int, int],
    head_grid_hw: tuple[int, int],
    omega_grid_hw: tuple[int, int],
    copy_scale: float = 1.0,
) -> MoT:
    """Upgrade one MoT instance to layer-selective grid attention copying."""
    layers = tuple(sorted({int(layer) for layer in middle_layers}))
    if not layers:
        raise ValueError("middle_layers must contain at least one layer.")
    invalid = [layer for layer in layers if layer < 0 or layer >= mot.num_layers]
    if invalid:
        raise ValueError(
            f"middle_layers contains invalid indices {invalid}; "
            f"MoT has {mot.num_layers} layers."
        )
    if not 0.0 <= float(copy_scale) <= 1.0:
        raise ValueError(
            "Middle-layer copy_scale is an interpolation coefficient and must "
            f"be in [0, 1], got {copy_scale}."
        )

    upgrade_mot_to_action_spatial_copy(
        mot,
        mode="grid",
        video_grid_hw=video_grid_hw,
        head_grid_hw=head_grid_hw,
        omega_grid_hw=omega_grid_hw,
        copy_scale=copy_scale,
    )
    mot.__class__ = MoTActionSpatialMiddleCopy
    mot.as_copy_middle_layers = frozenset(layers)
    logger.info(
        "MoTActionSpatialMiddleCopy: layers=%s, scale=%.3f, preserve_spatial_mass=true",
        layers,
        copy_scale,
    )
    return mot


class MoTActionSpatialMiddleCopy(MoTActionSpatialCopy):
    """Copy video's spatial distribution only at configured middle layers."""

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_idx: int = 0,
        expert_order=None,
        seq_lens=None,
        query_mode: str = "joint",
        key_expert_order=None,
        key_seq_lens=None,
    ) -> torch.Tensor:
        # Always compute the ordinary joint attention first.  This is returned
        # unchanged outside the selected middle layers.
        base = MoT._mixed_attention(
            self,
            q_cat,
            k_cat,
            v_cat,
            attention_mask,
            layer_idx=layer_idx,
            expert_order=expert_order,
            seq_lens=seq_lens,
            query_mode=query_mode,
            key_expert_order=key_expert_order,
            key_seq_lens=key_seq_lens,
        )
        if int(layer_idx) not in self.as_copy_middle_layers:
            return base

        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None:
            return base
        action_q, first_video_k, spatial_k = slices
        action_mask = (
            attention_mask[action_q]
            if q_cat.shape[1] == k_cat.shape[1]
            else attention_mask
        )
        joint = self._joint_attention(
            q_cat[:, action_q], k_cat, action_mask, num_heads=self.num_heads
        )
        native_spatial = joint[..., spatial_k]
        video_grid, raw_head = copy_head_attention_to_spatial(
            joint[..., first_video_k],
            mode="grid",
            spatial_len=spatial_k.stop - spatial_k.start,
            video_grid_hw=self.as_copy_video_grid_hw,
            head_grid_hw=self.as_copy_head_grid_hw,
            omega_grid_hw=self.as_copy_omega_grid_hw,
            latent_to_patch=None,
        )
        copied_spatial = match_video_distribution_to_spatial_mass(
            video_grid, native_spatial
        )
        effective_spatial = native_spatial + self.as_copy_scale * (
            copied_spatial - native_spatial
        )

        # Replace the native spatial contribution with the copied distribution.
        # Video/action contributions from the original joint attention stay intact.
        v_spatial_h = rearrange(
            v_cat[:, spatial_k], "b s (h d) -> b h s d", h=self.num_heads
        )
        correction_h = torch.einsum(
            "bhas,bhsd->bhad",
            (effective_spatial - native_spatial).to(dtype=v_spatial_h.dtype),
            v_spatial_h,
        )
        correction = rearrange(correction_h, "b h s d -> b s (h d)")
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self,
            mechanism="as_copy_grid_middle",
            layer_idx=int(layer_idx),
            receiver="action",
            base=base[:, action_q],
            correction=correction,
            query_mode=query_mode,
        )

        with torch.no_grad():
            if int(layer_idx) == max(self.as_copy_middle_layers):
                self._as_copy_last_metrics = {
                    "metric_as_middle_copy_head_mass": float(
                        raw_head.float().sum(dim=-1).mean().item()
                    ),
                    "metric_as_middle_copy_spatial_mass": float(
                        native_spatial.float().sum(dim=-1).mean().item()
                    ),
                    "metric_as_middle_copy_correction_rms": float(
                        correction.float().square().mean().sqrt().item()
                    ),
                }
            selected = getattr(self, "_record_layers", None)
            should_record = (
                bool(getattr(self, "_record_enabled", False))
                and not self.training
                and (selected is None or int(layer_idx) in selected)
            )
            if should_record:
                buffer = getattr(self, "_attn_weights_buffer", None)
                if buffer and int(buffer[-1].get("layer_idx", -1)) == int(layer_idx):
                    buffer[-1].update(
                        {
                            # The first field is mass-matched so the existing
                            # copy validator compares like with like.
                            "as_copy_attn_video_head": copied_spatial.detach(),
                            "as_copy_attn_spatial": effective_spatial.detach(),
                            "as_copy_mode": "grid",
                            "as_middle_copy_attn_video_head_raw": raw_head.detach(),
                            "as_middle_copy_attn_spatial_native": native_spatial.detach(),
                            "as_middle_copy_layers": tuple(
                                sorted(self.as_copy_middle_layers)
                            ),
                        }
                    )
        return out
