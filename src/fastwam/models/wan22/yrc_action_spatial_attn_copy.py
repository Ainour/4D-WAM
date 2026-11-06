"""Copy the real action-to-head-video attention onto spatial values.

This module is isolated from the older ``as_route`` experiment.  It preserves
the RoboTwin camera geometry explicitly and copies weights from the same joint
softmax used by MoT instead of recomputing a video-only softmax.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT

logger = get_logger(__name__)


def extract_head_grid_attention(
    attention: torch.Tensor,
    *,
    video_grid_hw: tuple[int, int],
    head_grid_hw: tuple[int, int],
) -> torch.Tensor:
    """Extract the top head-camera grid from first-frame video attention.

    Args:
        attention: Joint-softmax weights over first-frame video keys,
            shaped ``[B, H, A, video_grid_h * video_grid_w]``.
        video_grid_hw: Full RoboTwin mosaic grid, normally ``(12, 10)``.
        head_grid_hw: Top head-camera grid, normally ``(8, 10)``.

    Returns:
        Flattened head-camera weights ``[B, H, A, head_h * head_w]``.
        The weights retain their original joint-softmax mass.
    """
    video_h, video_w = (int(v) for v in video_grid_hw)
    head_h, head_w = (int(v) for v in head_grid_hw)
    if head_w != video_w or head_h > video_h:
        raise ValueError(
            "Head camera must be the full-width top region of the video grid; "
            f"got video={video_grid_hw}, head={head_grid_hw}."
        )
    expected = video_h * video_w
    if attention.shape[-1] != expected:
        raise ValueError(
            "First-frame video token count does not match the configured 2-D grid: "
            f"tokens={attention.shape[-1]} vs {video_h}x{video_w}={expected}."
        )
    grid = attention.reshape(*attention.shape[:-1], video_h, video_w)
    return grid[..., :head_h, :].reshape(*attention.shape[:-1], head_h * head_w)


def resize_attention_2d_mass_preserving(
    attention: torch.Tensor,
    *,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> torch.Tensor:
    """Bilinearly resize a probability map while preserving its input mass."""
    source_h, source_w = (int(v) for v in source_hw)
    target_h, target_w = (int(v) for v in target_hw)
    if attention.shape[-1] != source_h * source_w:
        raise ValueError(
            f"Attention width {attention.shape[-1]} != source grid {source_hw}."
        )
    leading = attention.shape[:-1]
    source_mass = attention.float().sum(dim=-1, keepdim=True)
    image = attention.float().reshape(-1, 1, source_h, source_w)
    resized = F.interpolate(
        image, size=(target_h, target_w), mode="bilinear", align_corners=False
    ).reshape(*leading, target_h * target_w)
    resized_mass = resized.sum(dim=-1, keepdim=True)
    return resized * (source_mass / resized_mass.clamp_min(1e-8))


def patch_attention_to_perceiver_latents(
    patch_attention: torch.Tensor,
    latent_to_patch: torch.Tensor,
) -> torch.Tensor:
    """Mass-preserving patch-to-latent transport for Perceiver spatial tokens.

    ``latent_to_patch[B,M,P]`` stores ``P(patch | latent)``.  Copying a patch
    distribution to latent keys needs the column-normalized reverse assignment
    ``P(latent | patch)``; row normalization would not conserve attention mass.
    """
    if latent_to_patch.ndim != 3:
        raise ValueError(
            f"latent_to_patch must be [B,M,P], got {tuple(latent_to_patch.shape)}"
        )
    if patch_attention.shape[0] != latent_to_patch.shape[0]:
        raise ValueError("Batch mismatch between patch attention and latent_to_patch.")
    if patch_attention.shape[-1] != latent_to_patch.shape[-1]:
        raise ValueError(
            "Patch count mismatch: "
            f"attention={patch_attention.shape[-1]}, mapping={latent_to_patch.shape[-1]}."
        )
    patch_to_latent = latent_to_patch.float().transpose(1, 2)
    patch_to_latent = patch_to_latent / patch_to_latent.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    return torch.einsum("bhap,bpm->bham", patch_attention.float(), patch_to_latent)


def copy_head_attention_to_spatial(
    first_frame_attention: torch.Tensor,
    *,
    mode: str,
    spatial_len: int,
    video_grid_hw: tuple[int, int],
    head_grid_hw: tuple[int, int],
    omega_grid_hw: tuple[int, int],
    latent_to_patch: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return copied spatial weights and the selected head-video weights."""
    head = extract_head_grid_attention(
        first_frame_attention,
        video_grid_hw=video_grid_hw,
        head_grid_hw=head_grid_hw,
    )
    if mode == "grid":
        expected = head_grid_hw[0] * head_grid_hw[1]
        if spatial_len != expected:
            raise ValueError(
                "Grid-copy requires one spatial token per head-video token: "
                f"spatial_len={spatial_len}, expected={expected}."
            )
        return head, head
    if mode != "perceiver":
        raise ValueError(f"Unknown copy mode: {mode}")
    if latent_to_patch is None:
        raise ValueError("Perceiver-copy requires latent_to_patch attention.")
    if latent_to_patch.shape[1] != spatial_len:
        raise ValueError(
            f"Perceiver latents={latent_to_patch.shape[1]} != spatial_len={spatial_len}."
        )
    patch = resize_attention_2d_mass_preserving(
        head,
        source_hw=head_grid_hw,
        target_hw=omega_grid_hw,
    )
    spatial = patch_attention_to_perceiver_latents(patch, latent_to_patch)
    return spatial, head


def upgrade_mot_to_action_spatial_copy(
    mot: MoT,
    *,
    mode: str,
    video_grid_hw: tuple[int, int],
    head_grid_hw: tuple[int, int],
    omega_grid_hw: tuple[int, int],
    copy_scale: float = 1.0,
) -> MoT:
    """Upgrade only one MoT instance; existing models remain untouched."""
    if mode not in {"perceiver", "grid"}:
        raise ValueError(f"mode must be perceiver or grid, got {mode!r}")
    if copy_scale < 0.0:
        raise ValueError(f"copy_scale must be non-negative, got {copy_scale}")
    mot.__class__ = MoTActionSpatialCopy
    mot.as_copy_mode = mode
    mot.as_copy_video_grid_hw = tuple(int(v) for v in video_grid_hw)
    mot.as_copy_head_grid_hw = tuple(int(v) for v in head_grid_hw)
    mot.as_copy_omega_grid_hw = tuple(int(v) for v in omega_grid_hw)
    mot.as_copy_scale = float(copy_scale)
    mot._as_copy_layout = None
    mot._as_copy_l2p = None
    mot._as_copy_last_metrics = {}
    logger.info(
        "MoTActionSpatialCopy: mode=%s video=%s head=%s omega=%s scale=%.3f",
        mode,
        mot.as_copy_video_grid_hw,
        mot.as_copy_head_grid_hw,
        mot.as_copy_omega_grid_hw,
        mot.as_copy_scale,
    )
    return mot


class MoTActionSpatialCopy(MoT):
    """MoT whose action-to-spatial readout copies action-to-head-video weights."""

    def set_as_copy_layout(
        self,
        *,
        video_len: int,
        spatial_curr_len: int,
        spatial_future_len: int,
        action_len: int,
        first_frame_len: int,
        latent_to_patch: Optional[torch.Tensor],
    ) -> None:
        expected_frame = self.as_copy_video_grid_hw[0] * self.as_copy_video_grid_hw[1]
        if int(first_frame_len) != expected_frame:
            raise ValueError(
                "Configured RoboTwin video grid does not match tokens_per_frame: "
                f"{self.as_copy_video_grid_hw}={expected_frame}, got {first_frame_len}."
            )
        self._as_copy_layout = {
            "Sv": int(video_len),
            "Sc": int(spatial_curr_len),
            "Sf": int(spatial_future_len),
            "Sa": int(action_len),
            "Ff": int(first_frame_len),
        }
        self._as_copy_l2p = latent_to_patch

    def _resolve_action_slices(
        self, query_len: int, key_len: int
    ) -> Optional[tuple[slice, slice, slice]]:
        layout = self._as_copy_layout
        if layout is None:
            return None
        sv, sc, sf, sa, ff = (
            layout["Sv"], layout["Sc"], layout["Sf"], layout["Sa"], layout["Ff"]
        )
        total = sv + sc + sf + sa
        if query_len == total and key_len == total:
            return slice(sv + sc + sf, total), slice(0, ff), slice(sv, sv + sc)
        if query_len == sa and key_len == total:
            return slice(0, sa), slice(0, ff), slice(sv, sv + sc)
        return None

    @staticmethod
    def _joint_attention(
        q_action: torch.Tensor,
        k_all: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        num_heads: int,
    ) -> torch.Tensor:
        q_h = rearrange(q_action, "b s (h d) -> b h s d", h=num_heads)
        k_h = rearrange(k_all, "b s (h d) -> b h s d", h=num_heads)
        scores = torch.einsum("bhqd,bhkd->bhqk", q_h.float(), k_h.float())
        scores = scores * (q_h.shape[-1] ** -0.5)
        mask = action_mask.to(device=scores.device, dtype=torch.bool)
        while mask.ndim < scores.ndim:
            mask = mask.unsqueeze(0)
        mask = mask.expand_as(scores)
        if bool((~mask.any(dim=-1)).any().item()):
            raise ValueError("Action-spatial copy received an action row with no visible keys.")
        return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)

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
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None:
            return base
        action_q, first_video_k, spatial_k = slices
        action_mask = attention_mask[action_q] if q_cat.shape[1] == k_cat.shape[1] else attention_mask
        joint = self._joint_attention(
            q_cat[:, action_q], k_cat, action_mask, num_heads=self.num_heads
        )
        copied, head = copy_head_attention_to_spatial(
            joint[..., first_video_k],
            mode=self.as_copy_mode,
            spatial_len=spatial_k.stop - spatial_k.start,
            video_grid_hw=self.as_copy_video_grid_hw,
            head_grid_hw=self.as_copy_head_grid_hw,
            omega_grid_hw=self.as_copy_omega_grid_hw,
            latent_to_patch=self._as_copy_l2p,
        )
        v_h = rearrange(v_cat[:, spatial_k], "b s (h d) -> b h s d", h=self.num_heads)
        copied_out_h = torch.einsum(
            "bhas,bhsd->bhad", copied.to(dtype=v_h.dtype), v_h
        )
        copied_out = rearrange(copied_out_h, "b h s d -> b s (h d)")
        correction = self.as_copy_scale * copied_out
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self,
            mechanism=f"as_copy_{self.as_copy_mode}",
            layer_idx=int(layer_idx),
            receiver="action",
            base=base[:, action_q],
            correction=correction,
            query_mode=query_mode,
        )

        with torch.no_grad():
            if int(layer_idx) == self.num_layers - 1:
                self._as_copy_last_metrics = {
                    "metric_as_copy_head_mass": float(head.float().sum(dim=-1).mean().item()),
                    "metric_as_copy_contribution_rms": float(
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
                            "as_copy_attn_video_head": head.detach(),
                            "as_copy_attn_spatial": copied.detach(),
                            "as_copy_mode": self.as_copy_mode,
                        }
                    )
        return out
