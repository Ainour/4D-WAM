"""Direct position supervision between native MoT video/spatial keys.

The head-video and GridPool spatial streams both use an 8x10 row-major grid.
This module reuses their existing post-RMSNorm/post-RoPE MoT keys: it adds no
cross-modal feature projection and never consumes action-to-video attention.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT

logger = get_logger(__name__)


def make_local_correspondence_target(
    grid_hw: tuple[int, int], sigma: float
) -> torch.Tensor:
    """Return row-normalized 2-D Gaussian correspondence ``[N,N]``."""
    h, w = (int(v) for v in grid_hw)
    if h <= 0 or w <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}.")
    if float(sigma) <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)
    dist2 = (coords[:, None] - coords[None, :]).square().sum(dim=-1)
    target = torch.exp(-dist2 / (2.0 * float(sigma) ** 2))
    return target / target.sum(dim=-1, keepdim=True)


def soft_target_cross_entropy(
    logits: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    target = target.to(device=logits.device, dtype=torch.float32)
    return -(target * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


def upgrade_mot_to_video_spatial_key_alignment(
    mot: MoT,
    *,
    active_layers: Sequence[int],
    head_grid_hw: tuple[int, int],
    video_grid_hw: tuple[int, int],
    temperature: float,
    target_sigma: float,
    detach_video_key: bool,
    gate_init: float,
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    layers = tuple(sorted({int(layer) for layer in active_layers}))
    invalid = [layer for layer in layers if layer < 0 or layer >= mot.num_layers]
    if not layers or invalid:
        raise ValueError(
            f"active_layers must be non-empty and within [0,{mot.num_layers}); got {layers}."
        )
    head_grid_hw = tuple(int(v) for v in head_grid_hw)
    video_grid_hw = tuple(int(v) for v in video_grid_hw)
    if head_grid_hw[1] != video_grid_hw[1] or head_grid_hw[0] > video_grid_hw[0]:
        raise ValueError(
            "Head grid must be the full-width top region of video; "
            f"video={video_grid_hw}, head={head_grid_hw}."
        )
    if float(temperature) <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if "spatial" not in mot.mixtures:
        raise ValueError("Video-spatial key alignment requires a spatial expert.")

    mot.__class__ = MoTVideoSpatialKeyAlignment
    mot.vska_active_layers = frozenset(layers)
    mot.vska_head_grid_hw = head_grid_hw
    mot.vska_video_grid_hw = video_grid_hw
    mot.vska_temperature = float(temperature)
    mot.vska_detach_video_key = bool(detach_video_key)
    mot.register_buffer(
        "vska_target",
        make_local_correspondence_target(head_grid_hw, target_sigma),
        persistent=True,
    )
    mot.vska_layer_gate = nn.ParameterDict(
        {
            str(layer): nn.Parameter(
                torch.full(
                    (mot.num_heads,), float(gate_init), device=device, dtype=dtype
                )
            )
            for layer in layers
        }
    )
    mot._vska_layout = None
    mot._vska_losses = []
    mot._vska_last_metrics = {}
    logger.info(
        "VideoSpatialKeyAlignment: layers=%s grid=%s temperature=%.3f "
        "sigma=%.3f detach_video=%s gate_init=%.3f",
        layers,
        head_grid_hw,
        temperature,
        target_sigma,
        detach_video_key,
        gate_init,
    )
    return mot


class MoTVideoSpatialKeyAlignment(MoT):
    """MoT with supervised positional V/S keys and action-only key refinement."""

    vska_layer_gate: nn.ParameterDict

    def set_vs_key_alignment_layout(
        self,
        *,
        video_len: int,
        spatial_curr_len: int,
        spatial_future_len: int,
        action_len: int,
        first_frame_len: int,
    ) -> None:
        expected_frame = self.vska_video_grid_hw[0] * self.vska_video_grid_hw[1]
        expected_head = self.vska_head_grid_hw[0] * self.vska_head_grid_hw[1]
        if int(first_frame_len) != expected_frame:
            raise ValueError(
                f"Configured video grid requires {expected_frame} first-frame tokens, "
                f"got {first_frame_len}."
            )
        if int(spatial_curr_len) != expected_head:
            raise ValueError(
                f"Direct V/S correspondence requires {expected_head} spatial-current "
                f"tokens, got {spatial_curr_len}."
            )
        self._vska_layout = {
            "video": int(video_len),
            "spatial_curr": int(spatial_curr_len),
            "spatial_future": int(spatial_future_len),
            "action": int(action_len),
            "first_frame": int(first_frame_len),
        }
        self._vska_losses = []
        self._vska_last_metrics = {}

    def pop_vs_key_alignment_loss(self) -> Optional[torch.Tensor]:
        if not self._vska_losses:
            return None
        loss = torch.stack(self._vska_losses).mean()
        self._vska_losses = []
        return loss

    @staticmethod
    def _named_slices(names, lengths) -> dict[str, slice]:
        if names is None or lengths is None or len(names) != len(lengths):
            return {}
        result = {}
        offset = 0
        for name, length in zip(names, lengths):
            length = int(length)
            result[str(name)] = slice(offset, offset + length)
            offset += length
        return result

    def _resolve_regions(
        self,
        *,
        q_len: int,
        k_len: int,
        expert_order,
        seq_lens,
        query_mode: str,
        key_expert_order,
        key_seq_lens,
    ) -> Optional[tuple[slice, slice, slice]]:
        layout = self._vska_layout
        if layout is None:
            return None
        if query_mode == "action_only":
            action_q = slice(0, q_len)
            key_slices = self._named_slices(key_expert_order, key_seq_lens)
        else:
            query_slices = self._named_slices(expert_order, seq_lens)
            action_q = query_slices.get("action")
            key_slices = query_slices
            if action_q is None:
                return None
        video = key_slices.get("video")
        spatial = key_slices.get("spatial")
        if video is None or spatial is None:
            return None
        head_n = self.vska_head_grid_hw[0] * self.vska_head_grid_hw[1]
        video_head = slice(video.start, video.start + head_n)
        spatial_curr = slice(
            spatial.start, spatial.start + int(layout["spatial_curr"])
        )
        if action_q.stop > q_len or video_head.stop > k_len or spatial_curr.stop > k_len:
            raise ValueError("Resolved V/S/action slices exceed attention tensor bounds.")
        return action_q, video_head, spatial_curr

    def _attention_rows(
        self,
        q_action: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_h = rearrange(q_action, "b s (h d) -> b h s d", h=self.num_heads)
        k_h = rearrange(k_all, "b s (h d) -> b h s d", h=self.num_heads)
        v_h = rearrange(v_all, "b s (h d) -> b h s d", h=self.num_heads)
        scores = torch.einsum("bhqd,bhkd->bhqk", q_h.float(), k_h.float())
        scores = scores * (q_h.shape[-1] ** -0.5)
        mask = action_mask.to(device=scores.device, dtype=torch.bool)
        while mask.ndim < scores.ndim:
            mask = mask.unsqueeze(0)
        mask = mask.expand_as(scores)
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        output = torch.einsum("bhqk,bhkd->bhqd", weights.to(v_h.dtype), v_h)
        return rearrange(output, "b h s d -> b s (h d)"), weights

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
        if int(layer_idx) not in self.vska_active_layers:
            return base
        regions = self._resolve_regions(
            q_len=q_cat.shape[1],
            k_len=k_cat.shape[1],
            expert_order=expert_order,
            seq_lens=seq_lens,
            query_mode=query_mode,
            key_expert_order=key_expert_order,
            key_seq_lens=key_seq_lens,
        )
        if regions is None:
            return base
        action_q, video_head, spatial_curr = regions

        video_key = rearrange(
            k_cat[:, video_head], "b s (h d) -> b h s d", h=self.num_heads
        )
        spatial_key = rearrange(
            k_cat[:, spatial_curr], "b s (h d) -> b h s d", h=self.num_heads
        )
        teacher_key = video_key.detach() if self.vska_detach_video_key else video_key
        similarity = torch.einsum(
            "bhid,bhjd->bhij",
            F.normalize(teacher_key.float(), dim=-1),
            F.normalize(spatial_key.float(), dim=-1),
        ) / self.vska_temperature

        if self.training:
            target = self.vska_target
            target_reverse = target.t()
            target_reverse = target_reverse / target_reverse.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)
            loss_vs = 0.5 * (
                soft_target_cross_entropy(similarity, target)
                + soft_target_cross_entropy(
                    similarity.transpose(-1, -2), target_reverse
                )
            )
            self._vska_losses.append(loss_vs)

        gate = torch.tanh(self.vska_layer_gate[str(int(layer_idx))]).view(
            1, self.num_heads, 1, 1
        )
        effective_spatial_key = spatial_key + gate * (teacher_key - spatial_key)
        k_effective = k_cat.clone()
        k_effective[:, spatial_curr] = rearrange(
            effective_spatial_key.to(dtype=k_cat.dtype),
            "b h s d -> b s (h d)",
        )

        action_mask = (
            attention_mask[action_q]
            if q_cat.shape[1] == k_cat.shape[1]
            else attention_mask
        )
        native_action, native_weights = self._attention_rows(
            q_cat[:, action_q], k_cat, v_cat, action_mask
        )
        effective_action, effective_weights = self._attention_rows(
            q_cat[:, action_q], k_effective, v_cat, action_mask
        )
        correction = effective_action - native_action
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self,
            mechanism="vs_key_alignment",
            layer_idx=int(layer_idx),
            receiver="action",
            base=base[:, action_q],
            correction=correction,
            query_mode=query_mode,
        )

        with torch.no_grad():
            target = self.vska_target.to(device=similarity.device)
            diagonal_mass = torch.diagonal(
                similarity.softmax(dim=-1), dim1=-2, dim2=-1
            ).mean()
            spatial_mass_native = native_weights[..., spatial_curr].sum(dim=-1).mean()
            spatial_mass_effective = effective_weights[..., spatial_curr].sum(dim=-1).mean()
            self._vska_last_metrics = {
                "metric_vska_gate_abs": float(gate.float().abs().mean().item()),
                "metric_vska_diagonal_mass": float(diagonal_mass.item()),
                "metric_vska_target_diagonal_mass": float(
                    torch.diagonal(target).mean().item()
                ),
                "metric_vska_spatial_mass_native": float(spatial_mass_native.item()),
                "metric_vska_spatial_mass_effective": float(spatial_mass_effective.item()),
                "metric_vska_correction_rms": float(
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
                            "vska_correspondence": similarity.softmax(dim=-1).detach(),
                            "vska_target": target.detach(),
                            "vska_gate": gate.detach(),
                            "vska_attn_spatial_native": native_weights[
                                ..., spatial_curr
                            ].detach(),
                            "vska_attn_spatial_effective": effective_weights[
                                ..., spatial_curr
                            ].detach(),
                        }
                    )
        return out
