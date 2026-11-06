"""Video-guided readout of current-frame raw VGGT-Omega features.

The action-to-head-video distribution supplies ``where``.  A fixed 2-D
coarse-to-raw assignment transports that distribution from the RoboTwin head
grid to the raw Omega patch grid, whose projected values supply ``what``.
No Omega key or action-to-Omega softmax is introduced.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_complementary_omega import SpatialGridPoolResampler
from .yrc_mot import MoT

logger = get_logger(__name__)


def head_to_raw_attention(
    head_attention: torch.Tensor,
    assignment: torch.Tensor,
) -> torch.Tensor:
    """Transport ``[..., Hc*Wc]`` head mass to ``[..., Hr*Wr]`` raw patches."""
    if head_attention.shape[-1] != assignment.shape[0]:
        raise ValueError(
            "Head attention and assignment disagree: "
            f"{head_attention.shape[-1]} vs {assignment.shape[0]}."
        )
    head = head_attention.float()
    head_mass = head.sum(dim=-1, keepdim=True)
    conditional = head / head_mass.clamp_min(1e-8)
    raw = torch.einsum("...m,mn->...n", conditional, assignment.float())
    return raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class VideoGuidedRawOmegaReadout(nn.Module):
    """Project raw Omega values once and read them with head-video weights."""

    def __init__(
        self,
        *,
        omega_dim: int,
        num_heads: int,
        head_dim: int,
        num_layers: int,
        active_layers: Sequence[int],
        omega_grid_hw: tuple[int, int] = (24, 32),
        head_grid_hw: tuple[int, int] = (8, 10),
        gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        layers = tuple(sorted({int(layer) for layer in active_layers}))
        if not layers:
            raise ValueError("active_layers must not be empty.")
        invalid = [layer for layer in layers if layer < 0 or layer >= int(num_layers)]
        if invalid:
            raise ValueError(
                f"active_layers contains invalid indices {invalid}; num_layers={num_layers}."
            )
        self.omega_dim = int(omega_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.active_layers = frozenset(layers)
        self.omega_grid_hw = tuple(int(v) for v in omega_grid_hw)
        self.head_grid_hw = tuple(int(v) for v in head_grid_hw)

        assignment = SpatialGridPoolResampler._make_assignment(
            self.omega_grid_hw, self.head_grid_hw
        )
        self.register_buffer("head_to_raw", assignment, persistent=False)
        self.raw_norm = nn.LayerNorm(self.omega_dim)
        self.to_value = nn.Linear(
            self.omega_dim, self.num_heads * self.head_dim, bias=False
        )
        self.layer_out = nn.ModuleDict()
        self.layer_gate = nn.ParameterDict()
        for layer in layers:
            projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
            with torch.no_grad():
                projection.weight.copy_(torch.eye(self.head_dim))
            self.layer_out[str(layer)] = projection
            self.layer_gate[str(layer)] = nn.Parameter(
                torch.tensor(float(gate_init), dtype=torch.float32)
            )

    @property
    def num_raw_tokens(self) -> int:
        return self.omega_grid_hw[0] * self.omega_grid_hw[1]

    def encode(self, raw_omega: torch.Tensor) -> torch.Tensor:
        """Return projected values ``[B,H,768,Dh]`` for one observation."""
        if raw_omega.ndim != 3:
            raise ValueError(
                f"raw_omega must be [B,N,D], got {tuple(raw_omega.shape)}."
            )
        expected = (self.num_raw_tokens, self.omega_dim)
        if tuple(raw_omega.shape[1:]) != expected:
            raise ValueError(
                "raw_omega shape mismatch: "
                f"got {tuple(raw_omega.shape)}, expected [B,{expected[0]},{expected[1]}]."
            )
        raw = self.raw_norm(raw_omega.to(dtype=self.raw_norm.weight.dtype))
        value = self.to_value(raw)
        return rearrange(value, "b n (h d) -> b h n d", h=self.num_heads)

    def read(
        self,
        *,
        layer_idx: int,
        head_attention: torch.Tensor,
        raw_value: torch.Tensor,
        routing_mass: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return correction ``[B,H,A,Dh]`` and transported raw attention."""
        if int(layer_idx) not in self.active_layers:
            raise ValueError(f"Layer {layer_idx} is not active for this readout.")
        raw_attention = head_to_raw_attention(
            head_attention, self.head_to_raw.to(device=head_attention.device)
        )
        readout = torch.einsum(
            "bhan,bhnd->bhad",
            raw_attention.to(dtype=raw_value.dtype),
            raw_value,
        )
        projected = self.layer_out[str(int(layer_idx))](readout)
        gate = torch.tanh(self.layer_gate[str(int(layer_idx))]).to(projected.dtype)
        correction = gate * routing_mass.to(projected.dtype) * projected
        return correction, raw_attention


def upgrade_mot_to_video_guided_raw_omega(
    mot: MoT,
    *,
    omega_dim: int,
    omega_grid_hw: tuple[int, int],
    video_grid_hw: tuple[int, int],
    head_grid_hw: tuple[int, int],
    active_layers: Sequence[int],
    preserve_spatial_mass: bool,
    detach_video_attention: bool,
    detach_routing_mass: bool,
    gate_init: float,
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    """Upgrade one MoT instance; no shared class or historical variant changes."""
    video_grid_hw = tuple(int(v) for v in video_grid_hw)
    head_grid_hw = tuple(int(v) for v in head_grid_hw)
    if head_grid_hw[1] != video_grid_hw[1] or head_grid_hw[0] > video_grid_hw[0]:
        raise ValueError(
            "Head grid must be the full-width top region of the video grid; "
            f"video={video_grid_hw}, head={head_grid_hw}."
        )
    if preserve_spatial_mass and "spatial" not in mot.mixtures:
        raise ValueError("preserve_spatial_mass requires a spatial MoT expert.")

    mot.__class__ = MoTVideoGuidedRawOmega
    mot.video_guided_raw_omega = VideoGuidedRawOmegaReadout(
        omega_dim=int(omega_dim),
        num_heads=mot.num_heads,
        head_dim=mot.attn_head_dim,
        num_layers=mot.num_layers,
        active_layers=active_layers,
        omega_grid_hw=omega_grid_hw,
        head_grid_hw=head_grid_hw,
        gate_init=gate_init,
    ).to(device=device, dtype=dtype)
    mot.vgro_video_grid_hw = video_grid_hw
    mot.vgro_head_grid_hw = head_grid_hw
    mot.vgro_preserve_spatial_mass = bool(preserve_spatial_mass)
    mot.vgro_detach_video_attention = bool(detach_video_attention)
    mot.vgro_detach_routing_mass = bool(detach_routing_mass)
    mot._vgro_raw_omega = None
    mot._vgro_raw_value = None
    mot._vgro_last_metrics = {}
    logger.info(
        "VideoGuidedRawOmega: layers=%s video=%s head=%s omega=%s "
        "routing_mass=%s gate_init=%.3f",
        sorted(mot.video_guided_raw_omega.active_layers),
        video_grid_hw,
        head_grid_hw,
        omega_grid_hw,
        "spatial" if preserve_spatial_mass else "head_video",
        gate_init,
    )
    return mot


class MoTVideoGuidedRawOmega(MoT):
    """Stock MoT plus a selected-layer video-guided raw-Omega correction."""

    video_guided_raw_omega: VideoGuidedRawOmegaReadout

    def set_raw_omega(self, raw_omega: torch.Tensor) -> None:
        self._vgro_raw_omega = raw_omega
        self._vgro_raw_value = None

    def clear_raw_omega(self) -> None:
        self._vgro_raw_omega = None
        self._vgro_raw_value = None

    def _raw_value(self) -> Optional[torch.Tensor]:
        if self._vgro_raw_omega is None:
            return None
        if self._vgro_raw_value is None:
            self._vgro_raw_value = self.video_guided_raw_omega.encode(
                self._vgro_raw_omega
            )
        return self._vgro_raw_value

    @staticmethod
    def _named_slices(
        names: Optional[Sequence[str]], lengths: Optional[Sequence[int]]
    ) -> dict[str, slice]:
        if names is None or lengths is None or len(names) != len(lengths):
            return {}
        result: dict[str, slice] = {}
        offset = 0
        for name, length in zip(names, lengths):
            length = int(length)
            result[str(name)] = slice(offset, offset + length)
            offset += length
        return result

    def _resolve_action_regions(
        self,
        *,
        q_len: int,
        k_len: int,
        expert_order: Optional[Sequence[str]],
        seq_lens: Optional[Sequence[int]],
        query_mode: str,
        key_expert_order: Optional[Sequence[str]],
        key_seq_lens: Optional[Sequence[int]],
    ) -> Optional[tuple[slice, slice, Optional[slice]]]:
        if query_mode == "action_only":
            query_action = slice(0, q_len)
            key_slices = self._named_slices(key_expert_order, key_seq_lens)
        else:
            query_slices = self._named_slices(expert_order, seq_lens)
            key_slices = query_slices
            query_action = query_slices.get("action")
            if query_action is None:
                return None
        video = key_slices.get("video")
        if video is None:
            return None
        first_frame_len = self.vgro_video_grid_hw[0] * self.vgro_video_grid_hw[1]
        if video.stop - video.start < first_frame_len:
            raise ValueError(
                "Video sequence is shorter than one configured frame: "
                f"video_len={video.stop-video.start}, frame_len={first_frame_len}."
            )
        first_video = slice(video.start, video.start + first_frame_len)
        spatial = key_slices.get("spatial")
        if query_action.stop > q_len or first_video.stop > k_len:
            raise ValueError("Resolved video/action slices exceed attention tensor bounds.")
        return query_action, first_video, spatial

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
            raise ValueError("Raw-Omega sidecar received an action row with no visible keys.")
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
        if int(layer_idx) not in self.video_guided_raw_omega.active_layers:
            return base
        raw_value = self._raw_value()
        if raw_value is None:
            return base
        regions = self._resolve_action_regions(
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
        action_q, first_video, spatial = regions
        action_mask = (
            attention_mask[action_q]
            if q_cat.shape[1] == k_cat.shape[1]
            else attention_mask
        )
        joint = self._joint_attention(
            q_cat[:, action_q], k_cat, action_mask, num_heads=self.num_heads
        )
        video_h, video_w = self.vgro_video_grid_hw
        head_h, head_w = self.vgro_head_grid_hw
        first = joint[..., first_video].reshape(
            *joint.shape[:-1], video_h, video_w
        )
        head = first[..., :head_h, :head_w].reshape(
            *joint.shape[:-1], head_h * head_w
        )
        head_mass = head.float().sum(dim=-1, keepdim=True)
        if self.vgro_preserve_spatial_mass:
            if spatial is None:
                raise ValueError("Spatial routing mass requested but no spatial keys were found.")
            routing_mass = joint[..., spatial].float().sum(dim=-1, keepdim=True)
        else:
            routing_mass = head_mass
        routed_head = head.detach() if self.vgro_detach_video_attention else head
        if self.vgro_detach_routing_mass:
            routing_mass = routing_mass.detach()
        correction_h, raw_attention = self.video_guided_raw_omega.read(
            layer_idx=int(layer_idx),
            head_attention=routed_head,
            raw_value=raw_value,
            routing_mass=routing_mass,
        )
        correction = rearrange(correction_h, "b h s d -> b s (h d)")
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self,
            mechanism="video_guided_raw_omega",
            layer_idx=int(layer_idx),
            receiver="action",
            base=base[:, action_q],
            correction=correction,
            query_mode=query_mode,
        )

        with torch.no_grad():
            if int(layer_idx) == max(self.video_guided_raw_omega.active_layers):
                gate = torch.tanh(
                    self.video_guided_raw_omega.layer_gate[str(int(layer_idx))]
                )
                self._vgro_last_metrics = {
                    "metric_vgro_gate": float(gate.float().item()),
                    "metric_vgro_head_mass": float(head_mass.mean().item()),
                    "metric_vgro_routing_mass": float(routing_mass.mean().item()),
                    "metric_vgro_correction_rms": float(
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
                            "vgro_attn_video_head": head.detach(),
                            "vgro_attn_omega_raw": raw_attention.detach(),
                            "vgro_routing_mass": routing_mass.detach(),
                            "vgro_gate": torch.tanh(
                                self.video_guided_raw_omega.layer_gate[str(int(layer_idx))]
                            ).detach(),
                        }
                    )
        return out
