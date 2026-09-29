"""Isolated complementary video/raw-Omega attention modules.

This file deliberately does not patch the stock MoT or Perceiver classes.  It
is used only by the ``future_complementary_omega`` model variant.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .yrc_mot import MoT


class SpatialGridPoolResampler(nn.Module):
    """Geometry-preserving 2-D pooling of raw Omega patch features.

    Unlike the Perceiver resampler, this module has no learned latent queries:
    every output token corresponds to a fixed 2-D region of the original Omega
    grid.  ``return_attn`` returns that exact coarse-to-raw assignment so the
    existing attention visualizer can project coarse attention back to patches.
    """

    def __init__(
        self,
        *,
        dim: int = 2048,
        input_grid_hw: tuple[int, int] = (24, 32),
        output_grid_hw: tuple[int, int] = (8, 10),
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.input_grid_hw = tuple(int(v) for v in input_grid_hw)
        self.output_grid_hw = tuple(int(v) for v in output_grid_hw)
        if len(self.input_grid_hw) != 2 or len(self.output_grid_hw) != 2:
            raise ValueError("input_grid_hw and output_grid_hw must each contain exactly two values.")
        if min(*self.input_grid_hw, *self.output_grid_hw) <= 0:
            raise ValueError("All input/output grid dimensions must be positive.")
        if any(o > i for o, i in zip(self.output_grid_hw, self.input_grid_hw)):
            raise ValueError("output_grid_hw must not upsample the raw Omega grid.")
        self.num_latents = self.output_grid_hw[0] * self.output_grid_hw[1]
        self.norm = nn.LayerNorm(self.dim) if use_norm else nn.Identity()
        self.register_buffer(
            "_coarse_to_raw",
            self._make_assignment(self.input_grid_hw, self.output_grid_hw),
            persistent=False,
        )

    @staticmethod
    def _make_assignment(
        input_hw: tuple[int, int], output_hw: tuple[int, int]
    ) -> torch.Tensor:
        """Match PyTorch adaptive-average-pool bins, including overlap."""
        hi, wi = input_hw
        ho, wo = output_hw
        assignment = torch.zeros(ho * wo, hi * wi, dtype=torch.float32)
        for oy in range(ho):
            y0 = math.floor(oy * hi / ho)
            y1 = math.ceil((oy + 1) * hi / ho)
            for ox in range(wo):
                x0 = math.floor(ox * wi / wo)
                x1 = math.ceil((ox + 1) * wi / wo)
                weight = 1.0 / float((y1 - y0) * (x1 - x0))
                row = oy * wo + ox
                for iy in range(y0, y1):
                    assignment[row, iy * wi + x0 : iy * wi + x1] = weight
        return assignment

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        if x.ndim != 3:
            raise ValueError(f"Expected raw Omega [B,N,D], got {tuple(x.shape)}")
        hi, wi = self.input_grid_hw
        if x.shape[1] != hi * wi:
            raise ValueError(
                "Raw Omega token count does not match configured 2-D grid: "
                f"N={x.shape[1]} vs {hi}x{wi}={hi * wi}. "
                "Set complementary_omega_input_hw explicitly; do not silently use 1-D interpolation."
            )
        if x.shape[2] != self.dim:
            raise ValueError(f"Raw Omega feature dim is {x.shape[2]}, expected {self.dim}.")
        dtype = next(self.norm.parameters()).dtype if isinstance(self.norm, nn.LayerNorm) else x.dtype
        x = x.to(device=self._coarse_to_raw.device, dtype=dtype)
        grid = rearrange(x, "b (h w) d -> b d h w", h=hi, w=wi)
        pooled = F.adaptive_avg_pool2d(grid, self.output_grid_hw)
        pooled = rearrange(pooled, "b d h w -> b (h w) d")
        pooled = self.norm(pooled)
        if not return_attn:
            return pooled
        mapping = self._coarse_to_raw.to(device=x.device, dtype=x.dtype)
        return pooled, mapping.unsqueeze(0).expand(x.shape[0], -1, -1)


class ComplementaryBranchFusion(nn.Module):
    """Per-head, per-action-token reliability gates with zero-init correction."""

    def __init__(self, head_dim: int, dropout_p: float = 0.1) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.dropout_p = float(dropout_p)
        if not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout_p must be in [0, 1), got {self.dropout_p}.")
        self.gate = nn.Sequential(
            nn.LayerNorm(3 * self.head_dim),
            nn.Linear(3 * self.head_dim, 2),
        )
        self.branch_out = nn.Linear(2 * self.head_dim, self.head_dim, bias=False)
        # The complementary correction itself is an exact no-op at construction.
        # (The new model's raw-grid spatial encoder is intentionally different.)
        nn.init.zeros_(self.branch_out.weight)

    @staticmethod
    def _read(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = q.shape[-1] ** -0.5
        logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
        attn = torch.softmax(logits, dim=-1).to(dtype=v.dtype)
        return torch.einsum("bhqk,bhkd->bhqd", attn, v), attn

    def forward(
        self,
        q: torch.Tensor,
        k_video: torch.Tensor,
        v_video: torch.Tensor,
        k_spatial: torch.Tensor,
        v_spatial: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out_v, attn_v = self._read(q, k_video, v_video)
        out_s, attn_s = self._read(q, k_spatial, v_spatial)
        gates = torch.sigmoid(self.gate(torch.cat([q, out_v, out_s], dim=-1)))

        if self.training and self.dropout_p > 0.0:
            # Modality dropout is batch-wise and independent.  It prevents the
            # learned correction from permanently collapsing onto one expert.
            shape = (q.shape[0], 1, 1)
            keep_v = (torch.rand(shape, device=q.device) >= self.dropout_p).to(gates.dtype)
            keep_s = (torch.rand(shape, device=q.device) >= self.dropout_p).to(gates.dtype)
            gates = gates * torch.stack([keep_v, keep_s], dim=-1)

        correction = self.branch_out(
            torch.cat([gates[..., 0:1] * out_v, gates[..., 1:2] * out_s], dim=-1)
        )
        return correction, {
            "gate_video": gates[..., 0],
            "gate_spatial": gates[..., 1],
            "attn_video": attn_v,
            "attn_spatial": attn_s,
        }


def upgrade_mot_to_complementary_omega(
    mot: MoT,
    *,
    dropout_p: float,
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    """Upgrade only this model instance; the global ``MoT`` class is untouched."""
    mot.__class__ = MoTComplementaryOmega
    mot._co_layout = None
    mot._co_layer_counter = 0
    mot._co_last_metrics = {}
    mot.complementary_fusion = nn.ModuleList(
        [
            ComplementaryBranchFusion(mot.attn_head_dim, dropout_p=dropout_p)
            for _ in range(mot.num_layers)
        ]
    ).to(device=device, dtype=dtype)
    return mot


class MoTComplementaryOmega(MoT):
    """Stock mixed attention plus independent video/spatial action readouts.

    The stock result is retained as a checkpoint-compatible base.  A learned,
    zero-initialized signed correction is formed from separately-normalized
    A->V and A->S readouts.  Video never supplies spatial attention weights.
    """

    complementary_fusion: nn.ModuleList

    def set_complementary_layout(
        self,
        *,
        video_len: int,
        spatial_curr_len: int,
        spatial_future_len: int,
        action_len: int,
        first_frame_len: int,
    ) -> None:
        self._co_layout = {
            "Sv": int(video_len),
            "Sc": int(spatial_curr_len),
            "Sf": int(spatial_future_len),
            "Sa": int(action_len),
            "Ff": min(int(first_frame_len), int(video_len)),
        }

    def _reset_co_counter(self) -> None:
        self._co_layer_counter = 0

    def forward(self, *args, **kwargs):
        self._reset_co_counter()
        return MoT.forward(self, *args, **kwargs)

    def prefill_video_spatial_cache(self, *args, **kwargs):
        self._reset_co_counter()
        return MoT.prefill_video_spatial_cache(self, *args, **kwargs)

    def forward_action_with_video_cache(self, *args, **kwargs):
        self._reset_co_counter()
        return MoT.forward_action_with_video_cache(self, *args, **kwargs)

    def _resolve_action_slices(
        self, q_len: int, k_len: int
    ) -> Optional[tuple[slice, slice, slice]]:
        layout = self._co_layout
        if layout is None:
            return None
        sv, sc, sf, sa, ff = (
            layout["Sv"], layout["Sc"], layout["Sf"], layout["Sa"], layout["Ff"]
        )
        total = sv + sc + sf + sa
        if q_len == total and k_len == total:
            return slice(sv + sc + sf, total), slice(0, ff), slice(sv, sv + sc)
        # Cached inference has action-only Q and [video|spatial_curr|spatial_future|action] K/V.
        if q_len == sa and k_len == total:
            return slice(0, sa), slice(0, ff), slice(sv, sv + sc)
        return None

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del args
        layer_arg = kwargs.get("layer_idx")
        if layer_arg is None:
            layer_idx = int(self._co_layer_counter)
            self._co_layer_counter = layer_idx + 1
        else:
            layer_idx = int(layer_arg)

        base = MoT._mixed_attention(
            self, q_cat, k_cat, v_cat, attention_mask, **kwargs
        )
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None or not (0 <= layer_idx < len(self.complementary_fusion)):
            return base
        action_q, video_k, spatial_k = slices
        if video_k.stop <= video_k.start or spatial_k.stop <= spatial_k.start:
            return base

        q_h = rearrange(q_cat[:, action_q], "b s (h d) -> b h s d", h=self.num_heads)
        k_h = rearrange(k_cat, "b s (h d) -> b h s d", h=self.num_heads)
        v_h = rearrange(v_cat, "b s (h d) -> b h s d", h=self.num_heads)
        correction_h, info = self.complementary_fusion[layer_idx](
            q_h,
            k_h[:, :, video_k],
            v_h[:, :, video_k],
            k_h[:, :, spatial_k],
            v_h[:, :, spatial_k],
        )
        correction = rearrange(correction_h, "b h s d -> b s (h d)")
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        with torch.no_grad():
            # Avoid a GPU sync at every layer; training logs use the final layer.
            if layer_idx == len(self.complementary_fusion) - 1:
                self._co_last_metrics = {
                    "metric_co_gate_video": float(info["gate_video"].float().mean().item()),
                    "metric_co_gate_spatial": float(info["gate_spatial"].float().mean().item()),
                    "metric_co_correction_rms": float(
                        correction.float().square().mean().sqrt().item()
                    ),
                }
            selected_layers = getattr(self, "_record_layers", None)
            should_record = (
                bool(getattr(self, "_record_enabled", False))
                and not self.training
                and (selected_layers is None or layer_idx in selected_layers)
            )
            if should_record:
                # Attach the independent maps to the stock record. Existing
                # visualizers ignore unknown keys, so old collection is unchanged.
                buffer = getattr(self, "_attn_weights_buffer", None)
                if buffer and int(buffer[-1].get("layer_idx", -1)) == layer_idx:
                    buffer[-1].update(
                        {
                            "complementary_gate_video": info["gate_video"].detach(),
                            "complementary_gate_spatial": info["gate_spatial"].detach(),
                            "complementary_attn_video": info["attn_video"].detach(),
                            "complementary_attn_spatial": info["attn_spatial"].detach(),
                        }
                    )
        return out
