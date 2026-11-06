"""Geometry modulators adapted from GeoHAT / VGDP papers for FastWAM MoT.

Neither paper released usable training code at the time of writing:
  - GeoHAT (arxiv:2606.13394): github.com/XiangyuZhu0995/GeoHAT — TODO only
  - VGDP / DIPOLE (arxiv:2511.22445): no official repo found

We map the published mechanisms onto FastWAM streams:
  video  ≈ RGB / semantic tokens (Wan first-frame)
  spatial ≈ geometry tokens (VGGT → Perceiver latents)

GeoHAT idea: Fourier-ish geometry encoding + reliability gate + residual inject
into semantic tokens ("geometry only where reliable").

VGDP idea: modality-wise dropout + light bidirectional cross-attn so neither
RGB nor geometry can collapse alone ("complementarity-aware fusion").
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _align_len(src: torch.Tensor, tgt_len: int) -> torch.Tensor:
    """src [B,N,D] → [B,tgt_len,D] via linear interpolate on token axis."""
    if src.shape[1] == tgt_len:
        return src
    return F.interpolate(
        src.transpose(1, 2), size=int(tgt_len), mode="linear", align_corners=False
    ).transpose(1, 2)


def fourier_position_features(num_tokens: int, num_bands: int, device, dtype) -> torch.Tensor:
    """1D token-index Fourier features [1,N,2*num_bands] (PointMap proxy without XYZ)."""
    n = int(num_tokens)
    b = int(num_bands)
    idx = torch.linspace(0.0, 1.0, n, device=device, dtype=dtype).unsqueeze(-1)  # [N,1]
    freqs = (2.0 ** torch.arange(b, device=device, dtype=dtype)) * math.pi
    ang = idx * freqs.unsqueeze(0)  # [N,B]
    feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [N,2B]
    return feat.unsqueeze(0)  # [1,N,2B]


class GeoHATGatedFusion(nn.Module):
    """Reliability-aware gated inject of geometry into first-frame video tokens.

    Paper: GeoHAT — Fourier geometry + per-token gate modulated by depth confidence.
    Here: spatial latents are the geometry stream; reliability is predicted from
    geometry features (no external depth map required).
    """

    def __init__(
        self,
        video_dim: int,
        spatial_dim: int,
        fourier_bands: int = 8,
        gate_hidden: int = 256,
    ):
        super().__init__()
        self.video_dim = int(video_dim)
        self.spatial_dim = int(spatial_dim)
        self.fourier_bands = int(fourier_bands)
        fourier_dim = 2 * self.fourier_bands

        self.geo_proj = nn.Linear(self.spatial_dim + fourier_dim, self.video_dim)
        self.reliability = nn.Sequential(
            nn.Linear(self.spatial_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * self.video_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.video_dim),
        )
        # Start near "no injection" so warm-start from anticollapse stays stable.
        nn.init.zeros_(self.geo_proj.weight)
        nn.init.zeros_(self.geo_proj.bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        # reliability ≈ 0.5 at init
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)

    def forward(
        self,
        video_tokens: torch.Tensor,
        spatial_curr: torch.Tensor,
        tokens_per_frame: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ff = min(int(tokens_per_frame), int(video_tokens.shape[1]))
        video_ff = video_tokens[:, :ff]
        geo = _align_len(spatial_curr, ff)
        fourier = fourier_position_features(
            ff, self.fourier_bands, device=geo.device, dtype=geo.dtype
        ).expand(geo.shape[0], -1, -1)
        geo_h = self.geo_proj(torch.cat([geo, fourier], dim=-1))
        rel = torch.sigmoid(self.reliability(geo))  # [B,ff,1]
        g = torch.sigmoid(self.gate(torch.cat([video_ff, geo_h], dim=-1)))
        delta = g * rel * geo_h
        out = video_tokens.clone()
        out[:, :ff] = video_ff + delta
        return out, spatial_curr


class VGDPComplementarityFusion(nn.Module):
    """Modality dropout + bidirectional cross-attn between video and spatial.

    Paper: VGDP — Complementarity-Aware Fusion (modality-wise dropout p≈0.2,
    then light bi-directional cross-attention). Mapped to Wan first-frame video
    vs VGGT-Perceiver spatial latents.
    """

    def __init__(
        self,
        video_dim: int,
        spatial_dim: int,
        num_heads: int = 8,
        dropout_p: float = 0.2,
        shared_dim: int = 512,
    ):
        super().__init__()
        self.video_dim = int(video_dim)
        self.spatial_dim = int(spatial_dim)
        self.dropout_p = float(dropout_p)
        self.shared_dim = int(shared_dim)

        self.v_in = nn.Linear(self.video_dim, self.shared_dim)
        self.s_in = nn.Linear(self.spatial_dim, self.shared_dim)
        self.v_out = nn.Linear(self.shared_dim, self.video_dim)
        self.s_out = nn.Linear(self.shared_dim, self.spatial_dim)

        heads = int(num_heads)
        while heads > 1 and self.shared_dim % heads != 0:
            heads -= 1
        self.v_from_s = nn.MultiheadAttention(
            self.shared_dim, heads, batch_first=True, dropout=0.0
        )
        self.s_from_v = nn.MultiheadAttention(
            self.shared_dim, heads, batch_first=True, dropout=0.0
        )
        # Residual path near identity at init.
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)
        nn.init.zeros_(self.s_out.weight)
        nn.init.zeros_(self.s_out.bias)

    def _modality_dropout(
        self, v: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (not self.training) or self.dropout_p <= 0:
            return v, s
        # With prob p: drop RGB (video) OR drop geometry (spatial), exclusive.
        u = torch.rand((), device=v.device).item()
        if u < self.dropout_p * 0.5:
            v = torch.zeros_like(v)
        elif u < self.dropout_p:
            s = torch.zeros_like(s)
        return v, s

    def forward(
        self,
        video_tokens: torch.Tensor,
        spatial_curr: torch.Tensor,
        tokens_per_frame: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ff = min(int(tokens_per_frame), int(video_tokens.shape[1]))
        v = self.v_in(video_tokens[:, :ff])
        # Keep spatial length; cross-attn handles different lengths.
        s = self.s_in(spatial_curr)
        v, s = self._modality_dropout(v, s)

        v2, _ = self.v_from_s(v, s, s, need_weights=False)
        s2, _ = self.s_from_v(s, v, v, need_weights=False)
        v = v + v2
        s = s + s2

        out_v = video_tokens.clone()
        out_v[:, :ff] = video_tokens[:, :ff] + self.v_out(v)
        out_s = spatial_curr + self.s_out(s)
        return out_v, out_s
