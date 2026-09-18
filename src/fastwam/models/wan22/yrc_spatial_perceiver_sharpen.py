"""Perceiver with temperature / top-k attention — AttnSharpen train variant only.

Does not modify ``yrc_spatial_perceiver``. Weight layout matches
``SpatialPerceiverResampler`` so checkpoints can warm-start.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange, repeat

from .yrc_attn_sharpen import sharpened_softmax
from .yrc_spatial_perceiver import FeedForward, SpatialPerceiverResampler


class PerceiverAttentionSharpen(nn.Module):
    """Cross-attention from latents (Q) to spatial features (KV) with sharpening."""

    def __init__(
        self,
        *,
        dim,
        dim_head=64,
        heads=8,
        attn_temperature: float = 1.0,
        attn_top_k: int = 0,
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.attn_temperature = float(attn_temperature)
        self.attn_top_k = int(attn_top_k)
        inner_dim = dim_head * heads

        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents, return_attn: bool = False):
        x = self.norm_media(x)
        latents = self.norm_latents(latents)

        h = self.heads
        q = self.to_q(latents)
        k, v = self.to_kv(x).chunk(2, dim=-1)

        q = rearrange(q, "b m (h d) -> b h m d", h=h)
        k = rearrange(k, "b n (h d) -> b h n d", h=h)
        v = rearrange(v, "b n (h d) -> b h n d", h=h)

        sim = torch.einsum("b h m d, b h n d -> b h m n", q * self.scale, k)
        use_sharpen = (self.attn_temperature != 1.0) or (self.attn_top_k > 0)
        if use_sharpen:
            attn = sharpened_softmax(
                sim,
                temperature=self.attn_temperature,
                top_k=self.attn_top_k,
            )
        else:
            sim = sim - sim.amax(dim=-1, keepdim=True).detach()
            attn = sim.softmax(dim=-1)

        out = torch.einsum("b h m n, b h n d -> b h m d", attn, v)
        out = rearrange(out, "b h m d -> b m (h d)")
        out = self.to_out(out)
        if return_attn:
            return out, attn.mean(dim=1)
        return out


class SpatialPerceiverResamplerSharpen(SpatialPerceiverResampler):
    """Drop-in replacement of SpatialPerceiverResampler with sharpened cross-attn."""

    def __init__(
        self,
        *,
        dim=2048,
        depth=6,
        dim_head=64,
        heads=8,
        num_latents=64,
        ff_mult=4,
        attn_temperature: float = 1.0,
        attn_top_k: int = 0,
    ):
        # Skip parent layer construction; rebuild with sharpened attention.
        nn.Module.__init__(self)
        self.dim = dim
        self.num_latents = num_latents
        self.attn_temperature = float(attn_temperature)
        self.attn_top_k = int(attn_top_k)

        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PerceiverAttentionSharpen(
                            dim=dim,
                            dim_head=dim_head,
                            heads=heads,
                            attn_temperature=self.attn_temperature,
                            attn_top_k=self.attn_top_k,
                        ),
                        FeedForward(dim=dim, mult=ff_mult),
                    ]
                )
            )
        self.norm = nn.LayerNorm(dim)

    @classmethod
    def from_base_perceiver(
        cls,
        base: SpatialPerceiverResampler,
        *,
        attn_temperature: float = 1.0,
        attn_top_k: int = 0,
    ) -> "SpatialPerceiverResamplerSharpen":
        """Clone architecture + weights from a standard SpatialPerceiverResampler."""
        depth = len(base.layers)
        # Infer heads / dim_head from first attn linear
        attn0 = base.layers[0][0]
        inner = attn0.to_q.out_features
        # Prefer stored attrs if present
        heads = getattr(attn0, "heads", 8)
        dim_head = inner // int(heads)
        mod = cls(
            dim=base.dim,
            depth=depth,
            dim_head=dim_head,
            heads=heads,
            num_latents=base.num_latents,
            attn_temperature=attn_temperature,
            attn_top_k=attn_top_k,
        )
        missing, unexpected = mod.load_state_dict(base.state_dict(), strict=False)
        # bias-free Linears / LN should match; ignore unexpected none
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading sharpened perceiver: {unexpected}")
        # missing only ok if none (architecture match)
        if missing:
            raise RuntimeError(f"Missing keys loading sharpened perceiver: {missing}")
        return mod
