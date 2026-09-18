"""AVA-style spatial focusing for FastWAM (standalone, no Seeker).

Recurrent / history state + language → soft per-patch importance over VGGT
tokens before the standard Perceiver. No object annotations.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from einops import repeat

from .yrc_spatial_perceiver import FeedForward, PerceiverAttention, SpatialPerceiverResampler


def _masked_mean(tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return tokens.mean(dim=1)
    m = mask.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class ActiveVisualGate(nn.Module):
    """Soft importance weights over patches from recurrent state + language."""

    def __init__(self, dim: int, hidden_mult: int = 2, score_lo: float = 0.15, score_hi: float = 1.85):
        super().__init__()
        self.dim = int(dim)
        h = hidden_mult * self.dim
        self.patch_norm = nn.LayerNorm(self.dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * self.dim, h),
            nn.SiLU(),
            nn.Linear(h, self.dim),
        )
        self.score = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim // 2),
            nn.SiLU(),
            nn.Linear(self.dim // 2, 1),
        )
        self.register_buffer("score_lo", torch.tensor(float(score_lo)), persistent=False)
        self.register_buffer("score_hi", torch.tensor(float(score_hi)), persistent=False)

    def forward(
        self,
        patches: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        recurrent: torch.Tensor,
    ):
        lang = _masked_mean(context, context_mask)
        cond = self.cond_mlp(torch.cat([lang, recurrent], dim=-1)).unsqueeze(1)
        tokens = self.patch_norm(patches) + cond
        probs = torch.sigmoid(self.score(tokens))
        weights = self.score_lo + (self.score_hi - self.score_lo) * probs
        return weights, patches * weights


class SpatialAVAResampler(nn.Module):
    """Standard Perceiver latents + AVA soft gate on media patches."""

    def __init__(
        self,
        *,
        dim: int = 2048,
        depth: int = 6,
        dim_head: int = 64,
        heads: int = 8,
        num_latents: int = 64,
        ff_mult: int = 4,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_latents = int(num_latents)
        self.latents = nn.Parameter(torch.randn(self.num_latents, dim) * 0.02)
        self.ava_gate = ActiveVisualGate(dim=dim)
        self.train_recurrent_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.recurrent_update = nn.GRUCell(dim, dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                        FeedForward(dim=dim, mult=ff_mult),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self._last_ava_mean: float = 1.0
        self._last_ava_entropy: float = 0.0

    @classmethod
    def from_base_perceiver(cls, base: SpatialPerceiverResampler) -> "SpatialAVAResampler":
        first_attn = base.layers[0][0]
        heads = int(getattr(first_attn, "heads", 8))
        dim = int(base.latents.shape[-1])
        mod = cls(
            dim=dim,
            depth=len(base.layers),
            dim_head=dim // heads,
            heads=heads,
            num_latents=int(base.latents.shape[0]),
        )
        with torch.no_grad():
            mod.latents.copy_(base.latents.data)
            for (na, nf), (oa, of) in zip(mod.layers, base.layers):
                na.load_state_dict(oa.state_dict(), strict=False)
                nf.load_state_dict(of.state_dict(), strict=True)
            mod.norm.load_state_dict(base.norm.state_dict(), strict=True)
        return mod

    def make_train_recurrent(
        self, context: torch.Tensor, context_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return self.train_recurrent_proj(_masked_mean(context, context_mask))

    def update_recurrent_state(
        self, prev: Optional[torch.Tensor], spatial_latents: torch.Tensor
    ) -> torch.Tensor:
        summary = spatial_latents.detach().float().mean(dim=1)
        if prev is None:
            prev = torch.zeros_like(summary)
        else:
            prev = prev.to(device=summary.device, dtype=summary.dtype)
        wdtype = next(self.recurrent_update.parameters()).dtype
        return self.recurrent_update(summary.to(wdtype), prev.to(wdtype))

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        recurrent: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        **_unused,
    ):
        x = x.to(dtype=self.latents.dtype, device=self.latents.device)
        b = x.shape[0]

        if context is not None:
            if recurrent is None:
                recurrent = self.make_train_recurrent(context.to(dtype=x.dtype), context_mask)
            else:
                recurrent = recurrent.to(device=x.device, dtype=x.dtype)
            weights, x = self.ava_gate(x, context.to(dtype=x.dtype), context_mask, recurrent)
            with torch.no_grad():
                self._last_ava_mean = float(weights.mean().item())
                p = (weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)).squeeze(-1)
                self._last_ava_entropy = float((-(p * (p + 1e-8).log()).sum(-1).mean()).item())

        latents = repeat(self.latents, "n d -> b n d", b=b)
        attn_mn = None
        n_layers = len(self.layers)
        for i, (attn, ff) in enumerate(self.layers):
            if return_attn and i == n_layers - 1:
                delta, attn_mn = attn(x, latents, return_attn=True)
                latents = delta + latents
            else:
                latents = attn(x, latents) + latents
            latents = ff(latents) + latents
        out = self.norm(latents)
        if return_attn:
            return out, attn_mn
        return out
