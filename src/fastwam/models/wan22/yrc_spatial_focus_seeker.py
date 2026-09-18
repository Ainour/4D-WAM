"""Seeker-style spatial focusing for FastWAM (standalone, no AVA).

Task/proprio-conditioned queries + iterative intent refinement over VGGT patches.
No object / gaze / bbox annotations — queries are supervised only via action loss.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange, repeat

from .yrc_spatial_perceiver import FeedForward, PerceiverAttention, SpatialPerceiverResampler


def _masked_mean(tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return tokens.mean(dim=1)
    m = mask.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class TaskProprioQueryComposer(nn.Module):
    """Compose a base query from language context (+ optional proprio FiLM).

    ``context_dim`` may differ from media/query ``dim`` (e.g. T5=4096, VGGT=2048).
    """

    def __init__(
        self,
        dim: int,
        proprio_dim: Optional[int] = None,
        hidden_mult: int = 2,
        context_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = int(dim)
        self.context_dim = int(dim if context_dim is None else context_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        h = hidden_mult * self.dim
        self.task_proj = nn.Sequential(
            nn.Linear(self.context_dim, h),
            nn.GELU(),
            nn.Linear(h, self.dim),
        )
        if self.proprio_dim is not None and self.proprio_dim > 0:
            self.proprio_film = nn.Sequential(
                nn.Linear(self.proprio_dim, h),
                nn.GELU(),
                nn.Linear(h, 2 * self.dim),
                nn.Tanh(),
            )
        else:
            self.proprio_film = None

    def forward(
        self,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        task = self.task_proj(_masked_mean(context, context_mask))
        if self.proprio_film is None or proprio is None:
            return task
        if proprio.ndim == 3:
            proprio = proprio[:, 0]
        gamma, beta = self.proprio_film(proprio.to(dtype=task.dtype)).chunk(2, dim=-1)
        return (1.0 + gamma) * task + beta


class SoftIntentRefiner(nn.Module):
    """Seeker IntentRefiner with softmax (no entmax dependency)."""

    def __init__(self, dim: int, num_heads: int = 8, num_iters: int = 2, hidden_mult: int = 2):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.num_iters = max(1, int(num_iters))
        self.scale = self.head_dim**-0.5
        self.norm_q = nn.LayerNorm(self.dim)
        self.norm_ctx = nn.LayerNorm(self.head_dim)
        self.query_proj = nn.Linear(self.dim, self.dim)
        self.to_k = nn.Linear(self.dim, self.dim, bias=False)
        self.to_v = nn.Linear(self.dim, self.dim, bias=False)
        self.film = nn.Sequential(
            nn.Linear(self.head_dim, hidden_mult * self.head_dim),
            nn.GELU(),
            nn.Linear(hidden_mult * self.head_dim, 2 * self.dim),
            nn.Tanh(),
        )

    def forward(self, media: torch.Tensor, query: torch.Tensor):
        h = self.num_heads
        k = rearrange(self.to_k(media), "b n (h d) -> b h n d", h=h)
        v = rearrange(self.to_v(media), "b n (h d) -> b h n d", h=h)
        q_state = query
        attn_mn = None
        for i in range(self.num_iters):
            q = rearrange(self.query_proj(self.norm_q(q_state)), "b m (h d) -> b h m d", h=h)
            scores = torch.einsum("bhmd,bhnd->bhmn", q * self.scale, k)
            attn = scores.softmax(dim=-1)
            ctx = torch.einsum("bhmn,bhnd->bhmd", attn, v).mean(dim=1)
            attn_mn = attn.mean(dim=1)
            if i < self.num_iters - 1:
                gamma, beta = self.film(self.norm_ctx(ctx)).chunk(2, dim=-1)
                q_state = (1.0 + gamma) * q_state + beta
        return q_state, attn_mn


class SpatialSeekerResampler(nn.Module):
    """Perceiver whose latents are Seeker-conditioned (task + proprio) queries."""

    def __init__(
        self,
        *,
        dim: int = 2048,
        depth: int = 6,
        dim_head: int = 64,
        heads: int = 8,
        num_latents: int = 64,
        ff_mult: int = 4,
        proprio_dim: Optional[int] = None,
        seeker_iters: int = 2,
        context_dim: int = 4096,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_latents = int(num_latents)
        self.latents = nn.Parameter(torch.randn(self.num_latents, dim) * 0.02)
        self.query_composer = TaskProprioQueryComposer(
            dim=dim, proprio_dim=proprio_dim, context_dim=context_dim
        )
        self.intent_refiner = SoftIntentRefiner(
            dim=dim, num_heads=min(int(heads), 8), num_iters=seeker_iters
        )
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
        self._last_seeker_entropy: float = 0.0

    @classmethod
    def from_base_perceiver(
        cls,
        base: SpatialPerceiverResampler,
        *,
        proprio_dim: Optional[int] = None,
        seeker_iters: int = 2,
        context_dim: int = 4096,
    ) -> "SpatialSeekerResampler":
        first_attn = base.layers[0][0]
        heads = int(getattr(first_attn, "heads", 8))
        # Prefer stored dim_head; else infer from to_q out features.
        if hasattr(first_attn, "dim_head"):
            dim_head = int(first_attn.dim_head)
        else:
            dim_head = int(first_attn.to_q.weight.shape[0] // max(heads, 1))
        dim = int(base.latents.shape[-1])
        mod = cls(
            dim=dim,
            depth=len(base.layers),
            dim_head=dim_head,
            heads=heads,
            num_latents=int(base.latents.shape[0]),
            proprio_dim=proprio_dim,
            seeker_iters=seeker_iters,
            context_dim=context_dim,
        )
        with torch.no_grad():
            mod.latents.copy_(base.latents.data)
            for (na, nf), (oa, of) in zip(mod.layers, base.layers):
                na.load_state_dict(oa.state_dict(), strict=False)
                nf.load_state_dict(of.state_dict(), strict=True)
            mod.norm.load_state_dict(base.norm.state_dict(), strict=True)
        return mod

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        **_unused,
    ):
        x = x.to(dtype=self.latents.dtype, device=self.latents.device)
        b = x.shape[0]
        latents = repeat(self.latents, "n d -> b n d", b=b)

        seeker_attn = None
        if context is not None:
            base_q = self.query_composer(
                context.to(dtype=x.dtype),
                context_mask,
                proprio.to(dtype=x.dtype) if proprio is not None else None,
            )
            latents, seeker_attn = self.intent_refiner(x, latents + base_q.unsqueeze(1))
            with torch.no_grad():
                if seeker_attn is not None:
                    p = seeker_attn.mean(dim=1)
                    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    self._last_seeker_entropy = float((-(p * (p + 1e-8).log()).sum(-1).mean()).item())

        attn_mn = seeker_attn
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
