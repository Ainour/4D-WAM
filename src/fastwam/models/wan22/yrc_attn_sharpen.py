"""Standalone attention sharpening helpers (opt-in only).

This module is **not** wired into MoT / Perceiver / training forward.
Default train/eval paths are unchanged. Use only when you explicitly call
these functions (e.g. post-hoc heatmap sharpening for viz).

Usage (post-hoc on already-recorded softmax weights)::

    from fastwam.models.wan22.yrc_attn_sharpen import sharpen_attn_weights
    sharp = sharpen_attn_weights(attn_probs, temperature=0.5, top_k=32)

Formulas
--------
Temperature on logits::
    a_i = exp(s_i / T) / sum_j exp(s_j / T)

On already-normalized weights (post-hoc)::
    a'_i ∝ a_i ** (1/T)  then renormalize; optional top-k then renormalize.

Top-k (hard mask, then renormalize)::
    keep = TopK(s, k);  s'_i = s_i if i in keep else -inf
    a = softmax(s' / T)

Latent diversity (training regularizer; not applied here — see
``FastWAMFutureAntiCollapse``)::
    L_div = mean_{i≠j} cos(z_i, z_j)     # minimize → latents less parallel
    L_var = mean ReLU(τ - std_token(z))  # optional variance hinge
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F


def apply_topk_mask(scores: torch.Tensor, top_k: int) -> torch.Tensor:
    """Mask non-top-k entries along the last dim with -inf. scores: [..., K]."""
    k = int(top_k)
    if k <= 0:
        return scores
    key_dim = scores.shape[-1]
    if k >= key_dim:
        return scores
    _vals, idx = torch.topk(scores, k=k, dim=-1, largest=True, sorted=False)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep.scatter_(-1, idx, True)
    return scores.masked_fill(~keep, float("-inf"))


def sharpened_softmax(
    scores: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Softmax with optional temperature and top-k on the last dimension.

    Args:
        scores: attention logits ``[..., Q, K]`` (already scaled by 1/√d if desired).
        temperature: divide logits by T before softmax (T<1 sharpens).
        top_k: if >0, keep only top-k keys per query then renormalize.
        attn_mask: optional bool mask broadcastable to ``scores``; True = keep.
    """
    s = scores
    if attn_mask is not None:
        mask = attn_mask
        while mask.ndim < s.ndim:
            mask = mask.unsqueeze(0)
        s = s.masked_fill(~mask.bool(), float("-inf"))

    t = float(temperature)
    if t <= 0:
        raise ValueError(f"`temperature` must be > 0, got {t}")
    if t != 1.0:
        s = s / t

    if int(top_k) > 0:
        s = apply_topk_mask(s, int(top_k))

    s = s - s.amax(dim=-1, keepdim=True).detach()
    return torch.softmax(s, dim=-1)


def sharpen_attn_weights(
    weights: Union[torch.Tensor, "np.ndarray"],
    temperature: float = 1.0,
    top_k: int = 0,
) -> torch.Tensor:
    """Post-hoc sharpen already-normalized attention probs (viz only).

    Does not touch model forward. Equivalent to raising probs to ``1/T``
    then renormalizing; optional top-k on the resulting mass.

    Args:
        weights: probs along last dim (sum≈1), any shape ``[..., K]``.
        temperature: T<1 sharpens; T=1 identity (aside from top-k).
        top_k: if >0, zero out non-top-k then renormalize.
    """
    if not isinstance(weights, torch.Tensor):
        weights = torch.as_tensor(weights)
    w = weights.float().clamp_min(0)
    t = float(temperature)
    if t <= 0:
        raise ValueError(f"`temperature` must be > 0, got {t}")
    if t != 1.0:
        # a' ∝ a^(1/T); use log-domain for stability
        log_w = torch.log(w.clamp_min(1e-12)) / t
        w = torch.softmax(log_w, dim=-1)
    if int(top_k) > 0 and int(top_k) < w.shape[-1]:
        _vals, idx = torch.topk(w, k=int(top_k), dim=-1, largest=True, sorted=False)
        keep = torch.zeros_like(w, dtype=torch.bool)
        keep.scatter_(-1, idx, True)
        w = w.masked_fill(~keep, 0.0)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return w.to(dtype=weights.dtype if isinstance(weights, torch.Tensor) else torch.float32)


def attention_with_sharpen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    attn_mask: Optional[torch.Tensor] = None,
    already_scaled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Manual attention (opt-in). q/k/v: [B, H, S, D]. Returns (out, weights)."""
    scale = 1.0 if already_scaled else (q.shape[-1] ** -0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
    weights = sharpened_softmax(
        scores,
        temperature=temperature,
        top_k=top_k,
        attn_mask=attn_mask,
    )
    out = torch.einsum("bhqk,bhkd->bhqd", weights, v)
    return out, weights


def latent_diversity_loss(latents: torch.Tensor) -> torch.Tensor:
    """Mean off-diagonal cosine of token latents [B, M, D]. Minimize to diversify."""
    x = F.normalize(latents.float(), dim=-1)
    sim = torch.matmul(x, x.transpose(-1, -2))
    m = sim.shape[-1]
    if m <= 1:
        return latents.new_zeros(())
    eye = torch.eye(m, device=sim.device, dtype=torch.bool)
    return sim.masked_select(~eye.unsqueeze(0).expand_as(sim)).mean()


def latent_variance_hinge(latents: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    """Encourage per-dim std across tokens >= target_std (VICReg-style)."""
    std = latents.float().std(dim=1, unbiased=False)
    return F.relu(float(target_std) - std).mean()
