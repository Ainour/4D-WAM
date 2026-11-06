"""Copy-first attention with bounded action/spatial content correction."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .yrc_as_copy_refinement import MoTASCopyRefinement, conditional, install_refinement


class SpatialContentRescore(nn.Module):
    """Full head-width Q projection, no bottleneck or whole-spatial gate.

    delta = bound * tanh((LN(Q_A) W) LN(K_S)^T / sqrt(Dh)).
    W=0 initializes delta=0 while retaining a nonzero first-step W gradient.
    """

    def __init__(self, head_dim: int, logit_bound: float = 1.0) -> None:
        super().__init__()
        if not math.isfinite(logit_bound) or not 0 < logit_bound <= 5:
            raise ValueError("logit_bound must be finite and in (0, 5]")
        self.logit_bound = float(logit_bound)
        self.query_map = nn.Linear(head_dim, head_dim, bias=False)
        nn.init.zeros_(self.query_map.weight)

    def forward(self, prior, q_action, k_spatial):
        width = q_action.shape[-1]
        q = F.layer_norm(q_action.float(), (width,))
        k = F.layer_norm(k_spatial.float(), (width,))
        q = F.linear(q, self.query_map.weight.float())
        delta = self.logit_bound * torch.tanh((q @ k.transpose(-1, -2)) / math.sqrt(width))
        refined = conditional(prior.float() * delta.exp())
        return refined, {"delta": delta, "stat_delta_abs": delta.abs()}


class MoTASCopySpatialRescore(MoTASCopyRefinement):
    refinement_name = "as_copy_spatial_rescore"

    def _refine_distribution(
        self, *, layer, prior, q_action, k_spatial, head, native, allowed, **kwargs,
    ):
        distribution, details = self.as_refiners[layer](prior, q_action, k_spatial)
        distribution = torch.where(
            (head * allowed).sum(-1, keepdim=True) > 1e-8,
            distribution, conditional(native),
        )
        return distribution, details


def upgrade_spatial_rescore(mot, *, logit_bound: float = 1.0):
    return install_refinement(
        mot, mot_class=MoTASCopySpatialRescore,
        modules=nn.ModuleList([
            SpatialContentRescore(mot.attn_head_dim, logit_bound)
            for _ in range(mot.num_layers)
        ]), settings={"logit_bound": logit_bound},
    )
