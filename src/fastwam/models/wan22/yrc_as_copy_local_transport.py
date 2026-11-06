"""Content-dependent local head-video -> spatial attention transport."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .yrc_as_copy_refinement import (
    MoTASCopyRefinement, conditional, copied_prior, install_refinement,
)


class LocalAttentionTransport(nn.Module):
    """Row-stochastic local transport over a shared 2D grid, not video V copying.

    Video/spatial projected V features supply content without incompatible RoPE.
    A full-head-width map starts at zero; a fixed positional prior starts with
    center_probability on the matching cell. No source can leave its radius.
    """

    def __init__(
        self, head_dim: int, grid_hw: tuple[int, int], radius: int = 1,
        center_probability: float = 0.95, logit_bound: float = 2.0,
    ) -> None:
        super().__init__()
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
            raise ValueError("radius must be a positive integer")
        if len(grid_hw) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in grid_hw):
            raise ValueError("grid_hw must contain two positive integers")
        if not math.isfinite(center_probability) or not 0 < center_probability < 1:
            raise ValueError("center_probability must be strictly between zero and one")
        if not math.isfinite(logit_bound) or not 0 < logit_bound <= 5:
            raise ValueError("logit_bound must be finite and in (0, 5]")
        self.logit_bound = float(logit_bound)
        self.video_map = nn.Linear(head_dim, head_dim, bias=False)
        nn.init.zeros_(self.video_map.weight)
        yy, xx = torch.meshgrid(torch.arange(grid_hw[0]), torch.arange(grid_hw[1]), indexing="ij")
        positions = torch.stack((yy.flatten(), xx.flatten()), -1)
        neighbor = (positions[:, None] - positions[None]).abs().amax(-1) <= radius
        identity = torch.eye(len(positions), dtype=torch.bool)
        # Keep geometry boolean; construct log-prior in fp32 at forward even
        # after model.to(bfloat16), rather than rounding its stored logarithms.
        self.register_buffer("neighbor", neighbor)
        self.register_buffer("identity", identity)
        self.center_probability = float(center_probability)

    def forward(self, video_values, spatial_values):
        if video_values.shape != spatial_values.shape or video_values.shape[-2] != len(self.neighbor):
            raise ValueError("Local transport requires matching head-video/spatial grids")
        width = video_values.shape[-1]
        video = F.layer_norm(video_values.float(), (width,))
        spatial = F.layer_norm(spatial_values.float(), (width,))
        video = F.linear(video, self.video_map.weight.float())
        delta = self.logit_bound * torch.tanh((video @ spatial.transpose(-1, -2)) / math.sqrt(width))
        count = (self.neighbor & ~self.identity).sum(-1, keepdim=True)
        prior = (self.neighbor & ~self.identity).float() * (1 - self.center_probability) / count.clamp_min(1)
        prior = prior + self.identity * torch.where(count > 0, self.center_probability, 1.0)
        logits = prior.clamp_min(1e-30).log() + delta
        transport = logits.masked_fill(~self.neighbor, -torch.inf).softmax(-1)
        return transport


class MoTASCopyLocalTransport(MoTASCopyRefinement):
    refinement_name = "as_copy_local_transport"

    def _refine_distribution(self, *, layer, head, native, allowed, v_head, v_spatial, **kwargs):
        transport = self.as_refiners[layer](v_head, v_spatial)
        # First transport from all visible head sources, then mask destinations.
        # A masked destination may not be revived by a neighboring source.
        moved = conditional(head) @ transport
        distribution = copied_prior(moved, native, allowed)
        distribution = torch.where(
            head.sum(-1, keepdim=True) > 1e-8, distribution, conditional(native),
        )
        return distribution, {
            "transport": transport,
            "stat_transport_center": transport.diagonal(dim1=-2, dim2=-1),
            "stat_transport_entropy": -(transport * transport.clamp_min(1e-30).log()).sum(-1),
        }


def upgrade_local_transport(
    mot, *, radius: int = 1, center_probability: float = 0.95, logit_bound: float = 2.0,
):
    return install_refinement(
        mot, mot_class=MoTASCopyLocalTransport,
        modules=nn.ModuleList([
            LocalAttentionTransport(
                mot.attn_head_dim, mot.as_copy_head_grid_hw, radius,
                center_probability, logit_bound,
            ) for _ in range(mot.num_layers)
        ]), settings={
            "radius": radius, "center_probability": center_probability,
            "logit_bound": logit_bound,
        },
    )
