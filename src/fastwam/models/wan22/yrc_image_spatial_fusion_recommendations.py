"""Five isolated image/spatial fusion recommendations for FastWAM.

The stock MoT attention is always evaluated first.  Each recommendation adds a
zero-initialized residual to action tokens only, which makes a legacy checkpoint
an exact functional warm start.  The implementations deliberately share only
layout/checkpoint plumbing; their fusion operators remain independent ablations.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .yrc_mot import MoT


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * (q.shape[-1] ** -0.5)
    weights = logits.softmax(dim=-1).to(dtype=v.dtype)
    return torch.einsum("bhqk,bhkd->bhqd", weights, v)


def depth_to_head_geometry(
    depth: torch.Tensor,
    confidence: torch.Tensor,
    fov_hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convert dense VGGT depth to 8x10 camera-relative XYZ + log confidence."""
    if depth.ndim != 5 or depth.shape[1] != 1 or depth.shape[-1] != 1:
        raise ValueError(f"Expected depth [B,1,H,W,1], got {tuple(depth.shape)}")
    z = depth[:, 0, :, :, 0].unsqueeze(1).float()
    conf = confidence[:, 0].unsqueeze(1).float()
    z = F.adaptive_avg_pool2d(z, (8, 10))
    conf = F.adaptive_avg_pool2d(conf, (8, 10))
    scale = z.flatten(1).median(dim=1).values.clamp_min(1e-6).view(-1, 1, 1, 1)
    z = z / scale
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 8, device=z.device),
        torch.linspace(-1.0, 1.0, 10, device=z.device),
        indexing="ij",
    )
    ray_x = xx.view(1, 1, 8, 10)
    ray_y = yy.view(1, 1, 8, 10)
    if fov_hw is not None:
        if fov_hw.shape != (z.shape[0], 2):
            raise ValueError(f"Expected fov_hw [B,2], got {tuple(fov_hw.shape)}")
        fov_hw = fov_hw.float().to(device=z.device)
        ray_y = ray_y * torch.tan(fov_hw[:, 0].view(-1, 1, 1, 1) / 2)
        ray_x = ray_x * torch.tan(fov_hw[:, 1].view(-1, 1, 1, 1) / 2)
    x = ray_x * z
    y = ray_y * z
    log_conf = conf.clamp_min(1.0).log()
    log_conf = log_conf / log_conf.flatten(1).mean(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1)
    geometry = torch.cat((x, y, z, log_conf), dim=1)
    return geometry.permute(0, 2, 3, 1).reshape(z.shape[0], 80, 4)


class _ZeroResidual(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.out = nn.Linear(head_dim, head_dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def finish(self, value: torch.Tensor) -> torch.Tensor:
        return self.out(value)


class FusionTokenLayer(_ZeroResidual):
    """Learned bottleneck tokens alternately read image and spatial streams."""

    def __init__(self, num_heads: int, head_dim: int, num_tokens: int) -> None:
        super().__init__(head_dim)
        self.tokens = nn.Parameter(torch.randn(num_heads, num_tokens, head_dim) * 0.02)
        self.norm_video = nn.LayerNorm(head_dim)
        self.norm_spatial = nn.LayerNorm(head_dim)

    def forward(self, q, video_k, video_v, spatial_k, spatial_v, geometry=None):
        del geometry
        fusion = self.tokens.unsqueeze(0).expand(q.shape[0], -1, -1, -1)
        fusion = fusion + _attend(self.norm_video(fusion), video_k, video_v)
        fusion = fusion + _attend(self.norm_spatial(fusion), spatial_k, spatial_v)
        return self.finish(_attend(q, fusion, fusion))


class BilinearLayer(_ZeroResidual):
    """Explicit sum/difference plus a low-rank multiplicative interaction."""

    def __init__(self, head_dim: int, rank: int) -> None:
        super().__init__(head_dim)
        self.video_low = nn.Linear(head_dim, rank, bias=False)
        self.spatial_low = nn.Linear(head_dim, rank, bias=False)
        self.product_up = nn.Linear(rank, head_dim, bias=False)
        self.mix = nn.Sequential(
            nn.LayerNorm(3 * head_dim),
            nn.Linear(3 * head_dim, 2 * head_dim),
            nn.SiLU(),
            nn.Linear(2 * head_dim, head_dim),
        )

    def forward(self, q, video_k, video_v, spatial_k, spatial_v, geometry=None):
        del geometry
        image = _attend(q, video_k, video_v)
        spatial = _attend(q, spatial_k, spatial_v)
        product = self.product_up(self.video_low(image) * self.spatial_low(spatial))
        fused = self.mix(torch.cat((image + spatial, image - spatial, product), dim=-1))
        return self.finish(fused)


class BidirectionalCoattentionLayer(_ZeroResidual):
    """Exchange information both ways before the action stream reads either."""

    def __init__(self, head_dim: int) -> None:
        super().__init__(head_dim)
        self.video_gate = nn.Parameter(torch.zeros(1))
        self.spatial_gate = nn.Parameter(torch.zeros(1))

    def forward(self, q, video_k, video_v, spatial_k, spatial_v, geometry=None):
        del geometry
        video_cross = _attend(video_k, spatial_k, spatial_v)
        spatial_cross = _attend(spatial_k, video_k, video_v)
        video_refined = video_v + torch.tanh(self.video_gate) * video_cross
        spatial_refined = spatial_v + torch.tanh(self.spatial_gate) * spatial_cross
        fused = 0.5 * (
            _attend(q, video_k, video_refined)
            + _attend(q, spatial_k, spatial_refined)
        )
        return self.finish(fused)


class MultiScaleDeformableLayer(_ZeroResidual):
    """Spatial-conditioned sparse sampling on a multi-scale head-image pyramid."""

    def __init__(self, head_dim: int, num_points: int, num_scales: int = 3) -> None:
        super().__init__(head_dim)
        self.num_points = int(num_points)
        self.num_scales = int(num_scales)
        count = self.num_points * self.num_scales
        self.reference = nn.Linear(2 * head_dim, 2)
        self.offsets = nn.Linear(2 * head_dim, count * 2)
        self.weights = nn.Linear(2 * head_dim, count)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)

    @staticmethod
    def _sample(feature: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        # feature [B,H,8,10,D], grid [B,H,Q,P,2]
        b, h, gh, gw, d = feature.shape
        q, p = grid.shape[2:4]
        image = feature.permute(0, 1, 4, 2, 3).reshape(b * h, d, gh, gw)
        sample_grid = grid.reshape(b * h, q, p, 2)
        value = F.grid_sample(image, sample_grid, mode="bilinear", align_corners=False)
        return value.reshape(b, h, d, q, p).permute(0, 1, 3, 4, 2)

    def forward(self, q, video_k, video_v, spatial_k, spatial_v, geometry=None):
        del video_k, geometry
        b, h, _, d = q.shape
        spatial_context = _attend(q, spatial_k, spatial_v)
        query = torch.cat((q, spatial_context), dim=-1)
        reference = torch.tanh(self.reference(query))
        offsets = torch.tanh(self.offsets(query)).view(
            b, h, q.shape[2], self.num_scales, self.num_points, 2
        )
        weights = self.weights(query).softmax(dim=-1).view(
            b, h, q.shape[2], self.num_scales, self.num_points
        )

        # Optional inference-time diagnostic payload. This is deliberately kept
        # out of state_dict and disabled unless the caller opts in at the model
        # level; it represents the module's deformable sampling distribution,
        # not the ordinary MoT QK attention map.
        if getattr(self, "_capture_deformable_attention", False):
            self._last_deformable_attention = {
                "reference": reference.detach().float().mean(dim=(0, 1)).cpu(),
                "offsets": offsets.detach().float().mean(dim=(0, 1)).cpu(),
                "weights": weights.detach().float().mean(dim=(0, 1)).cpu(),
            }

        base = video_v.reshape(b, h, 8, 10, d)
        sampled = []
        for scale in range(self.num_scales):
            factor = 2**scale
            feature = base
            if factor > 1:
                flat = base.permute(0, 1, 4, 2, 3).reshape(b * h, d, 8, 10)
                pooled = F.avg_pool2d(flat, kernel_size=factor, stride=factor, ceil_mode=True)
                feature = pooled.reshape(b, h, d, *pooled.shape[-2:]).permute(0, 1, 3, 4, 2)
            radius = 2.0 / min(feature.shape[2], feature.shape[3])
            grid = (reference.unsqueeze(-2) + radius * offsets[:, :, :, scale]).clamp(-1, 1)
            sampled.append(self._sample(feature, grid))
        values = torch.stack(sampled, dim=3)  # [B,H,Q,S,P,D]
        fused = (values * weights.unsqueeze(-1)).sum(dim=(3, 4)) + spatial_context
        return self.finish(fused)


class PointAligned3DLayer(_ZeroResidual):
    """Attach camera-relative XYZ/confidence to the matching head image cell."""

    def __init__(self, head_dim: int) -> None:
        super().__init__(head_dim)
        self.xyz = nn.Sequential(nn.Linear(4, head_dim), nn.SiLU(), nn.Linear(head_dim, head_dim))
        self.mix = nn.Sequential(
            nn.LayerNorm(2 * head_dim), nn.Linear(2 * head_dim, head_dim), nn.SiLU()
        )

    def forward(self, q, video_k, video_v, spatial_k, spatial_v, geometry=None):
        if geometry is None:
            raise RuntimeError("point3d fusion requires VGGT-Omega depth geometry")
        geo = self.xyz(geometry.to(dtype=q.dtype)).unsqueeze(1)
        image_3d = _attend(q, video_k + geo, video_v + geo)
        spatial = _attend(q, spatial_k, spatial_v)
        return self.finish(self.mix(torch.cat((image_3d, spatial), dim=-1)))


_LAYERS = {
    "fusion_tokens": FusionTokenLayer,
    "bilinear": BilinearLayer,
    "bidirectional_coattention": BidirectionalCoattentionLayer,
    "multiscale_deformable": MultiScaleDeformableLayer,
    "point3d": PointAligned3DLayer,
}


class FusionRecommendationBank(nn.Module):
    def __init__(
        self,
        *,
        kind: str,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        fusion_tokens: int,
        bilinear_rank: int,
        deformable_points: int,
    ) -> None:
        super().__init__()
        if kind not in _LAYERS:
            raise ValueError(f"Unknown fusion kind {kind!r}; expected one of {tuple(_LAYERS)}")
        self.kind = kind
        layers = []
        for _ in range(num_layers):
            if kind == "fusion_tokens":
                layer = FusionTokenLayer(num_heads, head_dim, fusion_tokens)
            elif kind == "bilinear":
                layer = BilinearLayer(head_dim, bilinear_rank)
            elif kind == "multiscale_deformable":
                layer = MultiScaleDeformableLayer(head_dim, deformable_points)
            else:
                layer = _LAYERS[kind](head_dim)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)


def upgrade_mot_with_fusion_recommendation(
    mot: MoT,
    *,
    kind: str,
    fusion_tokens: int = 8,
    bilinear_rank: int = 32,
    deformable_points: int = 4,
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    """Upgrade only this MoT instance; the global/base MoT class is untouched."""
    mot.__class__ = MoTFusionRecommendation
    mot.fusion_recommendation = FusionRecommendationBank(
        kind=kind,
        num_layers=mot.num_layers,
        num_heads=mot.num_heads,
        head_dim=mot.attn_head_dim,
        fusion_tokens=fusion_tokens,
        bilinear_rank=bilinear_rank,
        deformable_points=deformable_points,
    ).to(device=device, dtype=dtype)
    mot._ifr_layout = None
    mot._ifr_geometry = None
    mot._ifr_layer_counter = 0
    mot._ifr_last_metrics = {}
    return mot


class MoTFusionRecommendation(MoT):
    fusion_recommendation: FusionRecommendationBank

    def set_fusion_layout(self, *, video_len, spatial_curr_len, spatial_future_len, action_len, first_frame_len):
        if int(first_frame_len) != 120:
            raise ValueError(f"Fusion variants require the RoboTwin 12x10 first-frame grid, got {first_frame_len}")
        self._ifr_layout = {
            "Sv": int(video_len), "Sc": int(spatial_curr_len),
            "Sf": int(spatial_future_len), "Sa": int(action_len), "Ff": int(first_frame_len),
        }

    def set_point_geometry(self, geometry: Optional[torch.Tensor]) -> None:
        self._ifr_geometry = geometry

    def _reset_ifr(self) -> None:
        self._ifr_layer_counter = 0

    def forward(self, *args, **kwargs):
        self._reset_ifr()
        return MoT.forward(self, *args, **kwargs)

    def prefill_video_spatial_cache(self, *args, **kwargs):
        self._reset_ifr()
        return MoT.prefill_video_spatial_cache(self, *args, **kwargs)

    def forward_action_with_video_cache(self, *args, **kwargs):
        self._reset_ifr()
        return MoT.forward_action_with_video_cache(self, *args, **kwargs)

    def _slices(self, q_len: int, k_len: int):
        if self._ifr_layout is None:
            return None
        x = self._ifr_layout
        total = x["Sv"] + x["Sc"] + x["Sf"] + x["Sa"]
        if q_len == total and k_len == total:
            action = slice(total - x["Sa"], total)
        elif q_len == x["Sa"] and k_len == total:
            action = slice(0, x["Sa"])
        else:
            return None
        # Only the 8x10 head camera participates; wrist streams remain untouched.
        return action, slice(0, 80), slice(x["Sv"], x["Sv"] + x["Sc"])

    def _mixed_attention(
        self,
        q_cat,
        k_cat,
        v_cat,
        attention_mask,
        layer_idx: int = 0,
        expert_order=None,
        seq_lens=None,
        query_mode: str = "joint",
        key_expert_order=None,
        key_seq_lens=None,
    ):
        # MoT's recorder, QK diagnostics and layer-specific interventions need
        # the caller's layer metadata. The fusion branch keeps its own counter
        # for its residual bank, but must not replace the MoT layer index.
        fusion_layer_idx = self._ifr_layer_counter
        self._ifr_layer_counter += 1
        base = MoT._mixed_attention(
            self, q_cat, k_cat, v_cat, attention_mask,
            layer_idx=layer_idx,
            expert_order=expert_order,
            seq_lens=seq_lens,
            query_mode=query_mode,
            key_expert_order=key_expert_order,
            key_seq_lens=key_seq_lens,
        )
        slices = self._slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None or not (0 <= fusion_layer_idx < len(self.fusion_recommendation.layers)):
            return base
        action, video, spatial = slices
        q = rearrange(q_cat[:, action], "b s (h d) -> b h s d", h=self.num_heads)
        vk = rearrange(k_cat[:, video], "b s (h d) -> b h s d", h=self.num_heads)
        vv = rearrange(v_cat[:, video], "b s (h d) -> b h s d", h=self.num_heads)
        sk = rearrange(k_cat[:, spatial], "b s (h d) -> b h s d", h=self.num_heads)
        sv = rearrange(v_cat[:, spatial], "b s (h d) -> b h s d", h=self.num_heads)
        correction_h = self.fusion_recommendation.layers[fusion_layer_idx](
            q, vk, vv, sk, sv, self._ifr_geometry
        )
        correction = rearrange(correction_h, "b h s d -> b s (h d)")
        out = base.clone()
        out[:, action] = out[:, action] + correction
        if fusion_layer_idx == len(self.fusion_recommendation.layers) - 1:
            self._ifr_last_metrics = {
                f"metric_ifr_{self.fusion_recommendation.kind}_rms": correction.float().square().mean().sqrt().detach()
            }
        return out
