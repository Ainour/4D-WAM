"""Isolated building blocks for image/spatial complementarity experiments.

Nothing in this module patches a global class. Upgrade helpers mutate only the
dedicated model instance passed by the five experimental variants.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .action_dit import ActionDiT
from .yrc_mot import MoT


def _zero_last(module: nn.Sequential) -> None:
    last = module[-1]
    if not isinstance(last, nn.Linear):
        raise TypeError("Expected the last module to be nn.Linear.")
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


def _read(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = q.shape[-1] ** -0.5
    logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
    attn = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", attn.to(dtype=v.dtype), v)
    return out, attn


class PredictionLevelFusion(nn.Module):
    """Video/spatial action residual experts with learned precision weights."""

    def __init__(self, hidden_dim: int, action_dim: int, expert_hidden: int = 256):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        in_dim = 2 * self.hidden_dim

        def expert() -> nn.Sequential:
            mod = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, int(expert_hidden)),
                nn.GELU(),
                nn.Linear(int(expert_hidden), int(action_dim)),
            )
            _zero_last(mod)
            return mod

        self.video_expert = expert()
        self.spatial_expert = expert()
        self.video_log_precision = nn.Linear(in_dim, 1)
        self.spatial_log_precision = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.video_log_precision.weight)
        nn.init.zeros_(self.video_log_precision.bias)
        nn.init.zeros_(self.spatial_log_precision.weight)
        nn.init.zeros_(self.spatial_log_precision.bias)

    def forward(
        self,
        action_tokens: torch.Tensor,
        video_delta: torch.Tensor,
        spatial_delta: torch.Tensor,
        base_prediction: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        video_in = torch.cat([action_tokens, video_delta], dim=-1)
        spatial_in = torch.cat([action_tokens, spatial_delta], dim=-1)
        corr_v = self.video_expert(video_in)
        corr_s = self.spatial_expert(spatial_in)
        log_precision = torch.cat(
            [self.video_log_precision(video_in), self.spatial_log_precision(spatial_in)],
            dim=-1,
        ).float().clamp(-8.0, 8.0)
        weights = torch.softmax(log_precision, dim=-1).to(dtype=base_prediction.dtype)
        prediction = (
            base_prediction
            + weights[..., 0:1] * corr_v
            + weights[..., 1:2] * corr_s
        )
        return prediction, {
            "prediction_weight_video": weights[..., 0],
            "prediction_weight_spatial": weights[..., 1],
            "prediction_correction_video": corr_v,
            "prediction_correction_spatial": corr_s,
        }


class ActionDiTPredictionFusion(ActionDiT):
    """Per-instance ActionDiT upgrade used only by prediction-level fusion."""

    prediction_fusion: PredictionLevelFusion

    def post_dit(self, tokens: torch.Tensor, pre_state: dict) -> torch.Tensor:
        base = ActionDiT.post_dit(self, tokens, pre_state)
        video_delta = getattr(self, "_prediction_video_delta", None)
        spatial_delta = getattr(self, "_prediction_spatial_delta", None)
        if video_delta is None or spatial_delta is None:
            return base
        prediction, info = self.prediction_fusion(
            tokens, video_delta, spatial_delta, base
        )
        with torch.no_grad():
            self._prediction_last_metrics = {
                "metric_prediction_weight_video": float(
                    info["prediction_weight_video"].float().mean().item()
                ),
                "metric_prediction_weight_spatial": float(
                    info["prediction_weight_spatial"].float().mean().item()
                ),
                "metric_prediction_corr_video_rms": float(
                    info["prediction_correction_video"].float().square().mean().sqrt().item()
                ),
                "metric_prediction_corr_spatial_rms": float(
                    info["prediction_correction_spatial"].float().square().mean().sqrt().item()
                ),
            }
        return prediction


class CommonPrivateLayer(nn.Module):
    """Decompose independent modality readouts into common and private parts."""

    def __init__(self, head_dim: int):
        super().__init__()
        d = int(head_dim)
        self.common_gate = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, 1))
        self.out = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d, bias=False))
        nn.init.zeros_(self.out[-1].weight)

    def forward(
        self, q: torch.Tensor, video: torch.Tensor, spatial: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gate = torch.sigmoid(
            self.common_gate(torch.cat([q, video, spatial, (video - spatial).abs()], dim=-1))
        )
        common = gate * 0.5 * (video + spatial)
        private_v = video - common
        private_s = spatial - common
        correction = self.out(torch.cat([common, private_v, private_s], dim=-1))
        common_n = F.normalize(common.float(), dim=-1)
        pv_n = F.normalize(private_v.float(), dim=-1)
        ps_n = F.normalize(private_s.float(), dim=-1)
        decorrelation = 0.5 * (
            (common_n * pv_n).sum(dim=-1).square().mean()
            + (common_n * ps_n).sum(dim=-1).square().mean()
        )
        return correction, {
            "common_gate": gate.squeeze(-1),
            "common": common,
            "private_video": private_v,
            "private_spatial": private_s,
            "decorrelation_loss": decorrelation,
        }


class DisagreementRefinementLayer(nn.Module):
    """Symmetric refinement activated by video/spatial action-readout disagreement."""

    def __init__(self, head_dim: int, hidden_mult: int = 2):
        super().__init__()
        d = int(head_dim)

        def refiner() -> nn.Sequential:
            mod = nn.Sequential(
                nn.LayerNorm(3 * d),
                nn.Linear(3 * d, hidden_mult * d),
                nn.GELU(),
                nn.Linear(hidden_mult * d, d, bias=False),
            )
            nn.init.zeros_(mod[-1].weight)
            return mod

        self.video_from_spatial = refiner()
        self.spatial_from_video = refiner()

    def forward(
        self, q: torch.Tensor, video: torch.Tensor, spatial: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cosine = F.cosine_similarity(video.float(), spatial.float(), dim=-1)
        disagreement = ((1.0 - cosine) * 0.5).clamp(0.0, 1.0).to(dtype=video.dtype)
        ref_v = self.video_from_spatial(torch.cat([q, video, spatial], dim=-1))
        ref_s = self.spatial_from_video(torch.cat([q, spatial, video], dim=-1))
        correction = disagreement.unsqueeze(-1) * (ref_v + ref_s)
        return correction, {
            "disagreement": disagreement,
            "video_refinement": ref_v,
            "spatial_refinement": ref_s,
        }


class RawOmegaRelationEncoder(nn.Module):
    """Local 2-D relation enrichment before the standard spatial Perceiver."""

    def __init__(
        self,
        dim: int = 2048,
        grid_hw: tuple[int, int] = (24, 32),
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.dim = int(dim)
        self.grid_hw = tuple(int(v) for v in grid_hw)
        if len(self.grid_hw) != 2 or min(self.grid_hw) <= 0:
            raise ValueError("grid_hw must contain two positive values.")
        self.norm = nn.LayerNorm(self.dim)
        self.relation = nn.Sequential(
            nn.Linear(2 * self.dim + 2, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.dim, bias=False),
        )
        nn.init.zeros_(self.relation[-1].weight)
        h, w = self.grid_hw
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h),
            torch.linspace(-1.0, 1.0, w),
            indexing="ij",
        )
        self.register_buffer(
            "coordinates", torch.stack([yy, xx], dim=-1).reshape(1, h * w, 2),
            persistent=False,
        )

    def forward(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = self.grid_hw
        if raw.ndim != 3 or raw.shape[1:] != (h * w, self.dim):
            raise ValueError(
                f"Expected raw Omega [B,{h*w},{self.dim}], got {tuple(raw.shape)}"
            )
        raw_for_relation = raw.to(device=self.norm.weight.device, dtype=self.norm.weight.dtype)
        x = self.norm(raw_for_relation)
        grid = rearrange(x, "b (h w) d -> b d h w", h=h, w=w)
        neighbor = F.avg_pool2d(grid, kernel_size=3, stride=1, padding=1)
        neighbor = rearrange(neighbor, "b d h w -> b (h w) d")
        delta = x - neighbor
        coords = self.coordinates.to(device=x.device, dtype=x.dtype).expand(x.shape[0], -1, -1)
        residual = self.relation(torch.cat([x, delta, coords], dim=-1))
        return raw_for_relation + residual, residual.float().square().mean().sqrt()


class CrossModalPredictionObjective(nn.Module):
    """Stop-gradient bidirectional prediction between global modality summaries."""

    def __init__(
        self,
        video_dim: int,
        spatial_dim: int,
        shared_dim: int = 256,
        variance_target: float = 0.5,
    ):
        super().__init__()
        d = int(shared_dim)
        self.video_projector = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, d))
        self.spatial_projector = nn.Sequential(
            nn.LayerNorm(spatial_dim), nn.Linear(spatial_dim, d)
        )
        self.video_to_spatial = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.spatial_to_video = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.variance_target = float(variance_target)

    def forward(
        self,
        video_tokens: torch.Tensor,
        spatial_tokens: torch.Tensor,
        first_frame_len: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ff = min(int(first_frame_len), int(video_tokens.shape[1]))
        zv = self.video_projector(video_tokens[:, :ff].mean(dim=1))
        zs = self.spatial_projector(spatial_tokens.mean(dim=1))
        pred_s = self.video_to_spatial(zv).float()
        pred_v = self.spatial_to_video(zs).float()
        zv_f = zv.float()
        zs_f = zs.float()
        loss_v2s = 1.0 - F.cosine_similarity(pred_s, zs_f.detach(), dim=-1).mean()
        loss_s2v = 1.0 - F.cosine_similarity(pred_v, zv_f.detach(), dim=-1).mean()
        std_v = zv_f.std(dim=0, unbiased=False)
        std_s = zs_f.std(dim=0, unbiased=False)
        loss_var = 0.5 * (
            F.relu(self.variance_target - std_v).mean()
            + F.relu(self.variance_target - std_s).mean()
        )
        loss = 0.5 * (loss_v2s + loss_s2v) + 0.1 * loss_var
        return loss, {
            "loss_cross_video_to_spatial": loss_v2s,
            "loss_cross_spatial_to_video": loss_s2v,
            "loss_cross_variance": loss_var,
        }


class MoTActionModalBase(MoT):
    """Per-instance MoT base that locates action/video/spatial slices."""

    def set_image_spatial_layout(
        self,
        *,
        video_len: int,
        spatial_curr_len: int,
        spatial_future_len: int,
        action_len: int,
        first_frame_len: int,
    ) -> None:
        self._is_layout = {
            "Sv": int(video_len),
            "Sc": int(spatial_curr_len),
            "Sf": int(spatial_future_len),
            "Sa": int(action_len),
            "Ff": min(int(first_frame_len), int(video_len)),
        }

    def _reset_is_counter(self) -> None:
        self._is_layer_counter = 0

    def forward(self, *args, **kwargs):
        self._reset_is_counter()
        return MoT.forward(self, *args, **kwargs)

    def prefill_video_spatial_cache(self, *args, **kwargs):
        self._reset_is_counter()
        return MoT.prefill_video_spatial_cache(self, *args, **kwargs)

    def forward_action_with_video_cache(self, *args, **kwargs):
        self._reset_is_counter()
        return MoT.forward_action_with_video_cache(self, *args, **kwargs)

    def _layer_idx(self, kwargs: dict) -> int:
        value = kwargs.get("layer_idx")
        if value is not None:
            return int(value)
        idx = int(getattr(self, "_is_layer_counter", 0))
        self._is_layer_counter = idx + 1
        return idx

    def _action_slices(
        self, q_len: int, k_len: int
    ) -> Optional[tuple[slice, slice, slice]]:
        layout = getattr(self, "_is_layout", None)
        if layout is None:
            return None
        sv, sc, sf, sa, ff = (
            layout["Sv"], layout["Sc"], layout["Sf"], layout["Sa"], layout["Ff"]
        )
        total = sv + sc + sf + sa
        if q_len == total and k_len == total:
            return slice(sv + sc + sf, total), slice(0, ff), slice(sv, sv + sc)
        if q_len == sa and k_len == total:
            return slice(0, sa), slice(0, ff), slice(sv, sv + sc)
        return None

    def _modal_readouts(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        slices: tuple[slice, slice, slice],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_q, video_k, spatial_k = slices
        q = rearrange(q_cat[:, action_q], "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k_cat, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v_cat, "b s (h d) -> b h s d", h=self.num_heads)
        video, _ = _read(q, k[:, :, video_k], v[:, :, video_k])
        spatial, _ = _read(q, k[:, :, spatial_k], v[:, :, spatial_k])
        return q, video, spatial


class MoTPredictionLevel(MoTActionModalBase):
    def _mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, *args, **kwargs):
        del args
        layer_idx = self._layer_idx(kwargs)
        base = MoT._mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, **kwargs)
        slices = self._action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None or layer_idx != self.num_layers - 1:
            return base
        _, video, spatial = self._modal_readouts(q_cat, k_cat, v_cat, slices)
        action = self.mixtures["action"]
        block = action.blocks[layer_idx]
        action._prediction_video_delta = block.self_attn.o(
            rearrange(video, "b h s d -> b s (h d)")
        )
        action._prediction_spatial_delta = block.self_attn.o(
            rearrange(spatial, "b h s d -> b s (h d)")
        )
        return base


class MoTCommonPrivate(MoTActionModalBase):
    image_spatial_layers: nn.ModuleList

    def _mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, *args, **kwargs):
        del args
        layer_idx = self._layer_idx(kwargs)
        base = MoT._mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, **kwargs)
        slices = self._action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None or not 0 <= layer_idx < len(self.image_spatial_layers):
            return base
        q, video, spatial = self._modal_readouts(q_cat, k_cat, v_cat, slices)
        correction, info = self.image_spatial_layers[layer_idx](q, video, spatial)
        action_q = slices[0]
        out = base.clone()
        out[:, action_q] = out[:, action_q] + rearrange(correction, "b h s d -> b s (h d)")
        if layer_idx == self.num_layers - 1:
            self._image_spatial_aux_loss = info["decorrelation_loss"]
            with torch.no_grad():
                self._image_spatial_metrics = {
                    "metric_common_gate": float(info["common_gate"].float().mean().item()),
                    "metric_common_private_correction_rms": float(
                        correction.float().square().mean().sqrt().item()
                    ),
                }
        return out


class MoTDisagreementRefinement(MoTActionModalBase):
    image_spatial_layers: nn.ModuleList

    def _mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, *args, **kwargs):
        del args
        layer_idx = self._layer_idx(kwargs)
        base = MoT._mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, **kwargs)
        slices = self._action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None or not 0 <= layer_idx < len(self.image_spatial_layers):
            return base
        q, video, spatial = self._modal_readouts(q_cat, k_cat, v_cat, slices)
        correction, info = self.image_spatial_layers[layer_idx](q, video, spatial)
        action_q = slices[0]
        out = base.clone()
        out[:, action_q] = out[:, action_q] + rearrange(correction, "b h s d -> b s (h d)")
        if layer_idx == self.num_layers - 1:
            with torch.no_grad():
                self._image_spatial_metrics = {
                    "metric_image_spatial_disagreement": float(
                        info["disagreement"].float().mean().item()
                    ),
                    "metric_disagreement_correction_rms": float(
                        correction.float().square().mean().sqrt().item()
                    ),
                }
        return out


def _upgrade_layout_mot(mot: MoT, cls: type[MoTActionModalBase]) -> None:
    mot.__class__ = cls
    mot._is_layout = None
    mot._is_layer_counter = 0
    mot._image_spatial_metrics = {}


def upgrade_prediction_level(
    mot: MoT, *, expert_hidden: int, device: torch.device, dtype: torch.dtype
) -> None:
    _upgrade_layout_mot(mot, MoTPredictionLevel)
    action = mot.mixtures["action"]
    action.__class__ = ActionDiTPredictionFusion
    action.prediction_fusion = PredictionLevelFusion(
        hidden_dim=int(action.hidden_dim),
        action_dim=int(action.action_dim),
        expert_hidden=int(expert_hidden),
    ).to(device=device, dtype=dtype)
    action._prediction_video_delta = None
    action._prediction_spatial_delta = None
    action._prediction_last_metrics = {}


def upgrade_common_private(mot: MoT, *, device: torch.device, dtype: torch.dtype) -> None:
    _upgrade_layout_mot(mot, MoTCommonPrivate)
    mot.image_spatial_layers = nn.ModuleList(
        [CommonPrivateLayer(mot.attn_head_dim) for _ in range(mot.num_layers)]
    ).to(device=device, dtype=dtype)
    mot._image_spatial_aux_loss = None


def upgrade_disagreement_refinement(
    mot: MoT, *, device: torch.device, dtype: torch.dtype
) -> None:
    _upgrade_layout_mot(mot, MoTDisagreementRefinement)
    mot.image_spatial_layers = nn.ModuleList(
        [DisagreementRefinementLayer(mot.attn_head_dim) for _ in range(mot.num_layers)]
    ).to(device=device, dtype=dtype)
