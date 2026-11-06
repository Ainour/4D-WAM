"""Two isolated MoEs: fuse aligned K/V first, or route autonomous attention heads.

Experts are independent per existing output head. Routing is dense/soft; this
experiment adds capacity, not sparse-compute acceleration. All math is FP32.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .yrc_as_copy_refinement import MoTASCopyRefinement, install_refinement
from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


def masked_distribution(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Softmax with exactly zero, finite output for entirely masked rows."""
    allowed = allowed.bool()
    visible = allowed.any(-1, keepdim=True)
    safe = logits.float().masked_fill(~allowed, -torch.inf)
    safe = torch.where(visible, safe, torch.zeros_like(safe))
    return safe.softmax(-1) * allowed


class ModalityExperts(nn.Module):
    """Per-head expert projections, with E video and E spatial candidates.

    Pixel routing: [B,H,N,2E], independent of action queries.
    Attention routing: [B,H,A,2E], conditioned on Q and both native reads.
    """

    def __init__(self, heads: int, dim: int, *, mode: str,
                 experts_per_modality: int = 2, temperature: float = 1.0,
                 init_std: float = 0.01) -> None:
        super().__init__()
        if mode not in {"pixel", "attention"}:
            raise ValueError("mode must be pixel or attention")
        if isinstance(experts_per_modality, bool) or not isinstance(experts_per_modality, int) or experts_per_modality < 1:
            raise ValueError("experts_per_modality must be a positive integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(init_std) or init_std < 0:
            raise ValueError("init_std must be finite and nonnegative")
        self.mode, self.count, self.dim = mode, experts_per_modality, dim
        self.temperature, self.init_std = float(temperature), float(init_std)
        total = 2 * self.count
        self.projection = nn.Parameter(torch.empty(heads, total, dim, dim))
        if mode == "pixel":
            self.value_projection = nn.Parameter(torch.empty(heads, total, dim, dim))
        self.router_weight = nn.Parameter(torch.empty(heads, (2 if mode == "pixel" else 3) * dim, total))
        self.router_bias = nn.Parameter(torch.empty(heads, total))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.projection, std=self.init_std / math.sqrt(self.dim))
        if self.mode == "pixel":
            nn.init.normal_(self.value_projection, std=self.init_std / math.sqrt(self.dim))
        nn.init.normal_(self.router_weight, std=self.init_std / math.sqrt(self.router_weight.shape[1]))
        nn.init.zeros_(self.router_bias)

    def route(self, *features: torch.Tensor) -> torch.Tensor:
        normalized = [F.layer_norm(x.float(), (self.dim,)) for x in features]
        logits = torch.einsum("bhnd,hde->bhne", torch.cat(normalized, -1), self.router_weight.float())
        return ((logits + self.router_bias.float()[None, :, None]) / self.temperature).softmax(-1)

    def pixel(self, kv: torch.Tensor, ks: torch.Tensor, vv: torch.Tensor,
              vs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse aligned keys/values [B,H,N,D] before any action query reads them."""
        gates = self.route(kv, ks)
        keys = torch.stack([kv] * self.count + [ks] * self.count, dim=2).float()
        values = torch.stack([vv] * self.count + [vs] * self.count, dim=2).float()
        keys = keys + torch.einsum("bhend,hedf->bhenf", keys, self.projection.float())
        values = values + torch.einsum("bhend,hedf->bhenf", values, self.value_projection.float())
        return (torch.einsum("bhne,bhend->bhnd", gates, keys),
                torch.einsum("bhne,bhend->bhnd", gates, values), gates, values)

    def attention(self, q: torch.Tensor, kv: torch.Tensor, ks: torch.Tensor,
                  vv: torch.Tensor, vs: torch.Tensor, video_allowed: torch.Tensor,
                  spatial_allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expert distributions [B,H,E,A,N] and per-action/head gates."""
        queries = q.float().unsqueeze(2) + torch.einsum(
            "bhad,hedf->bheaf", q.float(), self.projection.float(),
        )
        video_logits = torch.einsum("bheaf,bhnf->bhean", queries[:, :, :self.count], kv.float()) / math.sqrt(self.dim)
        spatial_logits = torch.einsum("bheaf,bhnf->bhean", queries[:, :, self.count:], ks.float()) / math.sqrt(self.dim)
        spatial = masked_distribution(spatial_logits, spatial_allowed)
        # Video experts only address positions visible in both modalities.
        shared_allowed = video_allowed & spatial_allowed
        video = masked_distribution(video_logits, shared_allowed)
        video = torch.where(shared_allowed.any(-1, keepdim=True), video, spatial)
        native_video = masked_distribution(q.float() @ kv.float().transpose(-1, -2) / math.sqrt(self.dim), video_allowed)
        native_spatial = masked_distribution(q.float() @ ks.float().transpose(-1, -2) / math.sqrt(self.dim), spatial_allowed)
        gates = self.route(q, native_video @ vv.float(), native_spatial @ vs.float())
        return torch.cat((video, spatial), dim=2), gates


class MoTVideoSpatialMoE(MoTASCopyRefinement):
    """Shared lifecycle; subclasses fix fusion order and checkpoint identity."""

    def _mixed_attention(self, q_cat: torch.Tensor, k_cat: torch.Tensor,
                         v_cat: torch.Tensor, attention_mask: torch.Tensor,
                         layer_idx: int = 0, expert_order=None, seq_lens=None,
                         query_mode: str = "joint", key_expert_order=None,
                         key_seq_lens=None) -> torch.Tensor:
        if self._attention_intervention:
            raise ValueError("Generic interventions are unsupported for video/spatial MoE")
        base = MoT._mixed_attention(
            self, q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        if query_mode in {"video_prefill", "video_spatial_prefill"}:
            return base
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None or attention_mask.ndim != 2 or attention_mask.dtype != torch.bool:
            raise ValueError("MoE requires explicit action layout and 2D boolean mask")
        action, first_video, spatial = slices
        count = self.as_copy_head_grid_hw[0] * self.as_copy_head_grid_hw[1]
        if spatial.stop - spatial.start != count:
            raise ValueError("MoE requires one spatial token per head-camera grid position")
        video = slice(first_video.start, first_video.start + count)
        mask = attention_mask[action]
        video_allowed, spatial_allowed = mask[:, video], mask[:, spatial]
        module = self.as_refiners[int(layer_idx)]

        def split(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(value.shape[0], value.shape[1], self.num_heads, self.attn_head_dim).transpose(1, 2).float()

        with torch.autocast(device_type=q_cat.device.type, enabled=False):
            q = split(q_cat[:, action])
            kv, ks = split(k_cat[:, video]), split(k_cat[:, spatial])
            vv, vs = split(v_cat[:, video]), split(v_cat[:, spatial])
            joint = self._joint_attention(q_cat[:, action], k_cat, mask, num_heads=self.num_heads)
            native_s, native_v = joint[..., spatial], joint[..., video]
            if module.mode == "pixel":
                # A single fused memory cannot represent modality-specific visibility.
                if not torch.equal(video_allowed, spatial_allowed):
                    raise ValueError("Pixel MoE requires matching head-video/spatial visibility per position")
                keys, values, gates, expert_values = module.pixel(kv, ks, vv, vs)
                p = masked_distribution(q @ keys.transpose(-1, -2) / math.sqrt(self.attn_head_dim), spatial_allowed)
                mass = native_s.sum(-1, keepdim=True) + native_v.sum(-1, keepdim=True)
                weights = p * mass
                expert_reads = torch.einsum("bhan,bhne,bhend->bhead", weights, gates, expert_values)
                read = weights @ values
                old = native_s @ vs + native_v @ vv
                video_weights = weights * gates[..., :module.count].sum(-1).unsqueeze(-2)
                spatial_weights = weights * gates[..., module.count:].sum(-1).unsqueeze(-2)
                distributions = p.unsqueeze(2)
            else:
                distributions, gates = module.attention(q, kv, ks, vv, vs, video_allowed, spatial_allowed)
                mass = native_s.sum(-1, keepdim=True)
                weights = torch.einsum("bhae,bhean->bhan", gates, distributions) * mass
                expert_reads = (distributions @ vs.unsqueeze(2)) * gates.permute(0, 1, 3, 2).unsqueeze(-1) * mass.unsqueeze(2)
                read = weights @ vs
                old = native_s @ vs
                video_weights, spatial_weights = native_v, weights
            correction = (read - old).transpose(1, 2).flatten(2).to(base.dtype)
        out = base.clone()
        out[:, action] += correction
        record_branch_effect(self, mechanism=self.refinement_name, layer_idx=int(layer_idx),
                             receiver="action", base=base[:, action], correction=correction,
                             query_mode=query_mode)
        self._record_moe(int(layer_idx), action, video, spatial, joint, gates,
                         distributions, weights, video_weights, spatial_weights,
                         expert_reads, read, mass, out[:, action])
        return out

    @torch.no_grad()
    def _record_moe(self, layer, action, video, spatial, joint, gates,
                    distributions, weights, video_weights, spatial_weights,
                    expert_reads, read, mass, mixed) -> None:
        module = self.as_refiners[layer]
        def rms(x):
            return x.float().square().mean().sqrt()
        self._save_metrics(layer, {
            "gate_mean": gates.mean(), "gate_std": gates.std(unbiased=False),
            "video_gate": gates[..., :module.count].sum(-1).mean(),
            "spatial_gate": gates[..., module.count:].sum(-1).mean(),
            "router_entropy": -(gates * gates.clamp_min(1e-30).log()).sum(-1).mean(),
            "expert_entropy": -(distributions * distributions.clamp_min(1e-30).log()).sum(-1).mean(),
            "expert_top10_mass": distributions.topk(min(10, distributions.shape[-1]), -1).values.sum(-1).mean(),
            "mass_error": (weights.sum(-1) - mass.squeeze(-1)).abs().max(),
            "video_expert_read_rms": rms(expert_reads[:, :, :module.count].sum(2)),
            "spatial_expert_read_rms": rms(expert_reads[:, :, module.count:].sum(2)),
            "fused_read_rms": rms(read), "mixed_read_rms": rms(mixed),
            **{f"expert_{i}_gate": gates[..., i].mean() for i in range(2 * module.count)},
        })
        # Only autonomous-attention variant is a pure spatial readout.
        if module.mode == "attention":
            self._as_spatial_reads[layer] = read.transpose(1, 2).flatten(2).to(mixed.dtype).detach()
        if self._record_enabled and not self.training and (self._record_layers is None or layer in self._record_layers):
            info = self._attn_weights_buffer[-1]
            if int(info["layer_idx"]) != layer:
                raise RuntimeError("MoE recorder layer mismatch")
            recorded = info["attn_weights"].clone()
            recorded[:, :, action, video] = video_weights
            recorded[:, :, action, spatial] = spatial_weights
            info.update({
                "attn_weights": recorded, "attn_weights_avg": recorded.mean(1),
                "vs_moe_mode": module.mode,
                "vs_moe_gates": gates.detach(),
                "vs_moe_expert_distributions": distributions.detach(),
                "vs_moe_expert_reads": expert_reads.detach(),
                "vs_moe_native_action_attention": joint.detach(),
                "vs_moe_effective_grid_weights": weights.detach(),
                "attention_semantics": ("pixel_moe_source_coefficients_on_projected_values" if module.mode == "pixel"
                                        else "attention_moe_effective_spatial_weights"),
            })


class MoTPixelVideoSpatialMoE(MoTVideoSpatialMoE):
    refinement_name = "vs_pixel_moe"


class MoTAttentionVideoSpatialMoE(MoTVideoSpatialMoE):
    refinement_name = "vs_attention_moe"


def upgrade_video_spatial_moe(mot: MoT, *, mode: str, experts_per_modality: int = 2,
                              temperature: float = 1.0, init_std: float = 0.01) -> MoT:
    """Install independent experts on one model; keep all legacy instances intact."""
    modules = nn.ModuleList([ModalityExperts(
        mot.num_heads, mot.attn_head_dim, mode=mode,
        experts_per_modality=experts_per_modality, temperature=temperature, init_std=init_std,
    ) for _ in range(mot.num_layers)])
    return install_refinement(
        mot, mot_class=MoTPixelVideoSpatialMoE if mode == "pixel" else MoTAttentionVideoSpatialMoE,
        modules=modules, settings={"experts_per_modality": experts_per_modality,
                                   "temperature": float(temperature), "init_std": float(init_std),
                                   "routing": "dense_softmax",
                                   "mass": "head_video_plus_spatial" if mode == "pixel" else "spatial"},
    )
