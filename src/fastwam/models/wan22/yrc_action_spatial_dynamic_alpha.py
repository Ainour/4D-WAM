"""Feature-conditioned spatial readout with full-width gate inputs.

Each layer predicts [B, 1, A, 1] alpha from rotary action queries and three
conditional value readouts. There are no per-modality bottleneck projections.
Only first-frame head video and current spatial enter the gate.
"""

from __future__ import annotations

import json
import math

import torch
from einops import rearrange
from torch import nn

from .yrc_action_spatial_attn_copy import copy_head_attention_to_spatial
from .yrc_action_spatial_attn_middle_copy import MoTActionSpatialMiddleCopy
from .yrc_action_spatial_layer_alpha import (
    MoTActionSpatialLayerAlpha, blend_spatial_weights,
)
from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


def conditional(weights: torch.Tensor) -> torch.Tensor:
    """Normalize on keys in fp32; an entirely masked row remains zero."""
    weights = weights.float()
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)


class FullFeatureAlphaGate(nn.Module):
    """Four [B,A,D] inputs -> [B,1,A,1], shared across heads, no preprojection."""

    def __init__(
        self, width: int, hidden_dim: int = 128, alpha_init: float = 0.9,
        alpha_min: float = 0.05, detach_inputs: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(hidden_dim, int) or isinstance(hidden_dim, bool) or hidden_dim < 1:
            raise ValueError("Gate hidden_dim must be a positive integer")
        if width < 1:
            raise ValueError("Gate width must be positive")
        if not math.isfinite(alpha_min) or not 0 <= alpha_min < 0.5:
            raise ValueError("alpha_min must be finite and in [0, 0.5)")
        if not math.isfinite(alpha_init) or not alpha_min < alpha_init < 1 - alpha_min:
            raise ValueError("alpha_init must lie strictly inside the alpha bounds")
        if not isinstance(detach_inputs, bool):
            raise TypeError("detach_inputs must be bool")
        self.width = width
        self.alpha_min = alpha_min
        self.detach_inputs = detach_inputs
        self.action_norm = nn.LayerNorm(width)
        self.video_norm = nn.LayerNorm(width)
        self.spatial_norm = nn.LayerNorm(width)  # shared by both candidate reads
        self.input_linear = nn.Linear(4 * width, hidden_dim)
        self.output_linear = nn.Linear(hidden_dim, 1)
        self.activation = nn.SiLU()
        nn.init.zeros_(self.output_linear.weight)
        initial_probability = (alpha_init - alpha_min) / (1 - 2 * alpha_min)
        nn.init.constant_(
            self.output_linear.bias,
            math.log(initial_probability / (1 - initial_probability)),
        )

    def forward(
        self, action: torch.Tensor, video: torch.Tensor,
        spatial_native: torch.Tensor, spatial_copy: torch.Tensor,
    ) -> torch.Tensor:
        features = (action, video, spatial_native, spatial_copy)
        if action.ndim != 3 or any(
            feature.shape != action.shape or feature.shape[-1] != self.width
            for feature in features
        ):
            raise ValueError("Gate inputs must all have shape [B,A,full_attention_width]")
        if self.detach_inputs:
            features = tuple(feature.detach() for feature in features)
        # Respect explicit bf16 model conversion even without autocast.
        features = tuple(feature.to(self.input_linear.weight.dtype) for feature in features)
        action, video, spatial_native, spatial_copy = features
        joined = torch.cat((
            self.action_norm(action), self.video_norm(video),
            self.spatial_norm(spatial_native), self.spatial_norm(spatial_copy),
        ), dim=-1)
        logits = self.output_linear(self.activation(self.input_linear(joined))).float()
        alpha = self.alpha_min + (1 - 2 * self.alpha_min) * logits.sigmoid()
        return alpha.unsqueeze(1)


def upgrade_to_dynamic_alpha(
    mot: MoT, *, hidden_dim: int = 128, alpha_init: float = 0.9,
    alpha_min: float = 0.05, detach_inputs: bool = True,
) -> MoT:
    """Upgrade only this all-layer native-mask Preserve-mass instance."""
    if not isinstance(mot, MoTActionSpatialMiddleCopy):
        raise TypeError("Dynamic alpha requires a Preserve-mass MoT")
    if hasattr(mot, "as_alpha_signature"):
        raise ValueError("Cannot replace an already upgraded alpha variant")
    if set(mot.as_copy_middle_layers) != set(range(mot.num_layers)):
        raise ValueError("Dynamic alpha requires all layers")
    if mot.as_copy_scale != 1.0:
        raise ValueError("Use as_dynamic_alpha_init, not as_copy_scale")
    if mot.expert_order != ["video", "spatial", "action"]:
        raise ValueError("Dynamic alpha requires video/spatial/action key order")
    width = mot.num_heads * mot.attn_head_dim
    reference = next(mot.parameters())
    gates = nn.ModuleList([
        FullFeatureAlphaGate(width, hidden_dim, alpha_init, alpha_min, detach_inputs)
        for _ in range(mot.num_layers)
    ]).to(device=reference.device, dtype=reference.dtype)
    signature = json.dumps({
        "version": 1, "mode": "dynamic_alpha_full_features", "width": width,
        "num_layers": mot.num_layers, "hidden_dim": hidden_dim,
        "alpha_init": alpha_init, "alpha_min": alpha_min, "detach_inputs": detach_inputs,
        "video_grid": mot.as_copy_video_grid_hw, "head_grid": mot.as_copy_head_grid_hw,
        "omega_grid": mot.as_copy_omega_grid_hw,
        "features": "rotary_action_q,head_v,native_s_v,copied_s_v",
    }, sort_keys=True).encode()
    mot.__class__ = MoTActionSpatialDynamicAlpha
    mot.as_dynamic_alpha_gates = gates
    mot.register_buffer("as_alpha_signature", torch.tensor(
        list(signature), dtype=torch.uint8, device=reference.device,
    ))
    mot.reset_layer_alpha()
    return mot


class MoTActionSpatialDynamicAlpha(MoTActionSpatialLayerAlpha):
    """Reuse alpha lifecycle/signature checks, replace scalar-alpha computation."""

    def _copy_dynamic_head(
        self, attention: torch.Tensor, spatial_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return spatial guidance and original head weights; grid by default."""
        return copy_head_attention_to_spatial(
            attention, mode="grid", spatial_len=spatial_len,
            video_grid_hw=self.as_copy_video_grid_hw,
            head_grid_hw=self.as_copy_head_grid_hw,
            omega_grid_hw=self.as_copy_omega_grid_hw, latent_to_patch=None,
        )

    def _predict_alpha(
        self, q_action: torch.Tensor, v_head: torch.Tensor, v_spatial: torch.Tensor,
        head: torch.Tensor, native: torch.Tensor, guided: torch.Tensor, layer_idx: int,
    ) -> torch.Tensor:
        gate = self.as_dynamic_alpha_gates[layer_idx]
        # Detach before aggregation to avoid building an unused backbone graph.
        if gate.detach_inputs:
            q_action, v_head, v_spatial, head, native, guided = (
                tensor.detach() for tensor in (q_action, v_head, v_spatial, head, native, guided)
            )

        def read(weights: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
            result = conditional(weights).to(values.dtype) @ values
            return rearrange(result, "b h a d -> b a (h d)")

        return gate(q_action, read(head, v_head), read(native, v_spatial), read(guided, v_spatial))

    def _mixed_attention(
        self, q_cat: torch.Tensor, k_cat: torch.Tensor, v_cat: torch.Tensor,
        attention_mask: torch.Tensor, layer_idx: int = 0,
        expert_order=None, seq_lens=None, query_mode: str = "joint",
        key_expert_order=None, key_seq_lens=None,
    ) -> torch.Tensor:
        if self._attention_intervention:
            raise ValueError("Generic attention intervention is not supported on dynamic alpha")
        base = MoT._mixed_attention(
            self, q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        if query_mode in {"video_prefill", "video_spatial_prefill"}:
            return base
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None:
            raise ValueError("Dynamic alpha requires an explicit valid action layout")
        action_q, first_video, spatial = slices
        action_mask = attention_mask[action_q] if q_cat.shape[1] == k_cat.shape[1] else attention_mask
        with torch.autocast(device_type=q_cat.device.type, enabled=False):
            joint = self._joint_attention(
                q_cat[:, action_q], k_cat, action_mask, num_heads=self.num_heads,
            )
        native = joint[..., spatial]
        copied, head = self._copy_dynamic_head(
            joint[..., first_video], native.shape[-1],
        )
        allowed_head = copied * action_mask[..., spatial].to(copied.dtype)
        # Conditional copied distribution, with native fallback for empty rows.
        guided = conditional(allowed_head)
        guided = torch.where(
            allowed_head.sum(-1, keepdim=True) > 0, guided, conditional(native),
        )
        values = rearrange(v_cat[:, spatial], "b s (h d) -> b h s d", h=self.num_heads)
        # Head is the full-width TOP region: row-major head keys form this prefix.
        head_count = self.as_copy_head_grid_hw[0] * self.as_copy_head_grid_hw[1]
        v_head = rearrange(
            v_cat[:, first_video][:, :head_count], "b s (h d) -> b h s d", h=self.num_heads,
        )
        alpha = self._predict_alpha(
            q_cat[:, action_q], v_head, values, head, native, guided, int(layer_idx),
        )
        effective, matched = blend_spatial_weights(native, allowed_head, alpha)
        correction = rearrange(
            (effective - native).to(values.dtype) @ values, "b h a d -> b a (h d)",
        )
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self, mechanism="as_copy_dynamic_alpha", layer_idx=int(layer_idx),
            receiver="action", base=base[:, action_q], correction=correction,
            query_mode=query_mode,
        )
        self._record_dynamic_readout(
            int(layer_idx), action_q, spatial, native, matched, effective,
            alpha, head, values, base[:, action_q], correction,
        )
        return out

    @torch.no_grad()
    def _record_dynamic_readout(
        self, layer: int, action_q: slice, spatial: slice,
        native: torch.Tensor, matched: torch.Tensor, effective: torch.Tensor,
        alpha: torch.Tensor, head: torch.Tensor, values: torch.Tensor,
        base: torch.Tensor, correction: torch.Tensor,
    ) -> None:
        def rms(value: torch.Tensor) -> torch.Tensor:
            return value.float().square().mean().sqrt()

        native_out = ((1 - alpha) * native).to(values.dtype) @ values
        guided_out = (alpha * matched).to(values.dtype) @ values
        base_rms = rms(base).clamp_min(1e-12)
        distribution = conditional(effective)
        margin = self.as_dynamic_alpha_gates[layer].alpha_min
        sigmoid_alpha = (alpha - margin) / (1 - 2 * margin)
        metrics = {
            "alpha_mean": alpha.mean(), "alpha_std": alpha.std(unbiased=False),
            "alpha_min": alpha.min(), "alpha_max": alpha.max(),
            "alpha_slope": ((1 - 2 * margin) * sigmoid_alpha * (1 - sigmoid_alpha)).mean(),
            "spatial_mass": native.sum(-1).mean(), "head_mass": head.sum(-1).mean(),
            "native_component_rms": rms(native_out), "guided_component_rms": rms(guided_out),
            "spatial_output_to_base_rms": rms(native_out + guided_out) / base_rms,
            "redistribution_to_base_rms": rms(correction) / base_rms,
            "mass_error": (effective.sum(-1) - native.sum(-1)).abs().max(),
            "spatial_entropy": -(distribution * distribution.clamp_min(1e-20).log()).sum(-1).mean(),
            "spatial_top10_mass": distribution.topk(min(10, distribution.shape[-1]), dim=-1).values.sum(-1).mean(),
        }
        self._as_alpha_metrics.update({
            f"metric_as_dynamic_alpha/{name}/layer_{layer:02d}": value.detach()
            for name, value in metrics.items()
        })
        if self._record_enabled and not self.training and (
            self._record_layers is None or layer in self._record_layers
        ):
            info = self._attn_weights_buffer[-1]
            if int(info["layer_idx"]) != layer:
                raise RuntimeError("Dynamic-alpha recorder layer mismatch")
            recorded = info["attn_weights"].clone()
            recorded[:, :, action_q, spatial] = effective
            info.update({
                "attn_weights": recorded, "attn_weights_avg": recorded.mean(1),
                "as_dynamic_alpha": alpha.detach(),
                "as_alpha_native_spatial": native.detach(),
                "as_alpha_guided_spatial": matched.detach(),
                "as_alpha_effective_spatial": effective.detach(),
                "attention_semantics": "dynamic_alpha_effective_weights",
            })
