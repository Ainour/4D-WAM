"""Three isolated ablations of full-feature dynamic alpha.

The existing dynamic-alpha attention implementation is inherited unchanged.
Only gate construction/inputs differ; geometry, masks and readout stay shared.
"""

from __future__ import annotations

import json
import math

import torch
from einops import rearrange
from torch import nn

from .yrc_action_spatial_attn_middle_copy import MoTActionSpatialMiddleCopy
from .yrc_action_spatial_dynamic_alpha import (
    FullFeatureAlphaGate, MoTActionSpatialDynamicAlpha, conditional,
)
from .yrc_mot import MoT

VARIANTS = ("headwise", "aware", "bounded")


def _full_inputs(gate: FullFeatureAlphaGate, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Same full-channel normalization/concatenation as the original gate."""
    first = features[0]
    if first.ndim != 3 or any(
        feature.shape != first.shape or feature.shape[-1] != gate.width
        for feature in features
    ):
        raise ValueError("Gate inputs must have identical [B,A,full_attention_width] shapes")
    if gate.detach_inputs:
        features = tuple(feature.detach() for feature in features)
    action, video, native, copied = (
        feature.to(gate.input_linear.weight.dtype) for feature in features
    )
    return torch.cat((
        gate.action_norm(action), gate.video_norm(video),
        gate.spatial_norm(native), gate.spatial_norm(copied),
    ), dim=-1)


class HeadwiseAlphaGate(FullFeatureAlphaGate):
    """Keep the full inputs/hidden layer, output one alpha per attention head."""

    def __init__(self, width: int, *, num_heads: int, **kwargs) -> None:
        super().__init__(width, **kwargs)
        if num_heads < 1 or width % num_heads:
            raise ValueError("num_heads must divide the full attention width")
        self.num_heads = num_heads
        initial_bias = self.output_linear.bias.detach().clone()
        self.output_linear = nn.Linear(self.input_linear.out_features, num_heads)
        nn.init.zeros_(self.output_linear.weight)
        with torch.no_grad():
            self.output_linear.bias.copy_(initial_bias.expand(num_heads))

    def forward(self, action, video, spatial_native, spatial_copy) -> torch.Tensor:
        # Parent supports any last-layer width, returning [B,1,A,H].
        alpha = super().forward(action, video, spatial_native, spatial_copy)
        return alpha.squeeze(1).transpose(1, 2).unsqueeze(-1)


class AttentionAwareAlphaGate(FullFeatureAlphaGate):
    """Append two full spatial maps and two per-head candidate RMS values."""

    def __init__(self, width: int, *, num_heads: int, spatial_tokens: int, **kwargs) -> None:
        super().__init__(width, **kwargs)
        if num_heads < 1 or width % num_heads or spatial_tokens < 1:
            raise ValueError("Invalid head count or spatial token count")
        self.num_heads, self.spatial_tokens = num_heads, spatial_tokens
        self.evidence_width = 2 * num_heads * spatial_tokens + 2 * num_heads
        self.input_linear = nn.Linear(4 * width + self.evidence_width, self.input_linear.out_features)

    def forward(
        self, action: torch.Tensor, video: torch.Tensor,
        spatial_native: torch.Tensor, spatial_copy: torch.Tensor,
        *, evidence: torch.Tensor,
    ) -> torch.Tensor:
        joined = _full_inputs(self, (action, video, spatial_native, spatial_copy))
        if evidence.shape != (*action.shape[:2], self.evidence_width):
            raise ValueError("Attention evidence shape does not match the head/grid geometry")
        if self.detach_inputs:
            evidence = evidence.detach()
        joined = torch.cat((joined, evidence.to(joined.dtype)), dim=-1)
        logits = self.output_linear(self.activation(self.input_linear(joined))).float()
        return (self.alpha_min + (1 - 2 * self.alpha_min) * logits.sigmoid()).unsqueeze(1)


class BoundedCorrectionAlphaGate(FullFeatureAlphaGate):
    """Learn a static layer preference plus delta in [-max_delta,max_delta] logit units."""

    def __init__(self, width: int, *, max_delta: float = 1.0, **kwargs) -> None:
        super().__init__(width, **kwargs)
        if not math.isfinite(max_delta) or max_delta <= 0:
            raise ValueError("max_delta must be finite and positive")
        self.max_delta = float(max_delta)
        self.prior_logit = nn.Parameter(self.output_linear.bias.detach().clone())
        # No second free output bias; the explicit prior carries the static offset.
        self.output_linear = nn.Linear(self.input_linear.out_features, 1, bias=False)
        nn.init.zeros_(self.output_linear.weight)

    def forward_with_details(
        self, action: torch.Tensor, video: torch.Tensor,
        spatial_native: torch.Tensor, spatial_copy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        joined = _full_inputs(self, (action, video, spatial_native, spatial_copy))
        logits = self.output_linear(self.activation(self.input_linear(joined))).float()
        delta = self.max_delta * logits.tanh()
        prior = self.prior_logit.float()
        alpha = self.alpha_min + (1 - 2 * self.alpha_min) * (prior + delta).sigmoid()
        static_alpha = self.alpha_min + (1 - 2 * self.alpha_min) * prior.sigmoid()
        return alpha.unsqueeze(1), delta, static_alpha

    def forward(self, action, video, spatial_native, spatial_copy) -> torch.Tensor:
        return self.forward_with_details(action, video, spatial_native, spatial_copy)[0]


def attention_evidence(
    native: torch.Tensor, copied: torch.Tensor,
    native_read: torch.Tensor, copied_read: torch.Tensor,
) -> torch.Tensor:
    """[B,H,A,S] maps + [B,H,A,Dh] readouts -> [B,A,2HS+2H].

    Preserve all grid entries, with head-major row-major ordering. log1p RMS
    retains magnitude information lost by LayerNorm without unbounded scaling.
    """
    maps = [rearrange(conditional(p), "b h a s -> b a (h s)") for p in (native, copied)]
    magnitudes = [
        read.float().square().mean(-1).clamp_min(1e-12).sqrt().log1p().transpose(1, 2)
        for read in (native_read, copied_read)
    ]
    return torch.cat((*maps, *magnitudes), dim=-1)


def upgrade_dynamic_alpha_variant(
    mot: MoT, *, variant: str, hidden_dim: int = 128, alpha_init: float = 0.9,
    alpha_min: float = 0.05, detach_inputs: bool = True, max_delta: float | None = None,
) -> MoT:
    """Install exactly one new gate family on one native-mask Preserve-mass MoT."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown dynamic-alpha variant: {variant}")
    if not isinstance(mot, MoTActionSpatialMiddleCopy) or hasattr(mot, "as_alpha_signature"):
        raise ValueError("Expected an unmodified Preserve-mass MoT")
    if set(mot.as_copy_middle_layers) != set(range(mot.num_layers)) or mot.as_copy_scale != 1:
        raise ValueError("Requires all-layer Preserve-mass with as_copy_scale=1")
    if mot.expert_order != ["video", "spatial", "action"]:
        raise ValueError("Expected video/spatial/action expert order")
    if variant != "bounded" and max_delta is not None:
        raise ValueError("max_delta is only valid for the bounded variant")
    if variant == "bounded" and max_delta is None:
        max_delta = 1.0
    if variant == "bounded":
        max_delta = float(max_delta)
    width = mot.num_heads * mot.attn_head_dim
    spatial_tokens = math.prod(mot.as_copy_head_grid_hw)
    common = dict(hidden_dim=hidden_dim, alpha_init=alpha_init,
                  alpha_min=alpha_min, detach_inputs=detach_inputs)

    def make_gate() -> FullFeatureAlphaGate:
        if variant == "headwise":
            return HeadwiseAlphaGate(width, num_heads=mot.num_heads, **common)
        if variant == "aware":
            return AttentionAwareAlphaGate(
                width, num_heads=mot.num_heads, spatial_tokens=spatial_tokens, **common,
            )
        return BoundedCorrectionAlphaGate(width, max_delta=max_delta, **common)

    reference = next(mot.parameters())
    gates = nn.ModuleList([make_gate() for _ in range(mot.num_layers)]).to(
        device=reference.device, dtype=reference.dtype,
    )
    signature = json.dumps({
        "version": 1, "mode": f"dynamic_alpha_{variant}", "width": width,
        "num_heads": mot.num_heads, "num_layers": mot.num_layers,
        "hidden_dim": hidden_dim, "alpha_init": alpha_init, "alpha_min": alpha_min,
        "detach_inputs": detach_inputs, "max_delta": max_delta,
        "video_grid": mot.as_copy_video_grid_hw, "head_grid": mot.as_copy_head_grid_hw,
        "omega_grid": mot.as_copy_omega_grid_hw,
        "evidence": "native_map,copied_map,log1p_native_rms,log1p_copied_rms" if variant == "aware" else None,
    }, sort_keys=True).encode()
    mot.__class__ = MoTDynamicAlphaVariant
    mot.as_dynamic_alpha_variant = variant
    mot.as_dynamic_alpha_gates = gates
    mot.register_buffer("as_alpha_signature", torch.tensor(
        list(signature), dtype=torch.uint8, device=reference.device,
    ))
    mot.reset_layer_alpha()
    return mot


class MoTDynamicAlphaVariant(MoTActionSpatialDynamicAlpha):
    """Reuse identical joint/cache/mask/effective-attention math for all variants."""

    def _predict_alpha(
        self, q_action: torch.Tensor, v_head: torch.Tensor, v_spatial: torch.Tensor,
        head: torch.Tensor, native: torch.Tensor, guided: torch.Tensor, layer_idx: int,
    ) -> torch.Tensor:
        gate = self.as_dynamic_alpha_gates[layer_idx]
        if gate.detach_inputs:
            q_action, v_head, v_spatial, head, native, guided = (
                tensor.detach() for tensor in (q_action, v_head, v_spatial, head, native, guided)
            )
        head_read = conditional(head).to(v_head.dtype) @ v_head
        native_read = conditional(native).to(v_spatial.dtype) @ v_spatial
        copied_read = conditional(guided).to(v_spatial.dtype) @ v_spatial
        features = (q_action, *(rearrange(t, "b h a d -> b a (h d)")
                                for t in (head_read, native_read, copied_read)))
        details = {}
        if self.as_dynamic_alpha_variant == "aware":
            alpha = gate(*features, evidence=attention_evidence(native, guided, native_read, copied_read))
        elif self.as_dynamic_alpha_variant == "bounded":
            alpha, delta, prior = gate.forward_with_details(*features)
            details = {
                "prior_alpha": prior.detach().mean(),
                "delta_logit_mean": delta.detach().mean(),
                "delta_logit_abs_max": delta.detach().abs().max(),
                "delta_logit_std": delta.detach().std(unbiased=False),
                "delta_slope_mean": (
                    gate.max_delta * (1 - (delta.detach() / gate.max_delta).square())
                ).mean(),
                "alpha_minus_prior_rms": (alpha.detach() - prior.detach()).square().mean().sqrt(),
            }
        else:
            alpha = gate(*features)
            for h in range(alpha.shape[1]):
                details[f"head_{h:02d}_alpha_mean"] = alpha[:, h].detach().mean()
                details[f"head_{h:02d}_alpha_std"] = alpha[:, h].detach().std(unbiased=False)
        with torch.no_grad():
            gap = (copied_read.float() - native_read.float()).square().mean().sqrt()
            scale = (
                copied_read.float().square().mean() + native_read.float().square().mean()
            ).sqrt().clamp_min(1e-12)
            details["candidate_gap_rms"] = gap
            details["candidate_gap_relative"] = gap / scale
        self._as_alpha_metrics.update({
            f"metric_as_dynamic_alpha/{name}/layer_{layer_idx:02d}": value.detach()
            for name, value in details.items()
        })
        return alpha

    @torch.no_grad()
    def _record_dynamic_readout(self, layer, *args, **kwargs) -> None:
        super()._record_dynamic_readout(layer, *args, **kwargs)
        if self._record_enabled and not self.training and (
            self._record_layers is None or layer in self._record_layers
        ):
            info = self._attn_weights_buffer[-1]
            info["as_dynamic_alpha_variant"] = self.as_dynamic_alpha_variant
            info["attention_semantics"] = f"dynamic_alpha_{self.as_dynamic_alpha_variant}_effective_weights"
