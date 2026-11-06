"""Action-token routing of actual attention heads after Preserve-mass readout.

All Q/K/V heads are evaluated by the existing dense attention kernel. Top-k
controls which head outputs enter the action output projection, not compute
dispatch. Spatial mass is preserved inside each head BEFORE head scaling.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .yrc_as_copy_refinement import MoTASCopyRefinement, install_refinement
from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


class ActionHeadRouter(nn.Module):
    """Full action Q [B,A,H*D] -> shared + top-k head gains [B,H,A,1].

The first ``shared_heads`` are always selected. Softmax over all selected
logits is multiplied by H: zero logits with every head selected gives gain 1.
For sparse routing this normalizes gain sum, not output norm or spatial mass.
"""

    def __init__(
        self, width: int, num_heads: int, shared_heads: int,
        top_k: int, temperature: float = 1.0, init_std: float = 0.01,
    ) -> None:
        super().__init__()
        for name, value in {"width": width, "num_heads": num_heads,
                            "shared_heads": shared_heads, "top_k": top_k}.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if width % num_heads or not 1 <= shared_heads < num_heads:
            raise ValueError("width must divide into heads; shared_heads must be in [1,H)")
        if not 1 <= top_k <= num_heads - shared_heads:
            raise ValueError("top_k must be in [1,H-shared_heads]")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(init_std) or init_std < 0:
            raise ValueError("init_std must be finite and nonnegative")
        self.width, self.num_heads = width, num_heads
        self.shared_heads, self.top_k = shared_heads, top_k
        self.temperature, self.init_std = float(temperature), float(init_std)
        self.score = nn.Linear(width, num_heads)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Small independent logits avoid deterministic ties in sparse routing."""
        nn.init.normal_(self.score.weight, std=self.init_std / math.sqrt(self.width))
        nn.init.zeros_(self.score.bias)

    def forward(
        self, action_query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if action_query.ndim != 3 or action_query.shape[-1] != self.width:
            raise ValueError("Router requires [B,A,H*D] action queries")
        with torch.autocast(device_type=action_query.device.type, enabled=False):
            features = F.layer_norm(action_query.float(), (self.width,))
            logits = F.linear(features, self.score.weight.float(), self.score.bias.float())
            logits = logits / self.temperature
            routed_logits = logits[..., self.shared_heads:]
            indices = routed_logits.topk(self.top_k, dim=-1).indices
            routed_selected = torch.zeros_like(routed_logits, dtype=torch.bool)
            routed_selected.scatter_(-1, indices, True)
            selected = torch.cat((
                torch.ones_like(logits[..., :self.shared_heads], dtype=torch.bool),
                routed_selected,
            ), dim=-1)
            gains = self.num_heads * logits.masked_fill(~selected, -torch.inf).softmax(-1)
            # Local batch/action average. The detached hard load is normalized
            # by k, so uniform routing has balance loss 1 for every k.
            probability = routed_logits.softmax(-1)
            load = routed_selected.float().mean(dim=(0, 1)) / self.top_k
            balance = routed_logits.shape[-1] * (load * probability.mean(dim=(0, 1))).sum()
        return gains.transpose(1, 2).unsqueeze(-1), balance, {
            "selected": selected.transpose(1, 2).unsqueeze(-1),
            "routed_probability": probability,
        }


class MoTASCopyHeadMoE(MoTASCopyRefinement):
    """Preserve-mass per head, then route complete action head outputs."""

    refinement_name = "as_copy_head_moe"

    def reset_refinement(self) -> None:
        super().reset_refinement()
        self._head_moe_balance: dict[int, torch.Tensor] = {}

    def _refine_distribution(
        self, *, prior: torch.Tensor, **kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Exactly the copied prior, with the framework's explicit mask/fallback.
        return prior, {}

    def _mixed_attention(
        self, q_cat: torch.Tensor, k_cat: torch.Tensor, v_cat: torch.Tensor,
        attention_mask: torch.Tensor, layer_idx: int = 0,
        expert_order=None, seq_lens=None, query_mode: str = "joint",
        key_expert_order=None, key_seq_lens=None,
    ) -> torch.Tensor:
        preserve = super()._mixed_attention(
            q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        if query_mode in {"video_prefill", "video_spatial_prefill"}:
            return preserve
        action_q, _, _ = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        layer = int(layer_idx)
        gains, balance, details = self.as_refiners[layer](q_cat[:, action_q])
        before = preserve[:, action_q]
        heads = before.reshape(*before.shape[:2], self.num_heads, self.attn_head_dim).transpose(1, 2)
        routed = (heads * gains.to(heads.dtype)).transpose(1, 2).flatten(2)
        output = preserve.clone()
        output[:, action_q] = routed
        if self.training and torch.is_grad_enabled():
            self._head_moe_balance[layer] = balance
        record_branch_effect(
            self, mechanism="as_copy_head_moe_router", layer_idx=layer,
            receiver="action", base=before, correction=routed - before,
            query_mode=query_mode,
        )
        with torch.no_grad():
            # Inherited post-O diagnostics must use the routed spatial readout.
            spatial = self._as_spatial_reads[layer]
            spatial_heads = spatial.reshape(*spatial.shape[:2], self.num_heads, self.attn_head_dim).transpose(1, 2)
            weighted_spatial = spatial_heads * gains.to(spatial_heads.dtype)
            self._as_spatial_reads[layer] = weighted_spatial.transpose(1, 2).flatten(2)
            head_rms = heads.float().square().mean(dim=(0, 2, 3)).sqrt()
            routed_rms = (heads.float() * gains).square().mean(dim=(0, 2, 3)).sqrt()
            normalized_gains = gains / self.num_heads
            shared = self.as_refiners[layer].shared_heads
            routed_usage = details["selected"][:, shared:].float().mean(dim=(0, 2, 3))
            metrics = {
                "head_gain_mean": gains.mean(), "head_gain_std": gains.std(unbiased=False),
                "head_selection_count": details["selected"].float().sum(1).mean(),
                "head_route_entropy": -(normalized_gains * normalized_gains.clamp_min(1e-30).log()).sum(1).mean(),
                "head_route_balance": balance.detach(),
                "head_routed_spatial_rms": weighted_spatial.float().square().mean().sqrt(),
                "head_route_delta_rms": (routed - before).float().square().mean().sqrt(),
                "head_routed_rms_mean": routed_rms.mean(),
                "head_routed_rms_max": routed_rms.max(),
                "head_shared_gain_fraction": normalized_gains[:, :shared].sum(1).mean(),
                "head_routable_usage_min": routed_usage.min(),
                "head_routable_usage_max": routed_usage.max(),
            }
            self._save_metrics(layer, metrics)
            if self._record_enabled and not self.training and (
                self._record_layers is None or layer in self._record_layers
            ):
                info = self._attn_weights_buffer[-1]
                weights = info["attn_weights"].clone()
                conditional = weights[:, :, action_q].clone()
                weights[:, :, action_q] = conditional * gains
                info.update({
                    "attn_weights": weights, "attn_weights_avg": weights.mean(1),
                    "head_moe_preserve_attention": conditional,
                    "head_moe_gains": gains.detach(),
                    "head_moe_selected": details["selected"].detach(),
                    "head_moe_readout_rms": head_rms,
                    "head_moe_routed_rms": routed_rms,
                    "attention_semantics": "head_moe_gate_scaled_weights_rows_sum_to_gain",
                })
        return output


def upgrade_head_moe(
    mot: MoT, *, shared_heads: int = 6, top_k: int = 12,
    temperature: float = 1.0, init_std: float = 0.01,
    balance_weight: float = 0.01,
) -> MoT:
    """Upgrade one all-layer Preserve-mass instance; retain all Q/K/V/O weights."""
    if not math.isfinite(balance_weight) or balance_weight < 0:
        raise ValueError("balance_weight must be finite and nonnegative")
    settings = dict(shared_heads=shared_heads, top_k=top_k,
                    temperature=temperature, init_std=init_std,
                    balance_weight=balance_weight,
                    gate_normalization="H_times_selected_softmax",
                    routing_input="full_rotary_action_query")
    routers = nn.ModuleList([
        ActionHeadRouter(mot.num_heads * mot.attn_head_dim, mot.num_heads,
                         shared_heads, top_k, temperature, init_std)
        for _ in range(mot.num_layers)
    ])
    return install_refinement(mot, mot_class=MoTASCopyHeadMoE,
                              modules=routers, settings=settings)
