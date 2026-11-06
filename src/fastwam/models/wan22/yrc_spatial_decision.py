"""Position gates and native/copy/transport experts for spatial addressing.

Only current spatial distributions change. Shared visibility is taken from the
explicit mask; spatial-private probability is preserved exactly. All routing
is dense and device resident. No mask values are read back by Python.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .yrc_as_copy_local_transport import LocalAttentionTransport
from .yrc_as_copy_refinement import MoTASCopyRefinement, conditional, install_refinement
from .yrc_video_spatial_moe import masked_distribution


def restore_private(native: torch.Tensor, candidate: torch.Tensor,
                    shared: torch.Tensor) -> torch.Tensor:
    """Normalize within shared support, retaining its original probability budget."""
    native = conditional(native)
    candidate = candidate.float() * shared
    shared_native = native * shared
    normalized = torch.where(candidate.sum(-1, keepdim=True) > 0,
                             conditional(candidate), conditional(shared_native))
    return native * ~shared + shared_native.sum(-1, keepdim=True) * normalized


class SpatialDecision(nn.Module):
    """Small per-head routers; parameters are shared across heads within a layer.

    Position gate: [B,H,A,N]. Strategy gate: [B,H,A,E]. All experts read
    the same original spatial V. The optional auxiliary router is evaluated
    separately on detached features so its labels cannot train the backbone.
    """

    def __init__(self, dim: int, grid_hw: tuple[int, int], *, mode: str,
                 rank: int = 16, copy_init: float = 0.9,
                 transport_enabled: bool = True, radius: int = 1,
                 center_probability: float = 0.95, logit_bound: float = 2.0):
        super().__init__()
        if mode not in {"position", "strategy", "counterfactual"}:
            raise ValueError("Unknown spatial decision mode")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(copy_init) or not 0 < copy_init < 1:
            raise ValueError("copy_init must be strictly between zero and one")
        if not isinstance(transport_enabled, bool):
            raise ValueError("transport_enabled must be boolean")
        self.mode, self.copy_init, self.rank = mode, copy_init, rank
        self.count = 3 if transport_enabled else 2
        if mode == "position":
            self.query = nn.Linear(dim, rank, bias=False)
            self.position = nn.Linear(3 * dim, rank, bias=False)
            self.evidence = nn.Linear(2, 1)
        else:
            self.router = nn.Linear(3 * dim, self.count)
            if transport_enabled:
                self.transport = LocalAttentionTransport(
                    dim, grid_hw, radius, center_probability, logit_bound)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.mode == "position":
            nn.init.normal_(self.query.weight, std=0.02)
            nn.init.zeros_(self.position.weight)
            nn.init.zeros_(self.evidence.weight)
            nn.init.constant_(self.evidence.bias, math.log(self.copy_init / (1 - self.copy_init)))
        else:
            nn.init.zeros_(self.router.weight)
            probabilities = [(1 - self.copy_init) / (self.count - 1)] * self.count
            probabilities[1] = self.copy_init
            with torch.no_grad():
                self.router.bias.copy_(torch.tensor(probabilities).log())
            if hasattr(self, "transport"):
                nn.init.zeros_(self.transport.video_map.weight)

    @staticmethod
    def norm(x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],))

    def route(self, features: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            return F.linear(features.float(), self.router.weight.float(), self.router.bias.float()).softmax(-1)

    def forward(self, *, native: torch.Tensor, head: torch.Tensor,
                shared: torch.Tensor, q: torch.Tensor, ks: torch.Tensor,
                vv: torch.Tensor, vs: torch.Tensor, forced: int | None = None,
                diagnostics: bool = True,
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ps = conditional(native)
        pv = conditional(head * shared)
        # Empty/underflowed video source falls back to native shared attention.
        pv = torch.where((head * shared).sum(-1, keepdim=True) > 1e-8,
                         pv, conditional(ps * shared))
        if self.mode == "position":
            query = F.linear(self.norm(q), self.query.weight.float())
            position = F.linear(torch.cat([self.norm(ks), self.norm(vv), self.norm(vs)], -1),
                                self.position.weight.float())
            evidence = torch.stack([conditional(ps * shared), pv], -1)
            logits = query @ position.transpose(-1, -2) / math.sqrt(self.rank)
            logits = logits + F.linear(evidence, self.evidence.weight.float(),
                                       self.evidence.bias.float()).squeeze(-1)
            gate = logits.sigmoid()
            shared_ps = conditional(ps * shared)
            mixed = (1 - gate) * shared_ps + gate * pv
            distribution = restore_private(ps, mixed, shared)
            details = {"gate": gate}
            if diagnostics:
                details.update({"stat_gate_mean": gate, "stat_gate_std": gate.std(unbiased=False)})
            return distribution, details

        copy = restore_private(ps, pv, shared)
        candidates = [ps, copy]
        details = {}
        if hasattr(self, "transport"):
            transport = self.transport(vv, vs)  # [B,H,N,N], bounded local support
            # Restrict destinations per action BEFORE renormalizing source rows.
            # This keeps each source's probability budget, including at borders.
            row_mass = shared.float() @ transport.transpose(-1, -2)
            sources = pv / torch.where(row_mass > 0, row_mass, torch.ones_like(row_mass))
            moved = (sources @ transport) * shared
            transported = restore_private(ps, moved, shared)
            candidates.append(torch.where((head * shared).sum(-1, keepdim=True) > 1e-8,
                                          transported, ps))
            details["transport"] = transport
        experts = torch.stack(candidates, -2)  # [B,H,A,E,N]
        features = torch.cat([self.norm(q), self.norm(pv @ vv.float()),
                              self.norm(ps @ vs.float())], -1)
        gates = self.route(features)
        if forced is not None:
            if forced not in range(self.count):
                raise ValueError("Invalid forced expert")
            effective_gates = torch.zeros_like(gates)
            effective_gates[..., forced] = 1
        else:
            effective_gates = gates
        distribution = (effective_gates.unsqueeze(-1) * experts).sum(-2)
        details.update({"gates": effective_gates, "experts": experts,
                        "router_features": features.detach()})
        if diagnostics:
            with torch.no_grad():
                details["stat_gate_entropy"] = -(gates * gates.clamp_min(1e-30).log()).sum(-1)
                mass = native.sum(-1, keepdim=True)
                reads = (experts @ vs.float().unsqueeze(-3)) * effective_gates.unsqueeze(-1)
                reads = reads * mass.unsqueeze(-1)
                details["expert_reads"] = reads
                for index, name in enumerate(("native", "copy", "transport")[:self.count]):
                    details[f"stat_{name}_gate"] = effective_gates[..., index]
                    details[f"stat_{name}_read_rms"] = reads[..., index, :].square().mean().sqrt()
        return distribution, details


class MoTSpatialDecision(MoTASCopyRefinement):
    """Shared refinement path, with explicit common visibility and sparse diagnostics."""

    def reset_refinement(self) -> None:
        super().reset_refinement()
        self._decision_shared = None
        self._decision_router_inputs = {}

    @staticmethod
    def _joint_attention(q_action, k_all, action_mask, *, num_heads):
        q = q_action.unflatten(-1, (num_heads, -1)).transpose(1, 2).float()
        k = k_all.unflatten(-1, (num_heads, -1)).transpose(1, 2).float()
        return masked_distribution(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]),
                                   action_mask.to(device=q.device, dtype=torch.bool))

    def _mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, layer_idx=0,
                         expert_order=None, seq_lens=None, query_mode="joint",
                         key_expert_order=None, key_seq_lens=None):
        if query_mode not in {"video_prefill", "video_spatial_prefill"}:
            slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
            if slices is None or attention_mask.ndim != 2 or attention_mask.dtype != torch.bool:
                raise ValueError("Decision routing requires explicit layout and 2D boolean mask")
            action, video, spatial = slices
            count = math.prod(self.as_copy_head_grid_hw)
            if spatial.stop - spatial.start != count:
                raise ValueError("Decision routing requires aligned head/spatial grids")
            mask = attention_mask[action].to(q_cat.device)
            self._decision_shared = mask[..., video.start:video.start + count] & mask[..., spatial]
        try:
            return super()._mixed_attention(
                q_cat, k_cat, v_cat, attention_mask, layer_idx, expert_order,
                seq_lens, query_mode, key_expert_order, key_seq_lens)
        finally:
            self._decision_shared = None

    def _refine_distribution(self, *, layer, head, native, q_action,
                             k_spatial, v_head, v_spatial, **kwargs):
        distribution, details = self.as_refiners[layer](
            native=native, head=head, shared=self._decision_shared,
            q=q_action, ks=k_spatial, vv=v_head, vs=v_spatial,
            forced=getattr(self, "_decision_forced", None),
            diagnostics=getattr(self, "decision_collect_metrics", False) or
            (self._record_enabled and not self.training))
        if "router_features" in details:
            self._decision_router_inputs[layer] = details.pop("router_features")
        return distribution, details

    def _record_refinement(self, *args, **kwargs):
        if getattr(self, "decision_collect_metrics", False) or (self._record_enabled and not self.training):
            return super()._record_refinement(*args, **kwargs)


class MoTPositionDecision(MoTSpatialDecision):
    refinement_name = "spatial_position_gate"


class MoTStrategyDecision(MoTSpatialDecision):
    refinement_name = "spatial_strategy_moe"


class MoTCounterfactualDecision(MoTSpatialDecision):
    refinement_name = "spatial_counterfactual_moe"


def upgrade_spatial_decision(mot, *, mode: str, rank: int = 16,
                             copy_init: float = 0.9, transport_enabled: bool = True,
                             radius: int = 1, center_probability: float = 0.95,
                             logit_bound: float = 2.0, training_settings: dict | None = None):
    """Install only on an isolated all-layer preserve-mass model."""
    classes = {"position": MoTPositionDecision, "strategy": MoTStrategyDecision,
               "counterfactual": MoTCounterfactualDecision}
    if mode not in classes:
        raise ValueError("Unknown spatial decision mode")
    settings = dict(rank=rank, copy_init=copy_init, transport_enabled=transport_enabled,
                    radius=radius, center_probability=center_probability, logit_bound=logit_bound)
    modules = nn.ModuleList([SpatialDecision(mot.attn_head_dim, mot.as_copy_head_grid_hw,
                                            mode=mode, **settings) for _ in range(mot.num_layers)])
    modules[0].register_buffer("training_calls", torch.zeros((), dtype=torch.long))
    return install_refinement(mot, mot_class=classes[mode], modules=modules,
                              settings={**settings, **(training_settings or {})})
