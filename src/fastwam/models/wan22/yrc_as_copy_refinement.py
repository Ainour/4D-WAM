"""Shared plumbing for isolated, mass-preserving spatial distribution refinements.

Only action -> current spatial weights change. Video/action weights, spatial
values, future visibility and the original loss are untouched. No spatial gate.
"""

from __future__ import annotations

import json

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from .yrc_action_spatial_attn_copy import copy_head_attention_to_spatial
from .yrc_action_spatial_attn_middle_copy import MoTActionSpatialMiddleCopy
from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


def conditional(weights: torch.Tensor) -> torch.Tensor:
    """FP32 normalization, with exact zero for empty rows (no epsilon mass loss)."""
    weights = weights.float()
    total = weights.sum(-1, keepdim=True)
    return weights / torch.where(total > 0, total, torch.ones_like(total))


def copied_prior(
    head: torch.Tensor, native: torch.Tensor, allowed: torch.Tensor,
) -> torch.Tensor:
    """Mask destinations and fall back to native S if source mass is negligible."""
    visible = head.float() * allowed
    return torch.where(
        visible.sum(-1, keepdim=True) > 1e-8,
        conditional(visible), conditional(native),
    )

def install_refinement(
    mot: MoT, *, mot_class: type, modules: nn.ModuleList, settings: dict,
) -> MoT:
    """Install modules on one all-layer Preserve-mass instance, never globally."""
    if type(mot) is not MoTActionSpatialMiddleCopy:
        raise TypeError("Refinement requires an unmodified Preserve-mass MoT")
    if set(mot.as_copy_middle_layers) != set(range(mot.num_layers)):
        raise ValueError("Refinement requires all layers")
    if mot.as_copy_scale != 1.0 or mot.as_copy_mode != "grid":
        raise ValueError("Refinement requires grid copy with as_copy_scale=1")
    if mot.expert_order != ["video", "spatial", "action"]:
        raise ValueError("Expected video/spatial/action ordering")
    vh, vw = mot.as_copy_video_grid_hw
    hh, hw = mot.as_copy_head_grid_hw
    if hw != vw or not 0 < hh <= vh:
        raise ValueError("Head must be the full-width top region of the video grid")
    if len(modules) != mot.num_layers:
        raise ValueError("Expected one refinement module per layer")
    reference = next(mot.parameters())
    signature = json.dumps({
        "version": 1, "mode": mot_class.refinement_name, **settings,
        "num_layers": mot.num_layers, "heads": mot.num_heads,
        "head_dim": mot.attn_head_dim,
        "video_grid": mot.as_copy_video_grid_hw,
        "head_grid": mot.as_copy_head_grid_hw,
        "omega_grid": mot.as_copy_omega_grid_hw,
        "empty_head_fallback_threshold": 1e-8,
    }, sort_keys=True).encode()
    mot.__class__ = mot_class
    mot.as_refiners = modules.to(device=reference.device, dtype=reference.dtype)
    mot.register_buffer("as_refinement_signature", torch.tensor(
        list(signature), dtype=torch.uint8, device=reference.device,
    ))
    mot.reset_refinement()
    return mot


class MoTASCopyRefinement(MoTActionSpatialMiddleCopy):
    """Replace spatial conditional weights in joint and cached action attention."""

    refinement_name: str

    def reset_refinement(self) -> None:
        self._as_copy_layout = None
        self._as_copy_l2p = None
        self._as_copy_last_metrics = {}
        self._as_refinement_metrics: dict[str, torch.Tensor] = {}
        self._as_spatial_reads: dict[int, torch.Tensor] = {}
        self._attn_weights_buffer = []

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ) -> None:
        signature = state_dict.get(prefix + "as_refinement_signature")
        if signature is not None and not torch.equal(
            signature.cpu(), self.as_refinement_signature.cpu(),
        ):
            raise ValueError("Spatial refinement checkpoint settings mismatch")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def _refine_distribution(
        self, *, layer: int, prior: torch.Tensor, head: torch.Tensor,
        native: torch.Tensor, allowed: torch.Tensor, q_action: torch.Tensor,
        k_spatial: torch.Tensor, v_head: torch.Tensor, v_spatial: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError

    def _mixed_attention(
        self, q_cat: torch.Tensor, k_cat: torch.Tensor, v_cat: torch.Tensor,
        attention_mask: torch.Tensor, layer_idx: int = 0,
        expert_order=None, seq_lens=None, query_mode: str = "joint",
        key_expert_order=None, key_seq_lens=None,
    ) -> torch.Tensor:
        if self._attention_intervention:
            raise ValueError("Generic attention interventions are not supported on refinement")
        base = MoT._mixed_attention(
            self, q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        if query_mode in {"video_prefill", "video_spatial_prefill"}:
            return base
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None:
            raise ValueError("Spatial refinement requires an explicit valid action layout")
        action_q, first_video, spatial = slices
        if attention_mask.ndim != 2:
            raise ValueError("Expected a 2D attention mask")
        action_mask = attention_mask[action_q]
        with torch.autocast(device_type=q_cat.device.type, enabled=False):
            joint = self._joint_attention(
                q_cat[:, action_q], k_cat, action_mask, num_heads=self.num_heads,
            )
        native = joint[..., spatial]
        head, _ = copy_head_attention_to_spatial(
            joint[..., first_video], mode="grid", spatial_len=native.shape[-1],
            video_grid_hw=self.as_copy_video_grid_hw,
            head_grid_hw=self.as_copy_head_grid_hw,
            omega_grid_hw=self.as_copy_omega_grid_hw, latent_to_patch=None,
        )
        allowed = action_mask[..., spatial]
        prior = copied_prior(head, native, allowed)

        def split(value: torch.Tensor) -> torch.Tensor:
            return rearrange(value, "b s (h d) -> b h s d", h=self.num_heads)

        values = split(v_cat[:, spatial])
        with torch.autocast(device_type=q_cat.device.type, enabled=False):
            distribution, details = self._refine_distribution(
                layer=int(layer_idx), prior=prior, head=head, native=native,
                allowed=allowed, q_action=split(q_cat[:, action_q]),
                k_spatial=split(k_cat[:, spatial]),
                v_head=split(v_cat[:, first_video][:, :native.shape[-1]]),
                v_spatial=values,
            )
        effective = distribution * native.sum(-1, keepdim=True)
        correction = rearrange(
            (effective - native).to(values.dtype) @ values, "b h a d -> b a (h d)",
        )
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self, mechanism=self.refinement_name, layer_idx=int(layer_idx),
            receiver="action", base=base[:, action_q], correction=correction,
            query_mode=query_mode,
        )
        self._record_refinement(
            int(layer_idx), action_q, spatial, native, head, prior, effective,
            values, base[:, action_q], correction, details,
        )
        return out

    def _save_metrics(self, layer: int, values: dict[str, torch.Tensor]) -> None:
        self._as_refinement_metrics.update({
            f"metric_{self.refinement_name}/{name}/layer_{layer:02d}": value.detach()
            for name, value in values.items()
        })

    @torch.no_grad()
    def _record_refinement(
        self, layer, action_q, spatial, native, head, prior, effective,
        values, base, correction, details,
    ) -> None:
        def rms(value):
            return value.float().square().mean().sqrt()

        read = rearrange(effective.to(values.dtype) @ values, "b h a d -> b a (h d)")
        baseline = rearrange(
            (prior * native.sum(-1, keepdim=True)).to(values.dtype) @ values,
            "b h a d -> b a (h d)",
        )
        self._as_spatial_reads[layer] = read.detach()
        p = conditional(effective)
        self._save_metrics(layer, {
            "spatial_mass": native.sum(-1).mean(),
            "spatial_mass_min": native.sum(-1).min(),
            "head_mass": head.sum(-1).mean(),
            "mass_error": (effective.sum(-1) - native.sum(-1)).abs().max(),
            "spatial_value_rms": rms(values),
            "spatial_readout_rms": rms(read),
            "spatial_readout_to_mixed_rms": rms(read) / rms(base + correction).clamp_min(1e-12),
            "refinement_delta_rms": rms(read - baseline),
            "native_replacement_delta_rms": rms(correction),
            "spatial_entropy": -(p * p.clamp_min(1e-30).log()).sum(-1).mean(),
            "spatial_top10_mass": p.topk(min(10, p.shape[-1]), dim=-1).values.sum(-1).mean(),
            **{name: value.float().mean() for name, value in details.items() if name.startswith("stat_")},
        })
        if self._record_enabled and not self.training and (
            self._record_layers is None or layer in self._record_layers
        ):
            info = self._attn_weights_buffer[-1]
            if int(info["layer_idx"]) != layer:
                raise RuntimeError("Spatial refinement recorder layer mismatch")
            recorded = info["attn_weights"].clone()
            recorded[:, :, action_q, spatial] = effective
            info.update({
                "attn_weights": recorded, "attn_weights_avg": recorded.mean(1),
                "as_refinement_native": native.detach(),
                "as_refinement_prior": prior.detach(),
                "as_refinement_effective": effective.detach(),
                "as_refinement_head": head.detach(),
                "as_refinement_details": {k: v.detach() for k, v in details.items()},
                "attention_semantics": f"{self.refinement_name}_effective_weights",
            })

    def _apply_post_with_optional_checkpoint(
        self, block, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp,
        use_gradient_checkpointing, mixed_slice, context_payload,
    ) -> torch.Tensor:
        # Observe the real action output projection and modulation. Common O
        # bias is NOT attributed to S. No diagnostic tensor affects forward.
        layer = next((i for i, candidate in enumerate(self.mixtures["action"].blocks)
                      if candidate is block), None)
        if layer is not None and layer in self._as_spatial_reads:
            with torch.no_grad():
                read = self._as_spatial_reads.pop(layer)
                spatial_update = gate_msa * F.linear(read, block.self_attn.o.weight, bias=None)
                mixed_update = gate_msa * block.self_attn.o(mixed_slice)
                spatial_rms = spatial_update.float().square().mean().sqrt()
                mixed_rms = mixed_update.float().square().mean().sqrt()
                self._save_metrics(layer, {
                    "spatial_post_o_gate_rms": spatial_rms,
                    "mixed_post_o_gate_rms": mixed_rms,
                    "spatial_post_o_gate_to_mixed_rms": spatial_rms / mixed_rms.clamp_min(1e-12),
                })
        return super()._apply_post_with_optional_checkpoint(
            block, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp,
            use_gradient_checkpointing, mixed_slice, context_payload,
        )
