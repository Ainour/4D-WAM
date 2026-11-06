"""Per-layer interpolation of native and video-guided spatial distributions.

Only the conditional current-S distribution changes. Native joint-softmax S
mass is preserved for each batch/head/action query; alpha never gates S away.
"""

from __future__ import annotations

import json
import math

import torch
from einops import rearrange
from torch import nn

from .yrc_action_spatial_attn_copy import copy_head_attention_to_spatial
from .yrc_action_spatial_attn_middle_copy import MoTActionSpatialMiddleCopy
from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


def blend_spatial_weights(
    native: torch.Tensor, head: torch.Tensor, alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend [B,H,A,S] weights in fp32; keep native S mass, including at zero.

    Entirely masked head rows fall back to the native spatial distribution.
    This avoids destroying S mass when head-video mass is zero.
    """
    if native.shape != head.shape:
        raise ValueError("Native S and head-video must have identical grid shapes")
    native, head = native.float(), head.float()
    head_mass = head.sum(-1, keepdim=True)
    matched = head / head_mass.clamp_min(1e-20) * native.sum(-1, keepdim=True)
    matched = torch.where(head_mass > 0, matched, native)
    effective = (1 - alpha.float()) * native + alpha.float() * matched
    return effective, matched


def upgrade_to_layer_alpha(mot: MoT, *, alpha_init: float = 0.9) -> MoT:
    """Upgrade only an existing all-layer preserve-mass MoT instance."""
    if not isinstance(mot, MoTActionSpatialMiddleCopy):
        raise TypeError("Layer alpha requires the native-mask preserve-mass base")
    if not math.isfinite(alpha_init) or not 0 < alpha_init < 1:
        raise ValueError("as_alpha_init must be finite and strictly between 0 and 1")
    if set(mot.as_copy_middle_layers) != set(range(mot.num_layers)):
        raise ValueError("Layer-alpha experiment requires all layers")
    if mot.as_copy_scale != 1.0:
        raise ValueError("Use as_alpha_init, not as_copy_scale, for learned alpha")
    if hasattr(mot, "as_alpha_logits"):
        raise ValueError("Layer-alpha upgrade must not be applied twice")
    reference = next(mot.parameters())
    mot.__class__ = MoTActionSpatialLayerAlpha
    mot.as_alpha_logits = nn.Parameter(torch.full(
        (mot.num_layers,), math.log(alpha_init / (1 - alpha_init)),
        device=reference.device, dtype=torch.float32,
    ))
    signature = json.dumps({
        "version": 1, "mode": "native_mass_conditional_blend",
        "num_layers": mot.num_layers, "alpha_init": alpha_init,
        "video_grid": mot.as_copy_video_grid_hw, "head_grid": mot.as_copy_head_grid_hw,
        "omega_grid": mot.as_copy_omega_grid_hw,
    }, sort_keys=True).encode()
    mot.register_buffer("as_alpha_signature", torch.tensor(
        list(signature), dtype=torch.uint8, device=reference.device,
    ))
    mot.reset_layer_alpha()
    return mot


class MoTActionSpatialLayerAlpha(MoTActionSpatialMiddleCopy):
    """One learned logit per layer, shared across tasks, heads and queries."""

    def reset_layer_alpha(self) -> None:
        self._as_copy_layout = None
        self._as_copy_l2p = None
        self._as_copy_last_metrics = {}
        self._as_alpha_metrics: dict[str, torch.Tensor] = {}
        self._attn_weights_buffer = []

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ) -> None:
        signature = state_dict.get(prefix + "as_alpha_signature")
        if signature is not None and not torch.equal(
            signature.cpu(), self.as_alpha_signature.cpu()
        ):
            raise ValueError("Layer-alpha checkpoint geometry/settings mismatch")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def _mixed_attention(
        self, q_cat: torch.Tensor, k_cat: torch.Tensor, v_cat: torch.Tensor,
        attention_mask: torch.Tensor, layer_idx: int = 0,
        expert_order=None, seq_lens=None, query_mode="joint",
        key_expert_order=None, key_seq_lens=None,
    ) -> torch.Tensor:
        if getattr(self, "_attention_intervention", None):
            raise ValueError("Generic attention intervention is not supported on layer-alpha")
        base = MoT._mixed_attention(
            self, q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        if query_mode in {"video_prefill", "video_spatial_prefill"}:
            return base
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        if slices is None:
            raise ValueError("Action layer-alpha attention requires an explicit valid layout")
        action_q, first_video, spatial = slices
        action_mask = attention_mask[action_q] if q_cat.shape[1] == k_cat.shape[1] else attention_mask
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
        # Do not revive spatial keys excluded by the original attention mask.
        head = head * action_mask[..., spatial].to(head.dtype)
        alpha = self.as_alpha_logits[int(layer_idx)].float().sigmoid()
        effective, matched = blend_spatial_weights(native, head, alpha)
        values = rearrange(v_cat[:, spatial], "b s (h d) -> b h s d", h=self.num_heads)
        correction_h = (effective - native).to(values.dtype) @ values
        correction = rearrange(correction_h, "b h s d -> b s (h d)")
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction
        record_branch_effect(
            self, mechanism="as_copy_layer_alpha", layer_idx=int(layer_idx),
            receiver="action", base=base[:, action_q], correction=correction,
            query_mode=query_mode,
        )
        # Detached diagnostics for EVERY layer; one batched host transfer in
        # model.training_loss, no per-layer .item() synchronization.
        with torch.no_grad():
            native_out = ((1 - alpha) * native).to(values.dtype) @ values
            guided_out = (alpha * matched).to(values.dtype) @ values
            def rms(value: torch.Tensor) -> torch.Tensor:
                return value.float().square().mean().sqrt()

            base_rms = rms(base[:, action_q]).clamp_min(1e-12)
            conditional = effective / effective.sum(-1, keepdim=True).clamp_min(1e-20)
            entropy = -(conditional * conditional.clamp_min(1e-20).log()).sum(-1)
            measurements = {
                "alpha": alpha, "alpha_slope": alpha * (1 - alpha),
                "spatial_mass": native.sum(-1).mean(),
                "head_mass": head.sum(-1).mean(),
                "native_component_rms": rms(native_out),
                "guided_component_rms": rms(guided_out),
                "spatial_output_to_base_rms": rms(native_out + guided_out) / base_rms,
                "redistribution_to_base_rms": rms(correction) / base_rms,
                "mass_error": (effective.sum(-1) - native.sum(-1)).abs().max(),
                "spatial_entropy": entropy.mean(),
                "spatial_top10_mass": conditional.topk(min(10, conditional.shape[-1]), dim=-1).values.sum(-1).mean(),
            }
            self._as_alpha_metrics.update({
                f"metric_as_alpha/{name}/layer_{int(layer_idx):02d}": value.detach()
                for name, value in measurements.items()
            })
            selected = self._record_layers
            if self._record_enabled and not self.training and (
                selected is None or int(layer_idx) in selected
            ):
                info = self._attn_weights_buffer[-1]
                if int(info["layer_idx"]) != int(layer_idx):
                    raise RuntimeError("Layer-alpha recorder layer mismatch")
                original = info["attn_weights"]
                recorded = original.clone()
                recorded[:, :, action_q, spatial] = effective
                info.update({
                    "as_alpha_native_spatial": native.detach(),
                    "as_alpha_guided_spatial": matched.detach(),
                    "as_alpha_effective_spatial": effective.detach(),
                    "as_alpha": alpha.detach(),
                    # Generic visualizers now receive the ACTUAL normalized
                    # effective weights, not the discarded native S map.
                    "attn_weights": recorded,
                    "attn_weights_avg": recorded.mean(1),
                    "attention_semantics": "layer_alpha_effective_weights",
                })
        return out
