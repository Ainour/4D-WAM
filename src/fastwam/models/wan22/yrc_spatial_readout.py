"""Mass-preserving A->current-S interventions, isolated from native MoT.

The base attention, including its modality competition, is untouched. Only
the conditional distribution inside current spatial tokens is replaced.
All Q/K here are native post-normalization/post-RoPE projections.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


DEFAULT_LAYERS = (6, 7, 8, 11, 12)


@dataclass(frozen=True)
class ReadoutLayout:
    video_len: int
    spatial_curr_len: int
    spatial_future_len: int
    action_len: int


def _grid(value: Sequence[int], name: str) -> tuple[int, int]:
    if len(value) != 2 or any(isinstance(x, bool) or int(x) != x or x <= 0 for x in value):
        raise ValueError(f"{name} must contain two positive integers")
    return tuple(int(x) for x in value)


class SpatialQueryAdapter(nn.Module):
    """Per-layer bottleneck shared across heads; zero output at initialization."""

    def __init__(self, head_dim: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(head_dim, rank, bias=False)
        self.up = nn.Linear(rank, head_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, query: torch.Tensor) -> torch.Tensor:
        # Explicit fp32 also works when model parameters are bfloat16.
        hidden = F.silu(F.linear(query.float(), self.down.weight.float()))
        return F.linear(hidden, self.up.weight.float())


def upgrade_spatial_readout(
    mot: MoT, *, mode: str, layers: Sequence[int] = DEFAULT_LAYERS,
    video_grid_hw: Sequence[int] = (12, 10),
    head_grid_hw: Sequence[int] = (8, 10),
    prior_smoothing: float = 0.05, prior_max_strength: float = 1.0,
    detach_video_prior: bool = True, query_rank: int = 16,
    collect_diagnostics: bool = True,
) -> MoT:
    """Upgrade this instance only, with a persistent behavior signature."""
    if type(mot) is not MoT or set(mot.mixtures) != {"video", "spatial", "action"}:
        raise ValueError("Spatial readout requires a plain three-expert MoT")
    if mode not in {"soft_video_prior", "spatial_query"}:
        raise ValueError(f"Unknown spatial readout mode: {mode}")
    if not layers or any(isinstance(x, bool) or int(x) != x for x in layers):
        raise ValueError("sr_layers must be a nonempty sequence of integer layers")
    selected = tuple(sorted(set(int(x) for x in layers)))
    if selected[0] < 0 or selected[-1] >= mot.num_layers:
        raise ValueError(f"sr_layers must be within [0, {mot.num_layers})")
    video_grid = _grid(video_grid_hw, "sr_video_grid_hw")
    head_grid = _grid(head_grid_hw, "sr_head_grid_hw")
    if head_grid[1] != video_grid[1] or head_grid[0] > video_grid[0]:
        raise ValueError("Head camera must be the full-width top region of the video grid")
    if not math.isfinite(prior_smoothing) or not 0 < prior_smoothing <= 1:
        raise ValueError("sr_prior_smoothing must be in (0, 1]")
    if not math.isfinite(prior_max_strength) or prior_max_strength <= 0:
        raise ValueError("sr_prior_max_strength must be positive and finite")
    if isinstance(query_rank, bool) or int(query_rank) != query_rank or query_rank <= 0:
        raise ValueError("sr_query_rank must be a positive integer")

    mot.__class__ = MoTSpatialReadout
    mot.sr_mode = mode
    mot.sr_layers = frozenset(selected)
    mot.sr_video_grid = video_grid
    mot.sr_head_grid = head_grid
    mot.sr_prior_smoothing = float(prior_smoothing)
    mot.sr_prior_max_strength = float(prior_max_strength)
    mot.sr_detach_video_prior = bool(detach_video_prior)
    mot.sr_collect_diagnostics = bool(collect_diagnostics)
    reference = next(mot.parameters())
    mot.sr_strength = nn.ParameterDict()
    mot.sr_adapters = nn.ModuleDict()
    for layer in selected:
        if mode == "soft_video_prior":
            mot.sr_strength[str(layer)] = nn.Parameter(torch.zeros(
                mot.num_heads, device=reference.device, dtype=reference.dtype,
            ))
        else:
            mot.sr_adapters[str(layer)] = SpatialQueryAdapter(
                mot.attn_head_dim, int(query_rank),
            ).to(device=reference.device, dtype=reference.dtype)
    specification = dict(
        version=1, mode=mode, layers=selected, video_grid=video_grid,
        head_grid=head_grid, prior_smoothing=float(prior_smoothing),
        prior_max_strength=float(prior_max_strength),
        detach_video_prior=bool(detach_video_prior), query_rank=int(query_rank),
    )
    # Byte metadata survives model.to(bfloat16) without float rounding. It also
    # protects Accelerate loads that bypass model.load_checkpoint().
    encoded = json.dumps(specification, sort_keys=True).encode("utf-8")
    mot.register_buffer("sr_signature", torch.tensor(
        list(encoded), dtype=torch.uint8, device=reference.device,
    ))
    mot.reset_spatial_readout()
    return mot


def masked_distribution(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Stable fp32 softmax with exactly zero output for entirely masked rows."""
    has_keys = allowed.any(dim=-1, keepdim=True)
    masked = logits.float().masked_fill(~allowed, float("-inf"))
    safe = torch.where(has_keys, masked, torch.zeros_like(masked))
    return safe.softmax(-1) * allowed.to(dtype=torch.float32)


class MoTSpatialReadout(MoT):
    """Native joint attention plus an exactly zero-sum spatial weight update."""

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ) -> None:
        signature = state_dict.get(prefix + "sr_signature")
        if signature is not None and not torch.equal(signature.cpu(), self.sr_signature.cpu()):
            raise ValueError("Spatial readout checkpoint mode/layers/geometry/settings mismatch")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def reset_spatial_readout(self) -> None:
        """Episode/reset hook. No image, routing map or KV is cached here."""
        self._sr_layout: ReadoutLayout | None = None
        self._sr_metrics: dict[str, torch.Tensor] = {}

    def set_spatial_readout_layout(
        self, *, video_len: int, spatial_curr_len: int,
        spatial_future_len: int, action_len: int, first_frame_len: int,
    ) -> None:
        frame_len = math.prod(self.sr_video_grid)
        if first_frame_len != frame_len or video_len < frame_len or video_len % frame_len:
            raise ValueError("Video length/first frame must match sr_video_grid_hw")
        if spatial_curr_len != math.prod(self.sr_head_grid):
            raise ValueError("Spatial-current token count must match sr_head_grid_hw")
        if spatial_future_len < 0 or action_len <= 0:
            raise ValueError("Invalid future/action token count")
        self._sr_layout = ReadoutLayout(video_len, spatial_curr_len, spatial_future_len, action_len)
        self._sr_metrics = {}

    def _regions(self, order, lengths, total: int) -> dict[str, slice]:
        if self._sr_layout is None:
            raise RuntimeError("set_spatial_readout_layout must run before action attention")
        if order is None or lengths is None or len(order) != len(lengths):
            raise ValueError("Explicit query/key expert layout is required")
        layout = self._sr_layout
        expected = dict(video=layout.video_len, action=layout.action_len,
                        spatial=layout.spatial_curr_len + layout.spatial_future_len)
        result, offset = {}, 0
        for name, length in zip(order, lengths):
            if name in result or name not in expected or length != expected[name]:
                raise ValueError("Expert lengths do not match the declared spatial readout layout")
            result[name] = slice(offset, offset + length)
            offset += length
        if offset != total:
            raise ValueError("Expert lengths do not match tensor length")
        return result

    def _heads(self, value: torch.Tensor) -> torch.Tensor:
        return value.reshape(value.shape[0], value.shape[1], self.num_heads,
                             self.attn_head_dim).transpose(1, 2)

    def _readout(
        self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
        allowed: torch.Tensor, spatial: slice, head: slice, layer: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Inputs [B,H,A,D]/[B,H,K,D]; return fp32 correction [B,H,A,D]."""
        with torch.autocast(device_type=query.device.type, enabled=False):
            logits = query.float() @ keys.float().transpose(-1, -2)
            logits = logits * self.attn_head_dim ** -0.5
            joint = masked_distribution(logits, allowed)
            spatial_allowed = allowed[..., spatial]
            native = masked_distribution(logits[..., spatial], spatial_allowed)
            mass = joint[..., spatial].sum(-1, keepdim=True)
            extra = {}
            if self.sr_mode == "soft_video_prior":
                prior = masked_distribution(logits[..., head], allowed[..., head])
                # If head is invisible, make the prior uniform (a neutral bias).
                prior = torch.where(allowed[..., head].any(-1, keepdim=True),
                                    prior, torch.full_like(prior, 1 / prior.shape[-1]))
                if self.sr_detach_video_prior:
                    prior = prior.detach()
                prior = (1 - self.sr_prior_smoothing) * prior + self.sr_prior_smoothing / prior.shape[-1]
                alpha = self.sr_prior_max_strength * self.sr_strength[str(layer)].float().tanh()
                log_prior = prior.log()
                log_prior = log_prior - log_prior.mean(-1, keepdim=True)
                modified_logits = logits[..., spatial] + alpha[None, :, None, None] * log_prior
                extra = dict(prior=prior, alpha=alpha)
            else:
                delta_query = self.sr_adapters[str(layer)](query)
                # Add only the delta logits so zero-init is bitwise identical,
                # independent of GEMM shape/kernel differences.
                delta_logits = delta_query @ keys[..., spatial, :].float().transpose(-1, -2)
                modified_logits = logits[..., spatial] + delta_logits * self.attn_head_dim ** -0.5
                extra = dict(delta_query=delta_query)
            effective = masked_distribution(modified_logits, spatial_allowed)
            correction = (mass * (effective - native)) @ values[..., spatial, :].float()
            info = dict(joint=joint, native=native, effective=effective, mass=mass, **extra)
        return correction, info

    def _record_readout(self, info, correction, base_action, values, spatial, head, layer, key_regions) -> None:
        if not self.sr_collect_diagnostics:
            return
        with torch.no_grad(), torch.autocast(device_type=values.device.type, enabled=False):
            prefix = f"metric_sr_l{layer}"

            def put(name, value):
                self._sr_metrics[f"{prefix}_{name}"] = value.detach().float()

            def rms(value):
                return value.float().square().mean().sqrt()

            put("spatial_mass", info["mass"].mean())
            put("head_video_mass", info["joint"][..., head].sum(-1).mean())
            put("correction_rms", rms(correction))
            put("base_action_rms", rms(base_action))
            put("correction_relative_rms", rms(correction) / rms(base_action).clamp_min(1e-12))
            for name in ("video", "action"):
                region = key_regions[name]
                put(f"native_{name}_rms", rms(info["joint"][..., region] @ values[..., region, :].float()))
            for name in ("native", "effective"):
                probability = info[name]
                put(f"{name}_entropy", -(probability * probability.clamp_min(1e-12).log()).sum(-1).mean())
                put(f"{name}_top1_mass", probability.max(-1).values.mean())
                put(f"{name}_top5_mass", probability.topk(min(5, probability.shape[-1]), dim=-1).values.sum(-1).mean())
                put(f"{name}_spatial_rms", rms((info["mass"] * probability) @ values[..., spatial, :].float()))
            if "alpha" in info:
                put("alpha_mean", info["alpha"].mean())
                put("alpha_variance", info["alpha"].var(unbiased=False))
            if "delta_query" in info:
                put("delta_query_rms", rms(info["delta_query"]))

    def _mixed_attention(
        self, q_cat: torch.Tensor, k_cat: torch.Tensor, v_cat: torch.Tensor,
        attention_mask: torch.Tensor, layer_idx: int = 0,
        expert_order=None, seq_lens=None, query_mode: str = "joint",
        key_expert_order=None, key_seq_lens=None,
    ) -> torch.Tensor:
        # Prefill is exactly native: V/S never read action. No dynamic prior is
        # cached; every action denoising step computes its own distribution.
        active = layer_idx in self.sr_layers and query_mode != "video_spatial_prefill"
        if active and getattr(self, "_attention_intervention", None) is not None:
            raise ValueError("Do not combine spatial readout with test-time attention interventions")
        base = super()._mixed_attention(
            q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        if not active:
            return base
        if query_mode not in {"joint", "action_only"}:
            raise ValueError(f"Unsupported spatial readout query mode: {query_mode}")
        queries = self._regions(expert_order, seq_lens, q_cat.shape[1])
        keys = self._regions(
            key_expert_order if key_expert_order is not None else expert_order,
            key_seq_lens if key_seq_lens is not None else seq_lens, k_cat.shape[1],
        )
        if "action" not in queries or set(keys) != {"video", "spatial", "action"}:
            raise ValueError("Spatial readout requires action queries and V/S/A keys")
        if attention_mask.dtype != torch.bool or attention_mask.shape != (q_cat.shape[1], k_cat.shape[1]):
            raise ValueError("Spatial readout requires a boolean [query, key] mask")
        action = queries["action"]
        count = self._sr_layout.spatial_curr_len
        spatial = slice(keys["spatial"].start, keys["spatial"].start + count)
        head = slice(keys["video"].start, keys["video"].start + count)
        values = self._heads(v_cat)
        correction, info = self._readout(
            self._heads(q_cat[:, action]), self._heads(k_cat), values,
            attention_mask[action][None, None], spatial, head, layer_idx,
        )
        correction = correction.transpose(1, 2).flatten(2).to(base.dtype)
        result = base.clone()
        result[:, action] = result[:, action] + correction
        self._record_readout(info, correction, base[:, action], values, spatial, head, layer_idx, keys)
        record_branch_effect(self, mechanism=f"sr_{self.sr_mode}", layer_idx=layer_idx,
                             receiver="action", base=base[:, action], correction=correction,
                             query_mode=query_mode)
        selected = getattr(self, "_record_layers", None)
        if self._record_enabled and not self.training and (selected is None or layer_idx in selected):
            record = self._attn_weights_buffer[-1]
            if record["layer_idx"] != layer_idx or record["query_mode"] != query_mode:
                raise RuntimeError("Spatial readout recorder is out of sync")
            with torch.no_grad():
                # Generic visualizers must see EFFECTIVE attention, not the
                # native weights before replacement. Preserve native A rows.
                effective_joint = info["joint"].detach().clone()
                effective_joint[..., spatial] = (info["mass"] * info["effective"]).detach()
                weights = record["attn_weights"].float().clone()
                weights[:, :, action, :] = effective_joint
                record.update(
                    attn_weights=weights, attn_weights_avg=weights.mean(1),
                    sr_mode=self.sr_mode, sr_native_action_attention=info["joint"].detach(),
                    sr_native_spatial_conditional=info["native"].detach(),
                    sr_effective_spatial_conditional=info["effective"].detach(),
                    sr_spatial_mass=info["mass"].detach(),
                    sr_correction_rms=correction.float().square().mean().sqrt().detach(),
                    sr_head_grid_hw=self.sr_head_grid,
                )
                for name in ("prior", "alpha", "delta_query"):
                    if name in info:
                        record[f"sr_{name}"] = info[name].detach()
        return result
