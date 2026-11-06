"""Position-restricted V/S interaction, isolated from the stock MoT.

Both variants reuse native post-normalization/post-RoPE Q/K and native V.
``mask`` opens matching V/S cells in the existing softmax. ``pair`` keeps
that softmax unchanged and adds a separately normalized, gated exchange.
Only current head-camera/grid spatial rows are updated; action sees these
changes through the NEXT block's K/V, equally in joint and cached inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import torch
from torch import nn

from .yrc_branch_effect_diagnostics import record_branch_effect
from .yrc_mot import MoT


@dataclass(frozen=True)
class PositionLayout:
    video_len: int
    spatial_curr_len: int
    spatial_future_len: int
    action_len: int


def validate_grid(value: Sequence[int], name: str) -> tuple[int, int]:
    """Validate an explicit row-major (height, width) grid."""
    if len(value) != 2 or any(int(x) != x or int(x) <= 0 for x in value):
        raise ValueError(f"{name} requires two positive integers, got {value}")
    return tuple(int(x) for x in value)


def upgrade_mot_position_interaction(
    mot: MoT,
    *,
    mode: str,
    active_layers: Optional[Sequence[int]] = None,
    video_grid_hw: Sequence[int] = (12, 10),
    head_grid_hw: Sequence[int] = (8, 10),
    video_from_spatial: bool = True,
    spatial_from_video: bool = True,
    gate_init: float = 0.0,
    collect_diagnostics: bool = True,
) -> MoT:
    """Upgrade only this new model instance; never patch the global MoT class."""
    if type(mot) is not MoT:
        raise ValueError("Position interaction requires a plain MoT, not another variant")
    if mode not in {"mask", "pair"}:
        raise ValueError(f"Unknown position interaction mode: {mode}")
    if not {"video", "spatial", "action"}.issubset(mot.mixtures):
        raise ValueError("Position interaction requires video, spatial and action experts")
    raw_layers = list(range(mot.num_layers)) if active_layers is None else list(active_layers)
    if any(int(x) != x for x in raw_layers):
        raise ValueError("active_layers must contain integer layer indices")
    layers = tuple(sorted(set(int(x) for x in raw_layers)))
    if not layers or layers[0] < 0 or layers[-1] >= mot.num_layers:
        raise ValueError(f"active_layers must be inside [0, {mot.num_layers})")
    video_grid = validate_grid(video_grid_hw, "video_grid_hw")
    head_grid = validate_grid(head_grid_hw, "head_grid_hw")
    if head_grid[1] != video_grid[1] or head_grid[0] > video_grid[0]:
        raise ValueError("Head camera must be the full-width top region of the video grid")
    if not (video_from_spatial or spatial_from_video):
        raise ValueError("Enable at least one V/S interaction direction")
    if not math.isfinite(gate_init):
        raise ValueError("gate_init must be finite")
    if mode == "mask" and gate_init != 0.0:
        raise ValueError("The mask variant has no gate; gate_init must be zero")

    mot.__class__ = MoTPositionInteraction
    mot.vsp_mode = mode
    mot.vsp_layers = frozenset(layers)
    mot.vsp_video_grid = video_grid
    mot.vsp_head_grid = head_grid
    mot.vsp_directions = (bool(video_from_spatial), bool(spatial_from_video))
    mot.vsp_collect_diagnostics = bool(collect_diagnostics)
    parameter = next(mot.parameters())
    mot.vsp_gates = nn.ParameterDict()
    if mode == "pair":
        for layer in layers:
            for direction, enabled in zip(("video", "spatial"), mot.vsp_directions):
                if enabled:
                    mot.vsp_gates[f"{layer}_{direction}"] = nn.Parameter(
                        torch.full(
                            (mot.num_heads,), float(gate_init),
                            device=parameter.device, dtype=parameter.dtype,
                        )
                    )
    # Persistent signature prevents silently resuming a different mechanism,
    # grid, direction or layer selection with shape-compatible weights.
    signature = [1, int(mode == "pair"), *video_grid, *head_grid,
                 *map(int, mot.vsp_directions), *layers]
    mot.register_buffer(
        "vsp_signature", torch.tensor(signature, device=parameter.device, dtype=torch.int64)
    )
    mot._vsp_layout = None
    mot.clear_position_diagnostics()
    return mot


class MoTPositionInteraction(MoT):
    """Two position-wise ablations sharing only layout/diagnostic plumbing."""

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ) -> None:
        # Also protect direct/Accelerate model-state loads that bypass the
        # model's .pt load_checkpoint helper.
        signature = state_dict.get(prefix + "vsp_signature")
        if signature is not None and not torch.equal(
            signature.cpu(), self.vsp_signature.cpu()
        ):
            raise ValueError("V/S position checkpoint mode/grid/layers/directions mismatch")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def clear_position_diagnostics(self) -> None:
        """Clear detached observations; no feature/routing state survives a replan."""
        self._vsp_metrics: dict[str, torch.Tensor] = {}
        self._vsp_records: dict[int, dict] = {}

    def set_position_layout(
        self, *, video_len: int, spatial_curr_len: int,
        spatial_future_len: int, action_len: int, first_frame_len: int,
    ) -> None:
        frame_len = math.prod(self.vsp_video_grid)
        head_len = math.prod(self.vsp_head_grid)
        if first_frame_len != frame_len or video_len < frame_len or video_len % frame_len:
            raise ValueError("Video length/first-frame length does not match video_grid_hw")
        if spatial_curr_len != head_len:
            raise ValueError("Spatial-current must match the head-camera grid token count")
        if spatial_future_len < 0 or action_len <= 0:
            raise ValueError("Invalid future/action length")
        self._vsp_layout = PositionLayout(
            int(video_len), int(spatial_curr_len), int(spatial_future_len), int(action_len)
        )
        self.clear_position_diagnostics()

    def _position_rows(self, expert_order, seq_lens, q_len: int) -> tuple[slice, slice]:
        layout = self._vsp_layout
        if layout is None:
            raise RuntimeError("set_position_layout must be called before attention")
        if expert_order is None or seq_lens is None or len(expert_order) != len(seq_lens):
            raise ValueError("Explicit expert_order and seq_lens are required")
        expected = {
            "video": layout.video_len,
            "spatial": layout.spatial_curr_len + layout.spatial_future_len,
            "action": layout.action_len,
        }
        regions = {}
        start = 0
        for name, length in zip(expert_order, seq_lens):
            if name in regions or name not in expected or int(length) != expected[name]:
                raise ValueError("Expert layout does not match the declared position layout")
            regions[name] = slice(start, start + int(length))
            start += int(length)
        if start != q_len or not {"video", "spatial"}.issubset(regions):
            raise ValueError("V/S query layout is incomplete or inconsistent")
        count = layout.spatial_curr_len
        return (
            slice(regions["video"].start, regions["video"].start + count),
            slice(regions["spatial"].start, regions["spatial"].start + count),
        )

    def _heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tensor.shape
        return tensor.reshape(batch, length, self.num_heads, self.attn_head_dim).transpose(1, 2)

    @staticmethod
    def _flat(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(1, 2).flatten(2)

    def position_mask(self, mask: torch.Tensor, video: slice, spatial: slice) -> torch.Tensor:
        """Add only matched off-diagonal V/S cells, leaving the input mask intact."""
        effective = mask.clone()
        ids = torch.arange(video.stop - video.start, device=mask.device)
        if self.vsp_directions[0]:
            effective[video.start + ids, spatial.start + ids] = True
        if self.vsp_directions[1]:
            effective[spatial.start + ids, video.start + ids] = True
        return effective

    def _record_pair_stats(
        self, layer: int, weights: torch.Tensor, updates: torch.Tensor,
        gates: torch.Tensor, source: str,
    ) -> None:
        # weights [B,H,N,2,2]; updates [B,H,N,2,D]; gates [2,H].
        # For mask mode the 2x2 submatrix is NOT renormalized: omitted mass
        # belongs to other native spatial/video positions.
        with torch.no_grad():
            prefix = f"metric_vsp_l{layer}"
            for receiver, name in enumerate(("video", "spatial")):
                row = weights[..., receiver, :].float()
                self._vsp_metrics[f"{prefix}_{name}_cross_mass"] = row[..., 1 - receiver].mean()
                self._vsp_metrics[f"{prefix}_{name}_contribution_rms"] = (
                    updates[..., receiver, :].float().square().mean().sqrt()
                )
                if source == "pair":
                    self._vsp_metrics[f"{prefix}_{name}_entropy"] = (
                        -(row * row.clamp_min(1e-12).log()).sum(-1).mean()
                    )
                    self._vsp_metrics[f"{prefix}_{name}_top1_mass"] = row.max(-1).values.mean()
                    self._vsp_metrics[f"{prefix}_{name}_gate_mean"] = gates[receiver].mean()
                    self._vsp_metrics[f"{prefix}_{name}_gate_variance"] = gates[receiver].var(unbiased=False)
            if not self.training:
                self._vsp_records[layer] = {
                    "vsp_mode": source,
                    "vsp_attention": weights.detach(),
                    "vsp_gates": gates.detach(),
                    "vsp_contribution_rms_by_position": updates.detach().float().square().mean(-1).sqrt(),
                    "vsp_grid_hw": self.vsp_head_grid,
                    "vsp_qk_space": "native_post_rope",
                    "vsp_source": "current_observation_prefill_or_joint",
                }

    def _mask_diagnostics(self, q, k, v, mask, video, spatial, layer) -> None:
        """Read effective joint weights for matched cells without changing output."""
        with torch.no_grad():
            ids = torch.arange(video.stop - video.start, device=q.device)
            rows = torch.cat((video.start + ids, spatial.start + ids))
            qh, kh, vh = self._heads(q[:, rows]), self._heads(k), self._heads(v)
            logits = qh.float() @ kh.float().transpose(-1, -2)
            weights = (logits * self.attn_head_dim ** -0.5).masked_fill(
                ~mask[rows][None, None], float("-inf")
            ).softmax(-1)
            count = len(ids)
            selected = torch.stack((
                torch.stack((weights[:, :, ids, video.start + ids],
                             weights[:, :, ids, spatial.start + ids]), dim=-1),
                torch.stack((weights[:, :, count + ids, video.start + ids],
                             weights[:, :, count + ids, spatial.start + ids]), dim=-1),
            ), dim=-2)
            # Cross-value contributions before the existing expert output map;
            # not the total difference from the original attention output.
            cross_v = selected[..., 0, 1, None] * vh[:, :, spatial].float()
            cross_s = selected[..., 1, 0, None] * vh[:, :, video].float()
            flags = q.new_tensor(self.vsp_directions).view(2, 1).expand(2, self.num_heads)
            self._record_pair_stats(
                layer, selected, torch.stack((cross_v, cross_s), dim=-2), flags, "mask"
            )
            for receiver, name in enumerate(("video", "spatial")):
                row = weights[:, :, receiver * count:(receiver + 1) * count]
                prefix = f"metric_vsp_l{layer}_{name}"
                self._vsp_metrics[f"{prefix}_entropy"] = -(row * row.clamp_min(1e-12).log()).sum(-1).mean()
                self._vsp_metrics[f"{prefix}_top1_mass"] = row.max(-1).values.mean()

    def _mixed_attention(
        self, q_cat: torch.Tensor, k_cat: torch.Tensor, v_cat: torch.Tensor,
        attention_mask: torch.Tensor, layer_idx: int = 0,
        expert_order=None, seq_lens=None, query_mode: str = "joint",
        key_expert_order=None, key_seq_lens=None,
    ) -> torch.Tensor:
        kwargs = dict(
            layer_idx=layer_idx, expert_order=expert_order, seq_lens=seq_lens,
            query_mode=query_mode, key_expert_order=key_expert_order,
            key_seq_lens=key_seq_lens,
        )
        if layer_idx not in self.vsp_layers or query_mode == "action_only":
            return super()._mixed_attention(q_cat, k_cat, v_cat, attention_mask, **kwargs)
        if query_mode not in {"joint", "video_spatial_prefill"}:
            raise ValueError(f"Unsupported V/S query mode: {query_mode}")
        if q_cat.shape[1] != k_cat.shape[1] or attention_mask.dtype != torch.bool:
            raise ValueError("V/S interaction requires square attention and a boolean mask")
        video, spatial = self._position_rows(expert_order, seq_lens, q_cat.shape[1])
        if self.vsp_mode == "mask":
            effective = self.position_mask(attention_mask, video, spatial)
            output = super()._mixed_attention(q_cat, k_cat, v_cat, effective, **kwargs)
            if bool(getattr(self, "_branch_effect_capture", False)):
                native = super()._mixed_attention(
                    q_cat, k_cat, v_cat, attention_mask, **kwargs
                )
                for region, name in ((video, "video"), (spatial, "spatial")):
                    record_branch_effect(
                        self,
                        mechanism="vs_position_mask",
                        layer_idx=int(layer_idx),
                        receiver=name,
                        base=native[:, region],
                        correction=output[:, region] - native[:, region],
                        query_mode=query_mode,
                    )
            if self.vsp_collect_diagnostics:
                self._mask_diagnostics(q_cat, k_cat, v_cat, effective, video, spatial, layer_idx)
            return output

        base = super()._mixed_attention(q_cat, k_cat, v_cat, attention_mask, **kwargs)
        # [B,H,N,2,D], modalities ordered [video, spatial]. The native
        # independent projections already make different hidden widths compatible.
        q = torch.stack((self._heads(q_cat[:, video]), self._heads(q_cat[:, spatial])), dim=-2)
        k = torch.stack((self._heads(k_cat[:, video]), self._heads(k_cat[:, spatial])), dim=-2)
        v = torch.stack((self._heads(v_cat[:, video]), self._heads(v_cat[:, spatial])), dim=-2)
        logits = (q.float() @ k.float().transpose(-1, -2)) * self.attn_head_dim ** -0.5
        weights = logits.softmax(-1)
        gates = torch.stack([
            torch.tanh(self.vsp_gates[f"{layer_idx}_{direction}"])
            if enabled else q.new_zeros(self.num_heads)
            for direction, enabled in zip(("video", "spatial"), self.vsp_directions)
        ])
        # Center on self-value to avoid adding a second self-read path:
        # pair_readout - self_value = p_cross * (other_value - self_value).
        cross = torch.stack((weights[..., 0, 1], weights[..., 1, 0]), dim=-1)
        exchange = v.flip(-2).float() - v.float()
        update = cross[..., None] * exchange * gates.t()[None, :, None, :, None].float()
        output = base.clone()
        video_update = self._flat(update[..., 0, :].to(base.dtype))
        spatial_update = self._flat(update[..., 1, :].to(base.dtype))
        output[:, video] = base[:, video] + video_update
        output[:, spatial] = base[:, spatial] + spatial_update
        record_branch_effect(
            self,
            mechanism="vs_position_pair",
            layer_idx=int(layer_idx),
            receiver="video",
            base=base[:, video],
            correction=video_update,
            query_mode=query_mode,
        )
        record_branch_effect(
            self,
            mechanism="vs_position_pair",
            layer_idx=int(layer_idx),
            receiver="spatial",
            base=base[:, spatial],
            correction=spatial_update,
            query_mode=query_mode,
        )
        if self.vsp_collect_diagnostics:
            self._record_pair_stats(layer_idx, weights.detach(), update.detach(), gates.detach(), "pair")
        return output

    def get_and_reset_attention_weights(self) -> list[dict]:
        """Attach prefill modality maps even when recording starts during denoising."""
        records = super().get_and_reset_attention_weights()
        for record in records:
            extra = self._vsp_records.get(int(record["layer_idx"]))
            if extra is not None:
                record.update(extra)
        return records
