"""Training-only candidate supervision; native joint/cached attention is unchanged."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from einops import rearrange

from .yrc_mot import MoT


def candidate_support(probabilities: torch.Tensor, coverage: float) -> torch.Tensor:
    """Minimal top-mass set, INCLUDING the token crossing ``coverage``.

    Input/output are [B,A,N]; stable sorting makes ties deterministic. This is
    a detached pseudo-label, never a hard mask applied to the model forward.
    """
    if not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("Candidate coverage must be in (0,1].")
    if probabilities.ndim != 3 or probabilities.shape[-1] == 0:
        raise ValueError("Expected nonempty probabilities [B,A,N].")
    with torch.no_grad():
        if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("Candidate probabilities must be finite and nonnegative.")
        total = probabilities.sum(-1, keepdim=True)
        if (total <= 0).any():
            raise ValueError("Candidate probabilities must have positive row mass.")
        probabilities = probabilities.float() / total.float()
        if coverage == 1:
            return torch.ones_like(probabilities, dtype=torch.bool)
        values, indices = probabilities.sort(dim=-1, descending=True, stable=True)
        selected = values.cumsum(-1) - values < coverage
        return torch.zeros_like(selected).scatter(-1, indices, selected)


def candidate_hinge_loss(
    spatial: torch.Tensor,
    support: torch.Tensor,
    minimum_mass: float,
    valid_queries: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Hinge on set mass, leaving within-set and outside-set ranking free.

    Spatial probabilities are [B,A,N]. Padded action queries are excluded,
    including from diagnostics. All-padded batches have zero loss/gradient.
    """
    if not math.isfinite(minimum_mass) or not 0 < minimum_mass <= 1:
        raise ValueError("minimum_mass must be in (0,1].")
    if spatial.ndim != 3 or spatial.shape != support.shape or support.dtype != torch.bool:
        raise ValueError("Expected matching spatial/support [B,A,N], boolean support.")
    mass = (spatial.float() * support.detach()).sum(-1)
    if valid_queries is None:
        valid_queries = torch.ones_like(mass, dtype=torch.bool)
    if valid_queries.shape != mass.shape or valid_queries.dtype != torch.bool:
        raise ValueError("valid_queries must be boolean [B,A].")
    valid = valid_queries.to(device=mass.device, dtype=mass.dtype)
    denominator = valid.sum().clamp_min(1)

    def mean(value: torch.Tensor) -> torch.Tensor:
        return (value * valid).sum() / denominator

    loss = mean(torch.relu(minimum_mass - mass).square())
    metrics = {
        "inside_mass": mean(mass.detach()),
        "support_fraction": mean(support.float().mean(-1)),
        "violation_fraction": mean((mass.detach() < minimum_mass).float()),
        "spatial_entropy": mean(-(spatial.detach().float().clamp_min(1e-12).log()
                                  * spatial.detach().float()).sum(-1)),
    }
    return loss, metrics


def ema_momentum(step: int, total_steps: int, initial: float, final: float) -> float:
    """Cosine EMA decay; NOT a loss/LR warm-up. Step zero uses initial decay."""
    if not (0 <= initial <= final <= 1) or initial >= 1:
        raise ValueError("EMA requires 0 <= initial <= final <= 1 and initial < 1.")
    if total_steps < 1 or step < 0:
        raise ValueError("EMA step must be nonnegative and total_steps positive.")
    progress = min(step / max(total_steps - 1, 1), 1.0)
    return final - (final - initial) * (1.0 + math.cos(math.pi * progress)) / 2.0


def upgrade_mot_candidate_capture(
    mot: MoT,
    *,
    layers: Sequence[int],
    video_grid_hw: tuple[int, int],
    head_grid_hw: tuple[int, int],
) -> None:
    """Upgrade only this variant's instance; introduce no parameters or masks."""
    layers = tuple(sorted(set(int(layer) for layer in layers)))
    if not layers or any(layer < 0 or layer >= mot.num_layers for layer in layers):
        raise ValueError(f"Invalid candidate layers {layers} for {mot.num_layers} layers.")
    if (len(video_grid_hw) != 2 or len(head_grid_hw) != 2
            or min(*video_grid_hw, *head_grid_hw) <= 0
            or video_grid_hw[1] != head_grid_hw[1]
            or video_grid_hw[0] < head_grid_hw[0]):
        raise ValueError("Head camera must be the full-width top region of the video grid.")
    mot.__class__ = MoTCandidateCapture
    mot.candidate_layers = layers
    mot.candidate_video_hw = tuple(video_grid_hw)
    mot.candidate_head_hw = tuple(head_grid_hw)
    mot.candidate_layout = None
    mot.candidate_capture = None
    mot.candidate_maps = {}


class MoTCandidateCapture(MoT):
    """Observe small A->modality matrices without changing MoT outputs."""

    def set_candidate_layout(
        self, video_len: int, spatial_curr_len: int, spatial_future_len: int,
        action_len: int, first_frame_len: int,
    ) -> None:
        if first_frame_len != math.prod(self.candidate_video_hw):
            raise ValueError("First-frame video tokens do not match the configured grid.")
        if spatial_curr_len != math.prod(self.candidate_head_hw):
            raise ValueError("Candidate supervision requires the matching GridPool grid.")
        if video_len < first_frame_len or spatial_future_len < 0 or action_len <= 0:
            raise ValueError("Invalid video/spatial/action layout.")
        self.candidate_layout = (video_len, spatial_curr_len, spatial_future_len, action_len)

    def _mixed_attention(
        self, q_cat, k_cat, v_cat, attention_mask, layer_idx=0,
        expert_order=None, seq_lens=None, query_mode="joint",
        key_expert_order=None, key_seq_lens=None,
    ):
        base = super()._mixed_attention(
            q_cat, k_cat, v_cat, attention_mask, layer_idx=layer_idx,
            expert_order=expert_order, seq_lens=seq_lens, query_mode=query_mode,
            key_expert_order=key_expert_order, key_seq_lens=key_seq_lens,
        )
        mode = self.candidate_capture
        if mode is None or layer_idx not in self.candidate_layers:
            return base
        if mode not in {"video", "spatial"} or self.candidate_layout is None:
            raise RuntimeError("Candidate capture requires a valid mode and layout.")
        if query_mode != "joint" or expert_order is None or seq_lens is None:
            raise RuntimeError("Training candidate capture requires explicit joint metadata.")
        if len(expert_order) != len(seq_lens) or len(set(expert_order)) != len(expert_order):
            raise ValueError("Invalid expert metadata.")
        video_len, current_len, future_len, action_len = self.candidate_layout
        expected = {"video": video_len, "spatial": current_len + future_len, "action": action_len}
        if dict(zip(expert_order, seq_lens)) != expected:
            raise ValueError("Candidate layout disagrees with actual expert lengths.")
        slices, start = {}, 0
        for name, length in zip(expert_order, seq_lens):
            slices[name] = slice(start, start + length)
            start += length
        if start != q_cat.shape[1] or start != k_cat.shape[1]:
            raise ValueError("Candidate layout disagrees with attention tensor lengths.")
        action = slices["action"]
        begin = slices[mode].start
        count = math.prod(self.candidate_head_hw)
        region = slice(begin, begin + count)
        if attention_mask.ndim != 2 or attention_mask.dtype != torch.bool:
            raise ValueError("Expected the native 2-D boolean attention mask.")
        visible = attention_mask[action, region]
        if not visible.any(-1).all():
            raise ValueError("Candidate attention has fully masked action queries.")
        q = rearrange(q_cat[:, action], "b a (h d) -> b h a d", h=self.num_heads)
        k = rearrange(k_cat[:, region], "b n (h d) -> b h n d", h=self.num_heads)
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
            logits = logits.masked_fill(~visible[None, None], float("-inf"))
            # Condition EACH head on this modality, then average heads. This removes
            # joint modality mass from the target/loss, and avoids cross-head matching.
            self.candidate_maps[int(layer_idx)] = logits.softmax(-1).mean(1)
        return base
