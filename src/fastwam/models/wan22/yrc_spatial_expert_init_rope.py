"""Opt-in SpatialDiT initialization and positional encoding for MoT spatial tokens.

Two independent mechanisms, both applied per model instance only:

1. **Wan initialization** (``build_spatial_backbone_state`` /
   ``load_spatial_backbone``).  The SpatialDiT backbone is interpolated from the
   Wan2.2 video DiT with the same recipe as the ActionDiT backbone
   (``scripts/preprocess_action_dit_backbone.py``): sequential 1-D linear
   interpolation of every mismatched dimension and ``alpha = sqrt(d_src/d_dst)``
   when the last dimension is resized.  SpatialDiT always feeds a zero
   ``t_mod`` to its blocks, whereas Wan blocks never run without timestep
   modulation.  The Wan timestep-0 modulation (the value Wan applies to its clean
   conditioning frame) is therefore folded into every block's ``modulation``
   before resizing, so a width-preserving copy reproduces the Wan block exactly.

2. **Head-aligned RoPE** (``install_head_aligned_rope``).  Stock SpatialDiT uses
   ``precompute_freqs_cis(..., end=1)``: every spatial token is rotated by
   position 0, i.e. attention sees no spatial position at all.  This mechanism
   gives row-major GridPool token ``(r, c)`` the Wan 3-D RoPE of head-video token
   ``(frame, r, c)``: current tokens use latent frame 0 and future tokens use the
   configured future latent frame.  Head camera = full-width top region of the
   composite video grid.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from fastwam.utils.logging_config import get_logger

from .wan_video_dit import sinusoidal_embedding_1d
from .yrc_spatial_dit import SpatialDiT

logger = get_logger(__name__)

SPATIAL_BACKBONE_PAYLOAD_KIND = "spatial_dit_backbone_wan_interp"
SPATIAL_BACKBONE_META_KEYS = (
    "hidden_dim",
    "ffn_dim",
    "num_heads",
    "attn_head_dim",
    "num_layers",
    "text_dim",
)
SPATIAL_ROPE_MODES = ("none", "head_aligned")


# ---------------------------------------------------------------------------
# Wan initialization
# ---------------------------------------------------------------------------


def spatial_expert_meta(spatial_expert: SpatialDiT) -> Dict[str, int]:
    """Structural metadata that a backbone payload must match exactly."""
    return {
        "hidden_dim": int(spatial_expert.hidden_dim),
        "ffn_dim": int(spatial_expert.ffn_dim),
        "num_heads": int(spatial_expert.num_heads),
        "attn_head_dim": int(spatial_expert.attn_head_dim),
        "num_layers": int(len(spatial_expert.blocks)),
        "text_dim": -1 if spatial_expert.text_dim is None else int(spatial_expert.text_dim),
    }


@torch.no_grad()
def wan_timestep_modulation(video_expert: Any, timestep: float = 0.0) -> torch.Tensor:
    """Return Wan's per-block-shared time modulation ``[1, 6, D_video]`` (fp32).

    Mirrors ``WanModel.pre_dit``: sinusoid -> time_embedding -> time_projection.
    """
    first = next(video_expert.time_embedding.parameters())
    position = torch.tensor([float(timestep)], device=first.device, dtype=torch.float32)
    t_emb = sinusoidal_embedding_1d(int(video_expert.freq_dim), position).to(first.dtype)
    t = video_expert.time_embedding(t_emb)
    t_mod = video_expert.time_projection(t).unflatten(1, (6, int(video_expert.hidden_dim)))
    return t_mod.float()


def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def resize_tensor_like_action_backbone(
    src: torch.Tensor, target_shape: Sequence[int]
) -> torch.Tensor:
    """Sequential per-dimension 1-D linear resize (ActionDiT preprocessing recipe)."""
    target_shape = tuple(int(v) for v in target_shape)
    if tuple(src.shape) == target_shape:
        return src.to(torch.float32)
    if src.ndim != len(target_shape):
        raise ValueError(
            f"Rank mismatch for resize: src={tuple(src.shape)}, target={target_shape}"
        )
    out = src.to(torch.float32)
    for dim, new_size in enumerate(target_shape):
        if out.shape[dim] == new_size:
            continue
        moved = out.movedim(dim, -1).contiguous()
        moved = _interpolate_last_dim(moved, new_size)
        out = moved.movedim(-1, dim).contiguous()
    if tuple(out.shape) != target_shape:
        raise ValueError(f"Resize produced {tuple(out.shape)}, expected {target_shape}")
    return out


@torch.no_grad()
def build_spatial_backbone_state(
    video_state: Mapping[str, torch.Tensor],
    spatial_state: Mapping[str, torch.Tensor],
    wan_t_mod: torch.Tensor,
    *,
    apply_alpha_scaling: bool = True,
) -> tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Map every SpatialDiT parameter from the Wan video DiT state dict.

    Args:
        video_state: Wan video DiT ``state_dict()``.
        spatial_state: Target SpatialDiT ``state_dict()`` (defines keys/shapes/dtypes).
        wan_t_mod: Wan timestep modulation ``[1, 6, D_video]`` folded into each
            ``blocks.*.modulation`` because SpatialDiT feeds ``t_mod = 0``.
        apply_alpha_scaling: Multiply by ``sqrt(d_src/d_dst)`` when the last
            dimension is resized (same rule as the ActionDiT backbone).

    Returns:
        ``(state, stats)`` with CPU tensors in the target dtypes.
    """
    missing = sorted(k for k in spatial_state if k not in video_state)
    if missing:
        raise ValueError(
            f"{len(missing)} SpatialDiT keys have no Wan counterpart, e.g. {missing[:5]}"
        )
    state: Dict[str, torch.Tensor] = {}
    stats = {"copied": 0, "interpolated": 0, "modulation_folded": 0}
    for key in sorted(spatial_state):
        target = spatial_state[key]
        src = video_state[key].to(torch.float32)
        if key.startswith("blocks.") and key.endswith(".modulation"):
            if tuple(wan_t_mod.shape) != tuple(src.shape):
                raise ValueError(
                    f"wan_t_mod shape {tuple(wan_t_mod.shape)} must match {key} "
                    f"shape {tuple(src.shape)}"
                )
            src = src + wan_t_mod.to(device=src.device, dtype=torch.float32)
            stats["modulation_folded"] += 1
        if tuple(src.shape) == tuple(target.shape):
            value = src
            stats["copied"] += 1
        else:
            value = resize_tensor_like_action_backbone(src, tuple(target.shape))
            if apply_alpha_scaling and src.ndim >= 2 and src.shape[-1] != target.shape[-1]:
                value = value * math.sqrt(float(src.shape[-1]) / float(target.shape[-1]))
            stats["interpolated"] += 1
        state[key] = value.to(dtype=target.dtype, device="cpu").contiguous()
    return state, stats


def load_spatial_backbone(spatial_expert: SpatialDiT, path: str) -> Dict[str, Any]:
    """Strictly load a Wan-interpolated SpatialDiT backbone payload in place.

    Relative paths resolve against the repository root, like
    ``ActionDiT.from_pretrained``.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[4] / resolved
    if not resolved.is_file():
        raise FileNotFoundError(
            f"spatial_dit_pretrained_path does not exist: {resolved}. "
            "Generate it with scripts/preprocess_spatial_dit_backbone.py."
        )
    payload = torch.load(str(resolved), map_location="cpu")
    if not isinstance(payload, dict) or payload.get("kind") != SPATIAL_BACKBONE_PAYLOAD_KIND:
        raise ValueError(
            f"{path} is not a SpatialDiT backbone payload "
            f"(expected kind={SPATIAL_BACKBONE_PAYLOAD_KIND!r})."
        )
    expected_meta = spatial_expert_meta(spatial_expert)
    meta = payload.get("meta", {})
    mismatched = {
        key: (meta.get(key), expected_meta[key])
        for key in SPATIAL_BACKBONE_META_KEYS
        if meta.get(key) != expected_meta[key]
    }
    if mismatched:
        raise ValueError(f"SpatialDiT payload meta mismatch (payload, model): {mismatched}")
    state = payload["state_dict"]
    expected = spatial_expert.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            "SpatialDiT payload keys differ from model: "
            f"missing={sorted(set(expected) - set(state))[:5]} "
            f"unexpected={sorted(set(state) - set(expected))[:5]}"
        )
    bad_shapes = [k for k in expected if tuple(state[k].shape) != tuple(expected[k].shape)]
    if bad_shapes:
        raise ValueError(f"SpatialDiT payload shape mismatch for {bad_shapes[:5]}")
    spatial_expert.load_state_dict(state, strict=True)
    return payload


# ---------------------------------------------------------------------------
# Head-aligned RoPE
# ---------------------------------------------------------------------------


def _validate_hw(value: Sequence[int], name: str) -> tuple[int, int]:
    if len(value) != 2 or any(int(v) != v or int(v) <= 0 for v in value):
        raise ValueError(f"{name} must be two positive integers, got {value!r}")
    return int(value[0]), int(value[1])


def head_aligned_spatial_freqs(
    video_freqs_3d: Sequence[torch.Tensor],
    *,
    head_grid_hw: Sequence[int],
    latent_frame: int,
) -> torch.Tensor:
    """Wan 3-D RoPE of head-video tokens ``(latent_frame, r, c)``, row-major.

    Args:
        video_freqs_3d: ``(f_freqs, h_freqs, w_freqs)`` from ``WanModel.freqs``,
            each ``[end, d_i]`` complex.
        head_grid_hw: ``(H, W)`` head region at the top of the video grid.
        latent_frame: Latent frame index for every returned token.

    Returns:
        Complex tensor ``[H*W, 1, sum(d_i)]`` laid out exactly like
        ``WanModel.pre_dit`` freqs for the same positions.
    """
    if len(video_freqs_3d) != 3:
        raise ValueError("video_freqs_3d must contain (frame, height, width) tables")
    f_freqs, h_freqs, w_freqs = video_freqs_3d
    height, width = _validate_hw(head_grid_hw, "head_grid_hw")
    if not 0 <= latent_frame < f_freqs.shape[0]:
        raise ValueError(f"latent_frame={latent_frame} outside [0, {f_freqs.shape[0]})")
    if height > h_freqs.shape[0] or width > w_freqs.shape[0]:
        raise ValueError("head grid exceeds the RoPE table length")
    freqs = torch.cat(
        [
            f_freqs[latent_frame].view(1, 1, -1).expand(height, width, -1),
            h_freqs[:height].view(height, 1, -1).expand(height, width, -1),
            w_freqs[:width].view(1, width, -1).expand(height, width, -1),
        ],
        dim=-1,
    )
    return freqs.reshape(height * width, 1, -1).contiguous()


class HeadAlignedRoPESpatialDiT(SpatialDiT):
    """SpatialDiT whose ``pre_dit`` returns head-aligned 3-D RoPE frequencies.

    Only ``freqs`` changes; tokens, ``t_mod`` and text context are untouched.
    Accepted sequence layouts (row-major GridPool tokens):
      * ``[current]``             -> length ``H*W``
      * ``[current, future]``     -> length ``2*H*W`` (training, joint inference,
        and action prefill where the future slot is zero and masked from action).
    """

    def pre_dit(self, tokens, context=None, context_mask=None) -> Dict[str, Any]:
        out = super().pre_dit(tokens, context=context, context_mask=context_mask)
        seq_len = int(tokens.shape[1])
        if seq_len == self.head_rope_curr_freqs.shape[0]:
            freqs = self.head_rope_curr_freqs
        elif seq_len == self.head_rope_full_freqs.shape[0]:
            freqs = self.head_rope_full_freqs
        else:
            raise ValueError(
                f"Head-aligned RoPE expects {self.head_rope_curr_freqs.shape[0]} or "
                f"{self.head_rope_full_freqs.shape[0]} spatial tokens, got {seq_len}."
            )
        # Keep the complex dtype: casting to the token dtype would drop the
        # imaginary part (the stock position-0 table survives that only because
        # it equals 1+0j).
        out["freqs"] = freqs.to(device=tokens.device)
        return out


def install_head_aligned_rope(
    spatial_expert: SpatialDiT,
    video_expert: Any,
    *,
    video_grid_hw: Sequence[int],
    head_grid_hw: Sequence[int],
    future_latent_frame: int,
) -> SpatialDiT:
    """Upgrade this SpatialDiT instance only; the global class is never patched."""
    if type(spatial_expert) is not SpatialDiT:
        raise ValueError(
            f"Head-aligned RoPE requires a plain SpatialDiT, got {type(spatial_expert).__name__}"
        )
    video_hw = _validate_hw(video_grid_hw, "video_grid_hw")
    head_hw = _validate_hw(head_grid_hw, "head_grid_hw")
    if head_hw[1] != video_hw[1] or head_hw[0] > video_hw[0]:
        raise ValueError("Head camera must be the full-width top region of the video grid")
    if int(spatial_expert.attn_head_dim) != int(video_expert.attn_head_dim):
        raise ValueError("Spatial and video experts must share attn_head_dim for RoPE")
    if int(future_latent_frame) != future_latent_frame or future_latent_frame < 1:
        raise ValueError(f"future_latent_frame must be an integer >= 1, got {future_latent_frame}")
    video_freqs = tuple(video_expert.freqs)
    curr = head_aligned_spatial_freqs(video_freqs, head_grid_hw=head_hw, latent_frame=0)
    future = head_aligned_spatial_freqs(
        video_freqs, head_grid_hw=head_hw, latent_frame=int(future_latent_frame)
    )
    if curr.shape[-1] * 2 != int(spatial_expert.attn_head_dim):
        raise ValueError("RoPE table width does not match attn_head_dim / 2")

    spatial_expert.__class__ = HeadAlignedRoPESpatialDiT
    # Plain attributes (not buffers): Module.to(dtype) would cast complex tables
    # to a real dtype. They are deterministic and rebuilt on construction.
    spatial_expert.head_rope_curr_freqs = curr
    spatial_expert.head_rope_full_freqs = torch.cat([curr, future], dim=0)
    spatial_expert.head_rope_video_grid_hw = video_hw
    spatial_expert.head_rope_head_grid_hw = head_hw
    spatial_expert.head_rope_future_latent_frame = int(future_latent_frame)
    return spatial_expert


def validate_rope_mode(mode: str) -> str:
    mode = str(mode)
    if mode not in SPATIAL_ROPE_MODES:
        raise ValueError(f"spatial_rope_mode must be one of {SPATIAL_ROPE_MODES}, got {mode!r}")
    return mode


def expected_variant_meta(
    *,
    spatial_init: str,
    rope_mode: str,
    video_grid_hw: Optional[Sequence[int]],
    head_grid_hw: Optional[Sequence[int]],
    future_latent_frame: Optional[int],
) -> Dict[str, Any]:
    """Checkpoint signature; RoPE adds no parameters, so it must be recorded."""
    return {
        "spatial_init": str(spatial_init),
        "spatial_rope_mode": str(rope_mode),
        "spatial_rope_video_grid_hw": None if video_grid_hw is None else list(video_grid_hw),
        "spatial_rope_head_grid_hw": None if head_grid_hw is None else list(head_grid_hw),
        "spatial_rope_future_latent_frame": future_latent_frame,
    }
