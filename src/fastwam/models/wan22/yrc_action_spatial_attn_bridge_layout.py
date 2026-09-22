"""AS MoT bridge compatible with stock ``yrc_mot.MoT`` (4-arg ``_mixed_attention``).

Does **not** modify ``yrc_mot`` or the original ``yrc_action_spatial_attn_bridge``.
Existing non-AS pipelines are untouched. AS train variants should use
``upgrade_mot_to_as_bridge_layout`` via ``FastWAMFutureASBridgeBaseLayout``.

Stock MoT only calls ``_mixed_attention(q, k, v, mask)``. This subclass:
  - never forwards extra kwargs to ``super()._mixed_attention``
  - infers joint / action_only / video-spatial prefill from ``_as_layout`` + shapes
  - keeps a local layer counter for align-every-n
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .yrc_action_spatial_attn_bridge import (
    MoTActionSpatialBridge,
    kl_attn,
    project_av_to_as,
)
from .yrc_mot import MoT

logger = get_logger(__name__)


def upgrade_mot_to_as_bridge_layout(
    mot: MoT,
    *,
    mode: str,
    bias_tau: float = 1.0,
    align_every_n_layers: int = 1,
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    """In-place class upgrade to layout-compatible AS bridge (no yrc_mot changes)."""
    if mode not in {"align", "bias", "route", "shared_k", "none", "fuse"}:
        raise ValueError(f"Unknown as_mode={mode}")
    mot.__class__ = MoTActionSpatialBridgeLayout
    mot.as_mode = str(mode)
    mot.as_bias_tau = float(bias_tau)
    mot.as_align_every_n = max(1, int(align_every_n_layers))
    mot._as_layout = getattr(mot, "_as_layout", None)
    mot._as_l2p = getattr(mot, "_as_l2p", None)
    mot._as_align_losses = list(getattr(mot, "_as_align_losses", []) or [])
    mot._as_last_metric = dict(getattr(mot, "_as_last_metric", {}) or {})
    mot._as_layer_counter = 0
    if mode == "shared_k" and not hasattr(mot, "spatial_k_align"):
        dim = int(mot.num_heads * mot.attn_head_dim)
        lin = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(dim, device=device, dtype=torch.float32))
        mot.add_module("spatial_k_align", lin.to(device=device, dtype=dtype))
        logger.info("MoTActionSpatialBridgeLayout: spatial_k_align (eye) dim=%d", dim)
    logger.info(
        "MoTActionSpatialBridgeLayout mode=%s bias_tau=%.3f align_every_n=%d",
        mot.as_mode,
        mot.as_bias_tau,
        mot.as_align_every_n,
    )
    return mot


class MoTActionSpatialBridgeLayout(MoTActionSpatialBridge):
    """Same AS modes as ``MoTActionSpatialBridge``, but safe with stock MoT API."""

    def set_as_layout(
        self,
        *,
        video_len: int,
        spatial_curr_len: int,
        spatial_future_len: int,
        action_len: int,
        first_frame_len: int,
        latent_to_patch: Optional[torch.Tensor] = None,
    ) -> None:
        super().set_as_layout(
            video_len=video_len,
            spatial_curr_len=spatial_curr_len,
            spatial_future_len=spatial_future_len,
            action_len=action_len,
            first_frame_len=first_frame_len,
            latent_to_patch=latent_to_patch,
        )
        self._as_layer_counter = 0

    def _infer_as_context(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
    ) -> tuple[bool, bool, bool]:
        """Return (has_action_joint, is_action_only, is_video_spatial_prefill)."""
        L = self._as_layout
        if L is None:
            return False, False, False
        sv, sc, sf, sa = L["Sv"], L["Sc"], L["Sf"], L["Sa"]
        total = sv + sc + sf + sa
        sq, sk = int(q_cat.shape[1]), int(k_cat.shape[1])
        if sq == total and sk == total and sa > 0:
            return True, False, False
        if sq == sa and sa > 0 and (sk == total or sk == sv + sc + sa or sk == sv + sa):
            return False, True, False
        if sq == sv + sc + sf and sk == sv + sc + sf:
            return False, False, True
        if sq == sv + sc and sk == sv + sc:
            return False, False, True
        return False, False, False

    def _base_mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return MoT._mixed_attention(self, q_cat, k_cat, v_cat, attention_mask)

    def _next_as_layer_idx(self) -> int:
        idx = int(getattr(self, "_as_layer_counter", 0))
        self._as_layer_counter = idx + 1
        return idx

    def _reset_as_layer_counter(self) -> None:
        self._as_layer_counter = 0

    def forward(self, *args, **kwargs):
        self._reset_as_layer_counter()
        return MoT.forward(self, *args, **kwargs)

    def forward_action_with_video_cache(self, *args, **kwargs):
        self._reset_as_layer_counter()
        return MoT.forward_action_with_video_cache(self, *args, **kwargs)

    def forward_action_with_video_spatial_cache(self, *args, **kwargs):
        self._reset_as_layer_counter()
        return MoT.forward_action_with_video_spatial_cache(self, *args, **kwargs)

    def prefill_video_spatial_cache(self, *args, **kwargs):
        self._reset_as_layer_counter()
        return MoT.prefill_video_spatial_cache(self, *args, **kwargs)

    def prefill_video_cache(self, *args, **kwargs):
        self._reset_as_layer_counter()
        return MoT.prefill_video_cache(self, *args, **kwargs)

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del args, kwargs
        mode = getattr(self, "as_mode", "none")
        sl = self._slices()
        layer_idx = self._next_as_layer_idx()
        has_action_joint, is_action_only, is_vs_prefill = self._infer_as_context(q_cat, k_cat)

        if mode == "shared_k" and sl is not None and hasattr(self, "spatial_k_align"):
            if has_action_joint:
                k_cat = self._apply_shared_k(k_cat)
            elif is_vs_prefill and self._as_layout is not None:
                sv = int(self._as_layout["Sv"])
                sc = sl["Sc"]
                k_cat = k_cat.clone()
                k_cat[:, sv : sv + sc] = self.spatial_k_align(k_cat[:, sv : sv + sc])
            elif is_action_only and self._as_layout is not None:
                sv = int(self._as_layout["Sv"])
                sc = sl["Sc"]
                k_cat = k_cat.clone()
                k_cat[:, sv : sv + sc] = self.spatial_k_align(k_cat[:, sv : sv + sc])

        if mode == "align" and has_action_joint and self.training:
            out = self._base_mixed_attention(q_cat, k_cat, v_cat, attention_mask)
            if layer_idx % self.as_align_every_n == 0 and sl is not None and sl["Sc"] > 0 and sl["Ff"] > 0:
                logits_av = self._scores_action_to(
                    q_cat, k_cat, sl["action"], sl["first_video"]
                )
                logits_as = self._scores_action_to(
                    q_cat, k_cat, sl["action"], sl["spatial_curr"]
                )
                pav = torch.softmax(logits_av, dim=-1)
                pas = torch.softmax(logits_as, dim=-1)
                teacher = project_av_to_as(
                    pav.detach(), latent_to_patch=self._as_l2p, target_len=sl["Sc"]
                )
                loss = kl_attn(pas, teacher)
                self._as_align_losses.append(loss)
                self._as_last_metric = {"metric_as_kl": float(loss.detach().item())}
            return out

        if mode in {"bias", "route"} and sl is not None and sl["Sc"] > 0 and (has_action_joint or is_action_only):
            mask = attention_mask
            if has_action_joint:
                mask = attention_mask.clone()
                mask[sl["action"], sl["spatial_curr"]] = False
            elif is_action_only and self._as_layout is not None:
                mask = attention_mask.clone()
                sv = int(self._as_layout["Sv"])
                sc = sl["Sc"]
                mask[:, sv : sv + sc] = False

            out = self._base_mixed_attention(q_cat, k_cat, v_cat, mask)

            if has_action_joint:
                guided = self._guided_as_output(
                    q_cat, k_cat, v_cat, use_prior_as_weights=(mode == "route")
                )
                out = out.clone()
                out[:, sl["action"]] = out[:, sl["action"]] + guided
            elif is_action_only and self._as_layout is not None:
                sv = int(self._as_layout["Sv"])
                sc = sl["Sc"]
                ff = sl["Ff"]
                q_h = rearrange(q_cat, "b s (n d) -> b n s d", n=self.num_heads)
                k_h = rearrange(k_cat, "b s (n d) -> b n s d", n=self.num_heads)
                v_h = rearrange(v_cat, "b s (n d) -> b n s d", n=self.num_heads)
                scale = q_h.shape[-1] ** -0.5
                logits_av = (
                    torch.einsum("bhqd,bhkd->bhqk", q_h.float(), k_h[:, :, :ff].float())
                    * scale
                )
                pav = torch.softmax(logits_av, dim=-1)
                prior = project_av_to_as(
                    pav, latent_to_patch=self._as_l2p, target_len=sc
                )
                k_sc = k_h[:, :, sv : sv + sc]
                v_sc = v_h[:, :, sv : sv + sc]
                logits_as = (
                    torch.einsum("bhqd,bhkd->bhqk", q_h.float(), k_sc.float()) * scale
                )
                if mode == "route":
                    attn_as = prior.to(dtype=v_sc.dtype)
                else:
                    logits_as = logits_as + self.as_bias_tau * prior.clamp_min(1e-8).log()
                    attn_as = torch.softmax(logits_as, dim=-1).to(dtype=v_sc.dtype)
                guided_h = torch.einsum("bham,bhmd->bhad", attn_as, v_sc)
                guided = rearrange(guided_h, "b n s d -> b s (n d)", n=self.num_heads)
                out = out + guided
            return out

        return self._base_mixed_attention(q_cat, k_cat, v_cat, attention_mask)
