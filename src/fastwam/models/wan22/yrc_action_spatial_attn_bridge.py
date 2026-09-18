"""Action←Spatial guided by Action←Video attention (shared MoT bridge).

Modes (set on MoTActionSpatialBridge.as_mode):
  - align: keep free A→S; aux KL(A→S || sg(A→V projected to S))
  - bias:  block free A→S; add τ·log(A→V→S) to A→S logits then attend V_s
  - route: block free A→S; use A→V→S weights directly on V_s (where follows V)
  - shared_k: map spatial_curr K into a video-comparable space (Linear, eye init)
  - none/fuse: passthrough (fuse is handled in FastWAM, not here)

Layout meta (set via set_as_layout before forward):
  video_len, spatial_curr_len, spatial_future_len, action_len, first_frame_len
  optional latent_to_patch [B, M, N] for V↔S bridge
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .yrc_mot import MoT
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


def project_av_to_as(
    attn_av: torch.Tensor,
    *,
    latent_to_patch: Optional[torch.Tensor] = None,
    target_len: int,
) -> torch.Tensor:
    """Map action→video-patch attention to action→spatial-latent attention.

    Args:
        attn_av: [B, H, La, Ff] or [B, La, Ff] probabilities over first-frame keys.
        latent_to_patch: [B, M, N] perceiver latent→patch (optional).
        target_len: M = spatial_curr length.

    Returns:
        Probabilities with same leading dims as input, last dim = target_len.
    """
    squeeze_h = False
    if attn_av.ndim == 3:
        attn_av = attn_av.unsqueeze(1)
        squeeze_h = True
    b, h, la, ff = attn_av.shape
    if latent_to_patch is not None:
        l2p = latent_to_patch.float()
        if l2p.shape[-1] != ff:
            l2p = F.interpolate(l2p, size=ff, mode="linear", align_corners=False)
        if l2p.shape[1] != target_len:
            # rare: M mismatch — interpolate over latent axis
            l2p = F.interpolate(
                l2p.transpose(1, 2), size=target_len, mode="linear", align_corners=False
            ).transpose(1, 2)
        l2p_n = l2p / l2p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mapped = torch.einsum("bhaf,bmf->bham", attn_av.float(), l2p_n)
    else:
        mapped = F.interpolate(
            attn_av.reshape(b * h * la, 1, ff),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).view(b, h, la, target_len)
    mapped = mapped / mapped.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    if squeeze_h:
        mapped = mapped.squeeze(1)
    return mapped


def kl_attn(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """KL(student || teacher) averaged over batch/heads/queries."""
    s = student.float().clamp_min(1e-8)
    t = teacher.float().clamp_min(1e-8)
    s = s / s.sum(dim=-1, keepdim=True)
    t = t / t.sum(dim=-1, keepdim=True)
    return (s * (s.log() - t.log())).sum(dim=-1).mean()


def upgrade_mot_to_as_bridge(
    mot: MoT,
    *,
    mode: str,
    bias_tau: float = 1.0,
    align_every_n_layers: int = 1,
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    """In-place class upgrade; registers optional Linear for shared_k."""
    if mode not in {"align", "bias", "route", "shared_k", "none", "fuse"}:
        raise ValueError(f"Unknown as_mode={mode}")
    mot.__class__ = MoTActionSpatialBridge
    mot.as_mode = str(mode)
    mot.as_bias_tau = float(bias_tau)
    mot.as_align_every_n = max(1, int(align_every_n_layers))
    mot._as_layout = None
    mot._as_l2p = None
    mot._as_align_losses: List[torch.Tensor] = []
    mot._as_last_metric = {}
    if mode == "shared_k" and not hasattr(mot, "spatial_k_align"):
        dim = int(mot.num_heads * mot.attn_head_dim)
        lin = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(dim, device=device, dtype=torch.float32))
        mot.add_module("spatial_k_align", lin.to(device=device, dtype=dtype))
        logger.info("MoTActionSpatialBridge: installed spatial_k_align (eye) dim=%d", dim)
    logger.info(
        "MoTActionSpatialBridge mode=%s bias_tau=%.3f align_every_n=%d",
        mot.as_mode,
        mot.as_bias_tau,
        mot.as_align_every_n,
    )
    return mot


class MoTActionSpatialBridge(MoT):
    """MoT with optional A→V→S guidance on action rows."""

    as_mode: str
    as_bias_tau: float
    as_align_every_n: int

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
        self._as_layout = {
            "Sv": int(video_len),
            "Sc": int(spatial_curr_len),
            "Sf": int(spatial_future_len),
            "Sa": int(action_len),
            "Ff": int(first_frame_len),
        }
        self._as_l2p = None if latent_to_patch is None else latent_to_patch
        self._as_align_losses = []
        self._as_last_metric = {}

    def pop_as_align_loss(self) -> Optional[torch.Tensor]:
        if not self._as_align_losses:
            return None
        loss = torch.stack(self._as_align_losses).mean()
        self._as_align_losses = []
        return loss

    def _slices(self):
        L = self._as_layout
        if L is None:
            return None
        sv, sc, sf, sa, ff = L["Sv"], L["Sc"], L["Sf"], L["Sa"], L["Ff"]
        v0, v1 = 0, sv
        sc0, sc1 = sv, sv + sc
        sf0, sf1 = sc1, sc1 + sf
        a0, a1 = sf1, sf1 + sa
        return {
            "video": slice(v0, v1),
            "first_video": slice(v0, v0 + min(ff, sv)),
            "spatial_curr": slice(sc0, sc1),
            "spatial_future": slice(sf0, sf1),
            "action": slice(a0, a1),
            "Sc": sc,
            "Ff": min(ff, sv),
        }

    def _scores_action_to(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_slice: slice,
        k_slice: slice,
    ) -> torch.Tensor:
        q_h = rearrange(q[:, q_slice], "b s (n d) -> b n s d", n=self.num_heads)
        k_h = rearrange(k[:, k_slice], "b s (n d) -> b n s d", n=self.num_heads)
        scale = q_h.shape[-1] ** -0.5
        return torch.einsum("bhqd,bhkd->bhqk", q_h.float(), k_h.float()) * scale

    def _apply_shared_k(self, k_cat: torch.Tensor) -> torch.Tensor:
        sl = self._slices()
        if sl is None or not hasattr(self, "spatial_k_align"):
            return k_cat
        k = k_cat.clone()
        sc = k[:, sl["spatial_curr"]]
        k[:, sl["spatial_curr"]] = self.spatial_k_align(sc)
        return k

    def _guided_as_output(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        use_prior_as_weights: bool,
    ) -> torch.Tensor:
        sl = self._slices()
        assert sl is not None
        logits_av = self._scores_action_to(q, k, sl["action"], sl["first_video"])
        attn_av = torch.softmax(logits_av, dim=-1)
        prior = project_av_to_as(
            attn_av, latent_to_patch=self._as_l2p, target_len=sl["Sc"]
        )
        logits_as = self._scores_action_to(q, k, sl["action"], sl["spatial_curr"])
        if use_prior_as_weights:
            attn_as = prior
        else:
            logits_as = logits_as + self.as_bias_tau * (prior.clamp_min(1e-8).log())
            attn_as = torch.softmax(logits_as, dim=-1)
        v_h = rearrange(v[:, sl["spatial_curr"]], "b s (n d) -> b n s d", n=self.num_heads)
        out_h = torch.einsum("bham,bhmd->bhad", attn_as.to(dtype=v_h.dtype), v_h)
        return rearrange(out_h, "b n s d -> b s (n d)", n=self.num_heads)

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_idx: int = 0,
        expert_order: Optional[list] = None,
        seq_lens: Optional[list] = None,
        query_mode: str = "joint",
        key_expert_order: Optional[list] = None,
        key_seq_lens: Optional[list] = None,
    ) -> torch.Tensor:
        mode = getattr(self, "as_mode", "none")
        sl = self._slices()
        # Prefill is video|spatial only — never treat it as action guidance.
        has_action_joint = (
            query_mode == "joint"
            and expert_order is not None
            and "action" in list(expert_order)
            and sl is not None
        )
        is_action_only = query_mode == "action_only" and sl is not None

        if mode == "shared_k" and sl is not None and hasattr(self, "spatial_k_align"):
            if has_action_joint:
                k_cat = self._apply_shared_k(k_cat)
            elif (
                query_mode == "joint"
                and expert_order is not None
                and list(expert_order) == ["video", "spatial"]
                and self._as_layout is not None
            ):
                # Prefill path: remap spatial_curr keys before caching for action.
                sv = int(self._as_layout["Sv"])
                sc = sl["Sc"]
                k_cat = k_cat.clone()
                k_cat[:, sv : sv + sc] = self.spatial_k_align(k_cat[:, sv : sv + sc])
            elif is_action_only and self._as_layout is not None:
                sv = int(self._as_layout["Sv"])
                sc = sl["Sc"]
                k_cat = k_cat.clone()
                sc_tok = k_cat[:, sv : sv + sc]
                k_cat[:, sv : sv + sc] = self.spatial_k_align(sc_tok)

        if mode == "align" and has_action_joint and self.training:
            out = super()._mixed_attention(
                q_cat,
                k_cat,
                v_cat,
                attention_mask,
                layer_idx=layer_idx,
                expert_order=expert_order,
                seq_lens=seq_lens,
                query_mode=query_mode,
                key_expert_order=key_expert_order,
                key_seq_lens=key_seq_lens,
            )
            if layer_idx % self.as_align_every_n == 0 and sl["Sc"] > 0 and sl["Ff"] > 0:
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

            out = super()._mixed_attention(
                q_cat,
                k_cat,
                v_cat,
                mask,
                layer_idx=layer_idx,
                expert_order=expert_order,
                seq_lens=seq_lens,
                query_mode=query_mode,
                key_expert_order=key_expert_order,
                key_seq_lens=key_seq_lens,
            )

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

        return super()._mixed_attention(
            q_cat,
            k_cat,
            v_cat,
            attention_mask,
            layer_idx=layer_idx,
            expert_order=expert_order,
            seq_lens=seq_lens,
            query_mode=query_mode,
            key_expert_order=key_expert_order,
            key_seq_lens=key_seq_lens,
        )
