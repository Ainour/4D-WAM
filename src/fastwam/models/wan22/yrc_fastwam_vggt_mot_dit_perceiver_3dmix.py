"""
FastWAM MoT + Perceiver with 3D-Mix-style semantic-conditioned gated fusion.

Maps the 3D-Mix formulas (arXiv:2603.24393) onto this codebase:
  - semantic stream  ≈ first-frame Wan **video** tokens
  - geometric stream ≈ VGGT → Perceiver **spatial** latents
  - fused spatial replaces the raw spatial tokens fed to MoT

No explicit gate labels: \(W_{gate}, W_s, W_g\) train via the existing
video / action / spatial losses only (same as 3D-Mix).

Equations (paper numbering):
  (1)  F_geo = W_proj F_VGGT          (here: optional Linear on perceiver out)
  (2)  s_global = mean(H_semantic)
  (3)  g_j = σ(W_gate [s_j ; F_geo,j])
  (4)  f_j = g_j ⊙ W_s s_j + (1-g_j) ⊙ W_g F_geo,j
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver import FastWAM as FastWAMPerceiver

logger = get_logger(__name__)


class SemanticConditionedGatedFusion(nn.Module):
    """3D-Mix gated blend of semantic (vision) and geometric (spatial) tokens."""

    def __init__(
        self,
        semantic_dim: int,
        geo_dim: int,
        fused_dim: Optional[int] = None,
    ):
        super().__init__()
        fused_dim = int(fused_dim or geo_dim)
        self.semantic_dim = int(semantic_dim)
        self.geo_dim = int(geo_dim)
        self.fused_dim = fused_dim

        # (1) project geo into fusion space (identity-sized when geo_dim == fused_dim)
        self.w_proj = nn.Linear(self.geo_dim, fused_dim)
        # project mean-pooled vision tokens into fusion space (paper: s already in D)
        self.w_sem = nn.Linear(self.semantic_dim, fused_dim)
        # (3) gate MLP (linear + sigmoid)
        self.w_gate = nn.Linear(2 * fused_dim, fused_dim)
        # (4) branch projections
        self.w_s = nn.Linear(fused_dim, fused_dim)
        self.w_g = nn.Linear(fused_dim, fused_dim)

        self._init_near_identity()

    def _init_near_identity(self) -> None:
        """Start near (0.5·sem + 0.5·geo): gate logits ~0 → σ≈0.5; branch maps ≈I."""
        for lin in (self.w_proj, self.w_sem, self.w_s, self.w_g):
            with torch.no_grad():
                if lin.weight.shape[0] == lin.weight.shape[1]:
                    lin.weight.copy_(
                        torch.eye(
                            lin.weight.shape[0],
                            device=lin.weight.device,
                            dtype=lin.weight.dtype,
                        )
                    )
                else:
                    nn.init.xavier_uniform_(lin.weight)
                lin.bias.zero_()
        # zero gate → sigmoid≈0.5 (equal mix of semantic / geo)
        nn.init.zeros_(self.w_gate.weight)
        nn.init.zeros_(self.w_gate.bias)

    def forward(
        self,
        semantic_tokens: torch.Tensor,
        geo_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            semantic_tokens: [B, S_v, D_sem]  (e.g. first-frame video tokens)
            geo_tokens:      [B, N, D_geo]    (e.g. Perceiver spatial latents)
        Returns:
            fused: [B, N, D_fused]
            gate:  [B, N, D_fused] in (0, 1); higher → more semantic / vision
        """
        if semantic_tokens.ndim != 3 or geo_tokens.ndim != 3:
            raise ValueError(
                f"Expected 3D tokens, got semantic={tuple(semantic_tokens.shape)} "
                f"geo={tuple(geo_tokens.shape)}"
            )
        # (2) global semantic summary, broadcast to N geo positions
        s_global = semantic_tokens.mean(dim=1, keepdim=True)  # [B, 1, D_sem]
        s = self.w_sem(s_global).expand(-1, geo_tokens.shape[1], -1)  # [B, N, D]
        # (1)
        f_geo = self.w_proj(geo_tokens)
        # (3)
        gate = torch.sigmoid(self.w_gate(torch.cat([s, f_geo], dim=-1)))
        # (4)
        fused = gate * self.w_s(s) + (1.0 - gate) * self.w_g(f_geo)
        return fused, gate


class FastWAMPerceiver3DMix(FastWAMPerceiver):
    """Perceiver MoT with 3D-Mix vision↔spatial gated fusion on the spatial stream."""

    vision_spatial_gate: SemanticConditionedGatedFusion

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        # Runtime always injects spatial_* / future-loss kwargs; base FastWAM
        # (non-future perceiver) does not accept them. Filter to the parent sig.
        parent_sig = inspect.signature(FastWAMPerceiver.from_wan22_pretrained)
        parent_has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in parent_sig.parameters.values()
        )
        if not parent_has_var_kw:
            allowed = {n for n in parent_sig.parameters if n != "cls"}
            kwargs = {k: v for k, v in kwargs.items() if k in allowed}

        model = super().from_wan22_pretrained(**kwargs)
        semantic_dim = int(getattr(model.video_expert, "hidden_dim", 3072))
        geo_dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
        model.vision_spatial_gate = SemanticConditionedGatedFusion(
            semantic_dim=semantic_dim,
            geo_dim=geo_dim,
            fused_dim=geo_dim,
        ).to(device=model.device, dtype=model.torch_dtype)
        model._last_gate_stats = {}
        logger.info(
            "FastWAMPerceiver3DMix: SemanticConditionedGatedFusion "
            "semantic_dim=%d geo_dim=%d fused_dim=%d",
            semantic_dim,
            geo_dim,
            geo_dim,
        )
        return model

    def _apply_3dmix(
        self,
        video_tokens: torch.Tensor,
        tokens_per_frame: int,
        spatial_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tpf = min(int(tokens_per_frame), int(video_tokens.shape[1]))
        fused, gate = self.vision_spatial_gate(video_tokens[:, :tpf], spatial_tokens)
        self._last_gate_stats = {
            "mean": float(gate.detach().float().mean().item()),
            "std": float(gate.detach().float().std().item()),
        }
        return fused, gate

    @contextmanager
    def _3dmix_hooks(self) -> Iterator[None]:
        """Rewrite spatial_perceiver outputs via vision tokens from video pre_dit.

        Call order in base FastWAM is always: video_expert.pre_dit → spatial_perceiver.
        """
        ctx: dict[str, Any] = {}
        orig_vpre = self.video_expert.pre_dit
        orig_sper = self.spatial_perceiver.forward

        def vpre_hook(*args, **kwargs):
            out = orig_vpre(*args, **kwargs)
            ctx["video_tokens"] = out["tokens"]
            ctx["tpf"] = int(out["meta"]["tokens_per_frame"])
            return out

        def sper_hook(x, return_attn: bool = False, **kwargs):
            if "video_tokens" not in ctx:
                raise RuntimeError(
                    "3D-Mix hook: spatial_perceiver ran before video pre_dit; "
                    "cannot build semantic-conditioned gate."
                )
            if return_attn:
                tokens, attn = orig_sper(x, return_attn=True, **kwargs)
            else:
                tokens = orig_sper(x, **kwargs)
                attn = None
            fused, _gate = self._apply_3dmix(ctx["video_tokens"], ctx["tpf"], tokens)
            if return_attn:
                return fused, attn
            return fused

        self.video_expert.pre_dit = vpre_hook  # type: ignore[method-assign]
        self.spatial_perceiver.forward = sper_hook  # type: ignore[method-assign]
        try:
            yield
        finally:
            self.video_expert.pre_dit = orig_vpre  # type: ignore[method-assign]
            self.spatial_perceiver.forward = orig_sper  # type: ignore[method-assign]

    def training_loss(self, sample, tiled: bool = False):
        with self._3dmix_hooks():
            loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
        if self._last_gate_stats:
            loss_dict = dict(loss_dict)
            loss_dict["metric_3dmix_gate_mean"] = self._last_gate_stats["mean"]
            loss_dict["metric_3dmix_gate_std"] = self._last_gate_stats["std"]
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(self, *args, **kwargs):
        with self._3dmix_hooks():
            return super()._predict_joint_noise(*args, **kwargs)

    @torch.no_grad()
    def infer_action(self, *args, **kwargs):
        with self._3dmix_hooks():
            return super().infer_action(*args, **kwargs)
