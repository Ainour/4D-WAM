"""FastWAMFutureAntiCollapse + Seeker-conditioned spatial Perceiver (standalone)."""

from __future__ import annotations

from typing import Any, Optional

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import FastWAMFutureAntiCollapse
from .yrc_spatial_focus_seeker import SpatialSeekerResampler

logger = get_logger(__name__)


class FastWAMFutureSeeker(FastWAMFutureAntiCollapse):
    """Anti-collapse future MoT with Seeker query composition on spatial patches."""

    def __init__(self, *args, seeker_iters: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.seeker_iters = int(seeker_iters)
        self._focus_context: Optional[torch.Tensor] = None
        self._focus_context_mask: Optional[torch.Tensor] = None
        self._focus_proprio: Optional[torch.Tensor] = None

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        seeker_iters = int(kwargs.pop("seeker_iters", 2))
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model.seeker_iters = seeker_iters
        model._focus_context = None
        model._focus_context_mask = None
        model._focus_proprio = None
        model._install_seeker_perceiver()
        logger.info("FastWAMFutureSeeker: seeker_iters=%d", model.seeker_iters)
        return model

    def _install_seeker_perceiver(self) -> None:
        old = self.spatial_perceiver
        new = SpatialSeekerResampler.from_base_perceiver(
            old,
            proprio_dim=self.proprio_dim,
            seeker_iters=self.seeker_iters,
        ).to(device=self.device, dtype=self.torch_dtype)
        self.spatial_perceiver = new

    def _clear_focus(self) -> None:
        self._focus_context = None
        self._focus_context_mask = None
        self._focus_proprio = None

    def build_inputs(self, sample, tiled: bool = False):
        out = super().build_inputs(sample, tiled=tiled)
        self._focus_context = out["context"]
        self._focus_context_mask = out["context_mask"]
        prop = sample.get("proprio", None)
        if prop is not None:
            self._focus_proprio = prop[:, 0].to(device=self.device, dtype=self.torch_dtype)
        else:
            self._focus_proprio = None
        return out

    def _encode_vggt_spatial(self, vggt_images: torch.Tensor, return_attn: bool = False):
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        perc_kwargs = dict(
            context=self._focus_context,
            context_mask=self._focus_context_mask,
            proprio=self._focus_proprio,
        )
        if return_attn:
            latents, l2p = self.spatial_perceiver(
                spatial_raw, return_attn=True, **perc_kwargs
            )
            return latents.to(dtype=self.torch_dtype), l2p, int(spatial_raw.shape[1])
        return self.spatial_perceiver(spatial_raw, **perc_kwargs).to(dtype=self.torch_dtype)

    def training_loss(self, sample, tiled: bool = False):
        try:
            loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
            perc = self.spatial_perceiver
            if hasattr(perc, "_last_seeker_entropy"):
                loss_dict["metric_seeker_attn_entropy"] = float(perc._last_seeker_entropy)
            return loss_total, loss_dict
        finally:
            self._clear_focus()

    def infer_action(
        self,
        prompt: Optional[str] = None,
        input_image: torch.Tensor = None,
        action_horizon: int = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, Any]:
        # Resolve context (with proprio) once, then stash for Seeker encode.
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            ctx, cm = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            ctx, cm = context, context_mask
            if ctx.ndim == 2:
                ctx = ctx.unsqueeze(0)
            if cm.ndim == 1:
                cm = cm.unsqueeze(0)
            ctx = ctx.to(device=self.device, dtype=self.torch_dtype)
            cm = cm.to(device=self.device, dtype=torch.bool)

        prop_for_film = None
        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
            prop_for_film = proprio
            if self.proprio_encoder is not None:
                ctx, cm = self._append_proprio_to_context(ctx, cm, proprio)
                proprio_for_parent = None
            else:
                proprio_for_parent = proprio
        else:
            proprio_for_parent = None

        self._focus_context = ctx
        self._focus_context_mask = cm
        self._focus_proprio = prop_for_film
        try:
            return super().infer_action(
                prompt=None,
                input_image=input_image,
                action_horizon=action_horizon,
                proprio=proprio_for_parent,
                context=ctx,
                context_mask=cm,
                **kwargs,
            )
        finally:
            self._clear_focus()

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device)
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        if "spatial_perceiver" in payload:
            missing, unexpected = self.spatial_perceiver.load_state_dict(
                payload["spatial_perceiver"], strict=False
            )
            if missing:
                logger.warning("Seeker perceiver missing keys (new modules): %d", len(missing))
            if unexpected:
                logger.warning("Seeker perceiver unexpected keys: %d", len(unexpected))
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no `spatial_perceiver`; keeping current params.")
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
