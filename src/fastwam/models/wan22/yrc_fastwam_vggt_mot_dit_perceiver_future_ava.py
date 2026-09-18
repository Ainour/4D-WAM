"""FastWAMFutureAntiCollapse + AVA soft visual gate (standalone)."""

from __future__ import annotations

from typing import Any, Optional

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import FastWAMFutureAntiCollapse
from .yrc_spatial_focus_ava import SpatialAVAResampler

logger = get_logger(__name__)


class FastWAMFutureAVA(FastWAMFutureAntiCollapse):
    """Anti-collapse future MoT with AVA soft patch reweighting on spatial stream."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focus_context: Optional[torch.Tensor] = None
        self._focus_context_mask: Optional[torch.Tensor] = None
        self._ava_recurrent: Optional[torch.Tensor] = None

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model._focus_context = None
        model._focus_context_mask = None
        model._ava_recurrent = None
        model._install_ava_perceiver()
        logger.info("FastWAMFutureAVA: installed SpatialAVAResampler")
        return model

    def _install_ava_perceiver(self) -> None:
        old = self.spatial_perceiver
        new = SpatialAVAResampler.from_base_perceiver(old).to(
            device=self.device, dtype=self.torch_dtype
        )
        self.spatial_perceiver = new

    def reset_ava_state(self) -> None:
        """Call at episode start so history does not leak across rollouts."""
        self._ava_recurrent = None

    def _clear_focus(self) -> None:
        self._focus_context = None
        self._focus_context_mask = None

    def build_inputs(self, sample, tiled: bool = False):
        out = super().build_inputs(sample, tiled=tiled)
        self._focus_context = out["context"]
        self._focus_context_mask = out["context_mask"]
        return out

    def _encode_vggt_spatial(self, vggt_images: torch.Tensor, return_attn: bool = False):
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        perc = self.spatial_perceiver
        recurrent = None
        if not self.training and self._ava_recurrent is not None:
            b = spatial_raw.shape[0]
            r = self._ava_recurrent
            if r.shape[0] == 1 and b > 1:
                r = r.expand(b, -1)
            recurrent = r

        perc_kwargs = dict(
            context=self._focus_context,
            context_mask=self._focus_context_mask,
            recurrent=recurrent,
        )
        if return_attn:
            latents, l2p = perc(spatial_raw, return_attn=True, **perc_kwargs)
            latents = latents.to(dtype=self.torch_dtype)
        else:
            latents = perc(spatial_raw, **perc_kwargs).to(dtype=self.torch_dtype)
            l2p = None

        if not self.training and isinstance(perc, SpatialAVAResampler):
            self._ava_recurrent = perc.update_recurrent_state(self._ava_recurrent, latents)

        if return_attn:
            return latents, l2p, int(spatial_raw.shape[1])
        return latents

    def training_loss(self, sample, tiled: bool = False):
        try:
            loss_total, loss_dict = super().training_loss(sample, tiled=tiled)
            perc = self.spatial_perceiver
            if hasattr(perc, "_last_ava_mean"):
                loss_dict["metric_ava_weight_mean"] = float(perc._last_ava_mean)
                loss_dict["metric_ava_weight_entropy"] = float(perc._last_ava_entropy)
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

        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
            if self.proprio_encoder is not None:
                ctx, cm = self._append_proprio_to_context(ctx, cm, proprio)
                proprio_for_parent = None
            else:
                proprio_for_parent = proprio
        else:
            proprio_for_parent = None

        self._focus_context = ctx
        self._focus_context_mask = cm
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
                logger.warning("AVA perceiver missing keys (new modules): %d", len(missing))
            if unexpected:
                logger.warning("AVA perceiver unexpected keys: %d", len(unexpected))
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no `spatial_perceiver`; keeping current params.")
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
