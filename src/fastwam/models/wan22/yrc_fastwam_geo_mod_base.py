"""Shared FastWAMFutureAntiCollapse base for GeoHAT / VGDP geometry modulators."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import FastWAMFutureAntiCollapse

logger = get_logger(__name__)


class FastWAMFutureGeoModBase(FastWAMFutureAntiCollapse):
    """AntiCollapse + optional ``geo_modulator`` with train fuse + infer prefill."""

    def _video_spatial_dims(self) -> Tuple[int, int]:
        video_dim = int(
            getattr(self.video_expert, "dim", getattr(self.video_expert, "hidden_dim", 3072))
        )
        spatial_dim = int(getattr(self.spatial_expert, "hidden_dim", 2048))
        return video_dim, spatial_dim

    def _install_geo_modulator(self, module: nn.Module) -> None:
        module = module.to(device=self.device, dtype=self.torch_dtype)
        # from_wan22_pretrained may construct via this subclass first; clear any
        # non-module placeholder so add_module can register cleanly.
        existing = getattr(self, "geo_modulator", None)
        if existing is not None and not isinstance(existing, nn.Module):
            delattr(self, "geo_modulator")
        elif "geo_modulator" in self._modules:
            del self._modules["geo_modulator"]
        self.add_module("geo_modulator", module)
        n = sum(p.numel() for p in self.geo_modulator.parameters())
        logger.info(
            "%s: installed %s (%d params)",
            self.__class__.__name__,
            module.__class__.__name__,
            n,
        )

    def _fuse_geometry_streams(
        self,
        video_tokens: torch.Tensor,
        spatial_curr: torch.Tensor,
        tokens_per_frame: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mod = getattr(self, "geo_modulator", None)
        if mod is None:
            return video_tokens, spatial_curr
        return mod(video_tokens, spatial_curr, tokens_per_frame)

    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        """Apply geo modulator before video/spatial KV prefill (matches training fuse)."""
        if getattr(self, "geo_modulator", None) is None:
            return super().infer_action(*args, **kwargs)

        mot = self.mot
        orig = mot.prefill_video_spatial_cache

        def _prefill(
            video_tokens: torch.Tensor,
            video_freqs: torch.Tensor,
            video_t_mod: torch.Tensor,
            video_context_payload: Optional[dict],
            spatial_tokens: torch.Tensor,
            spatial_freqs: torch.Tensor,
            spatial_t_mod: torch.Tensor,
            video_spatial_attention_mask: torch.Tensor,
            spatial_context_payload: Optional[dict] = None,
        ):
            # Infer path: spatial = [curr | zeros_future] with equal lengths.
            sc = int(spatial_tokens.shape[1] // 2)
            ff = int(video_tokens.shape[1])  # first-frame-only video at action infer
            spatial_curr = spatial_tokens[:, :sc]
            video_tokens, spatial_curr = self._fuse_geometry_streams(
                video_tokens, spatial_curr, ff
            )
            spatial_tokens = torch.cat([spatial_curr, spatial_tokens[:, sc:]], dim=1)
            return orig(
                video_tokens=video_tokens,
                video_freqs=video_freqs,
                video_t_mod=video_t_mod,
                video_context_payload=video_context_payload,
                spatial_tokens=spatial_tokens,
                spatial_freqs=spatial_freqs,
                spatial_t_mod=spatial_t_mod,
                video_spatial_attention_mask=video_spatial_attention_mask,
                spatial_context_payload=spatial_context_payload,
            )

        mot.prefill_video_spatial_cache = _prefill  # type: ignore[method-assign]
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            mot.prefill_video_spatial_cache = orig  # type: ignore[method-assign]

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        geo = getattr(self, "geo_modulator", None)
        if geo is not None:
            payload["geo_modulator"] = geo.state_dict()
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device)
        if "mot" in payload:
            missing, unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
            if missing:
                logger.warning("%s mot missing keys: %d", self.__class__.__name__, len(missing))
            if unexpected:
                logger.warning("%s mot unexpected keys: %d", self.__class__.__name__, len(unexpected))
        else:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=False)
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        geo = getattr(self, "geo_modulator", None)
        if geo is not None and "geo_modulator" in payload:
            missing, unexpected = geo.load_state_dict(payload["geo_modulator"], strict=False)
            if missing:
                logger.warning("geo_modulator missing keys: %d", len(missing))
            if unexpected:
                logger.warning("geo_modulator unexpected keys: %d", len(unexpected))
            geo.to(device=self.device, dtype=self.torch_dtype)
        elif geo is not None:
            logger.warning("Checkpoint has no `geo_modulator`; keeping current params.")
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
