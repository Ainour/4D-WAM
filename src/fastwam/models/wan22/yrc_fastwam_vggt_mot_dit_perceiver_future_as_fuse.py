"""v4: Fuse spatial onto first-frame video tokens; disable free A→S."""

from __future__ import annotations

from typing import Any, Optional

import torch

from .yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout


class FastWAMFutureASFuse(FastWAMFutureASBridgeBaseLayout):
    as_mode = "fuse"

    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        """Fuse spatial_curr into first-frame video tokens before KV prefill."""
        self._as_l2p = None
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
            layout = getattr(mot, "_as_layout", None)
            if layout is not None and hasattr(self, "spatial_to_video"):
                sc = int(layout["Sc"])
                ff = int(layout["Ff"])
                spatial_curr = spatial_tokens[:, :sc]
                video_tokens = self._fuse_spatial_into_video_tokens(
                    video_tokens, spatial_curr, ff
                )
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
