"""GridPool + predicted-future anti-collapse with opt-in SpatialDiT init / RoPE.

Base: ``FastWAMFutureAntiCollapseGridPoolFutureAnti`` (unchanged masks, losses,
joint training, joint inference and cached action inference).  This variant
adds two independent switches that touch only the spatial expert:

* ``spatial_dit_pretrained_path``: initialize SpatialDiT from a Wan-interpolated
  backbone payload (``scripts/preprocess_spatial_dit_backbone.py``).
  ``null`` keeps the stock random initialization.
* ``spatial_rope_mode``: ``"none"`` keeps stock SpatialDiT RoPE (every token at
  position 0); ``"head_aligned"`` gives GridPool tokens the Wan 3-D RoPE of the
  corresponding head-video tokens.

Video tokens never read spatial tokens in this MoT mask, so neither switch can
change the video stream directly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)
from .yrc_spatial_expert_init_rope import (
    expected_variant_meta,
    install_head_aligned_rope,
    load_spatial_backbone,
    validate_rope_mode,
)

logger = get_logger(__name__)

VARIANT_META_KEY = "spatial_variant_meta"


class FastWAMSpatialFutureAnti(FastWAMFutureAntiCollapseGridPoolFutureAnti):
    """GridPool future-anti with configurable spatial init and spatial RoPE."""

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        spatial_dit_pretrained_path: Optional[str] = None,
        spatial_rope_mode: str = "none",
        spatial_rope_video_grid_hw: Sequence[int] = (12, 10),
        spatial_rope_future_latent_frame: int = 8,
        **kwargs,
    ) -> "FastWAMSpatialFutureAnti":
        rope_mode = validate_rope_mode(spatial_rope_mode)
        head_hw = tuple(int(v) for v in kwargs.get("spatial_pool_output_hw", (8, 10)))
        skip_pretrained = bool(kwargs.get("skip_dit_load_from_pretrain", False))

        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls

        spatial_init = "random"
        if spatial_dit_pretrained_path:
            if skip_pretrained:
                logger.info(
                    "skip_dit_load_from_pretrain=true: not loading SpatialDiT backbone %s "
                    "(weights are expected from a full checkpoint).",
                    spatial_dit_pretrained_path,
                )
            else:
                payload = load_spatial_backbone(model.spatial_expert, str(spatial_dit_pretrained_path))
                model.spatial_expert.to(device=model.device, dtype=model.torch_dtype)
                logger.info(
                    "Loaded Wan-interpolated SpatialDiT backbone from %s (stats=%s, policy=%s)",
                    spatial_dit_pretrained_path,
                    payload.get("stats"),
                    payload.get("policy"),
                )
            spatial_init = "wan_interp"

        rope_video_hw: Optional[tuple[int, int]] = None
        rope_future: Optional[int] = None
        if rope_mode == "head_aligned":
            rope_video_hw = tuple(int(v) for v in spatial_rope_video_grid_hw)
            rope_future = int(spatial_rope_future_latent_frame)
            install_head_aligned_rope(
                model.spatial_expert,
                model.video_expert,
                video_grid_hw=rope_video_hw,
                head_grid_hw=head_hw,
                future_latent_frame=rope_future,
            )

        model.spatial_variant_meta = expected_variant_meta(
            spatial_init=spatial_init,
            rope_mode=rope_mode,
            video_grid_hw=rope_video_hw,
            head_grid_hw=head_hw if rope_mode == "head_aligned" else None,
            future_latent_frame=rope_future,
        )
        logger.info("FastWAMSpatialFutureAnti: %s", model.spatial_variant_meta)
        return model

    @torch.no_grad()
    def build_attention_mask(
        self,
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Native mask; additionally verify the RoPE layout against the real video grid."""
        meta = self.spatial_variant_meta
        if meta["spatial_rope_mode"] == "head_aligned":
            grid_h, grid_w = meta["spatial_rope_video_grid_hw"]
            if int(video_tokens_per_frame) != grid_h * grid_w:
                raise ValueError(
                    f"Video tokens per frame {video_tokens_per_frame} != configured RoPE "
                    f"video grid {grid_h}x{grid_w}."
                )
            num_frames = int(video_seq_len) // int(video_tokens_per_frame)
            # Action-only prefill encodes the first frame only; there the future
            # slot is masked from action and from current spatial tokens.
            if num_frames > 1 and num_frames - 1 != meta["spatial_rope_future_latent_frame"]:
                raise ValueError(
                    f"spatial_rope_future_latent_frame="
                    f"{meta['spatial_rope_future_latent_frame']} but the video has "
                    f"{num_frames} latent frames (last index {num_frames - 1})."
                )
        return super().build_attention_mask(
            video_seq_len,
            spatial_curr_seq_len,
            spatial_future_seq_len,
            action_seq_len,
            video_tokens_per_frame,
            device,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload: Dict[str, Any] = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            VARIANT_META_KEY: dict(self.spatial_variant_meta),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        """GridPool resume/warm-start, refusing a checkpoint trained with other RoPE."""
        # mmap: read only the small metadata entry before the real (full) load.
        payload = torch.load(path, map_location="cpu", mmap=True)
        saved_meta = payload.get(VARIANT_META_KEY)
        del payload
        check_variant_meta(saved_meta, self.spatial_variant_meta, path)
        return super().load_checkpoint(path, optimizer=optimizer)


def check_variant_meta(
    saved: Optional[Dict[str, Any]], current: Dict[str, Any], path: str
) -> None:
    """Raise on RoPE mismatch; spatial init only matters before loading weights."""
    if saved is None:
        logger.warning(
            "%s has no %s (legacy GridPool checkpoint): warm-starting; loaded MoT "
            "weights replace the configured spatial initialization.",
            path,
            VARIANT_META_KEY,
        )
        return
    rope_keys = [k for k in current if k.startswith("spatial_rope_")]
    mismatched = {k: (saved.get(k), current[k]) for k in rope_keys if saved.get(k) != current[k]}
    if mismatched:
        raise ValueError(
            f"Checkpoint {path} was trained with a different spatial RoPE "
            f"(saved, current): {mismatched}"
        )
    if saved.get("spatial_init") != current.get("spatial_init"):
        logger.warning(
            "Checkpoint spatial_init=%s differs from configured %s; checkpoint weights win.",
            saved.get("spatial_init"),
            current.get("spatial_init"),
        )
