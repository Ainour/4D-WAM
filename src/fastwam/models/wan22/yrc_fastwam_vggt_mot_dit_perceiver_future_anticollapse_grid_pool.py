"""Future anti-collapse with fixed 2-D pooling instead of learned Perceiver latents.

This isolated variant changes only the spatial resampler:

    raw Omega [B, 24*32, D] -> adaptive average pool -> [B, 8*10, D]

The original future prediction losses, anti-collapse losses, MoT masks, joint
training path, and cached action-inference path are inherited unchanged from
``FastWAMFutureAntiCollapse``.
"""

from __future__ import annotations

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_complementary_omega import SpatialGridPoolResampler
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)

logger = get_logger(__name__)


def _grid_hw(value, *, name: str) -> tuple[int, int]:
    grid_hw = tuple(int(v) for v in value)
    if len(grid_hw) != 2 or min(grid_hw) <= 0:
        raise ValueError(f"{name} must contain two positive integers, got {value!r}.")
    return grid_hw


class FastWAMFutureAntiCollapseGridPool(FastWAMFutureAntiCollapse):
    """Original future-anti model with geometry-preserving spatial pooling."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        input_hw = _grid_hw(
            kwargs.pop("spatial_pool_input_hw", (24, 32)),
            name="spatial_pool_input_hw",
        )
        output_hw = _grid_hw(
            kwargs.pop("spatial_pool_output_hw", (8, 10)),
            name="spatial_pool_output_hw",
        )
        use_norm = bool(kwargs.pop("spatial_pool_use_norm", True))
        if any(output > input_ for output, input_ in zip(output_hw, input_hw)):
            raise ValueError(
                "spatial_pool_output_hw must not upsample spatial_pool_input_hw; "
                f"got input={input_hw}, output={output_hw}."
            )
        if kwargs.get("spatial_perceiver_pretrained_path"):
            raise ValueError(
                "GridPool replaces the learned Perceiver and cannot consume "
                "spatial_perceiver_pretrained_path. Use a full GridPool checkpoint "
                "for exact resume, or a future-anti checkpoint for MoT warm-start."
            )

        # The parent briefly constructs its standard resampler. Matching its
        # temporary latent count to the pooled token count avoids needless size.
        kwargs["spatial_perceiver_num_latents"] = output_hw[0] * output_hw[1]
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls

        feature_dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
        model.spatial_perceiver = SpatialGridPoolResampler(
            dim=feature_dim,
            input_grid_hw=input_hw,
            output_grid_hw=output_hw,
            use_norm=use_norm,
        ).to(device=model.device, dtype=model.torch_dtype)
        model.spatial_pool_input_hw = input_hw
        model.spatial_pool_output_hw = output_hw
        model.spatial_pool_use_norm = use_norm
        logger.info(
            "FastWAMFutureAntiCollapseGridPool: raw Omega %sx%s -> %sx%s "
            "(%d tokens), norm=%s; MoT/masks/losses unchanged",
            *input_hw,
            *output_hw,
            output_hw[0] * output_hw[1],
            use_norm,
        )
        return model

    def load_checkpoint(self, path, optimizer=None):
        """Resume GridPool exactly or warm-start MoT from legacy future-anti."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        missing, unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
        if missing:
            logger.warning("GridPool MoT checkpoint missing keys: %d", len(missing))
        if unexpected:
            logger.warning("GridPool MoT checkpoint unexpected keys: %d", len(unexpected))

        state = payload.get("spatial_perceiver")
        pool_state_compatible = state is not None
        if state is not None:
            expected = self.spatial_perceiver.state_dict()
            pool_state_compatible = set(state) == set(expected) and all(
                tuple(state[key].shape) == tuple(expected[key].shape)
                for key in expected
            )
            if pool_state_compatible:
                self.spatial_perceiver.load_state_dict(state, strict=True)
                self.spatial_perceiver.to(
                    device=self.device, dtype=self.torch_dtype
                )
            else:
                logger.warning(
                    "Ignoring incompatible learned-Perceiver weights; GridPool "
                    "uses fixed 2-D pooling with only optional LayerNorm parameters."
                )
        else:
            logger.warning(
                "Checkpoint has no spatial resampler state; keeping initialized GridPool."
            )

        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(
                payload["proprio_encoder"], strict=True
            )
            self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)

        if optimizer is not None and "optimizer" in payload:
            if pool_state_compatible:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning(
                    "Skipping legacy optimizer state because the spatial resampler "
                    "changed from learned Perceiver to GridPool."
                )
        return payload
