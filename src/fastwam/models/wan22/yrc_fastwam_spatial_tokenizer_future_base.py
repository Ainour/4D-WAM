"""Shared lifecycle for isolated raw/Conv spatial-future tokenizers."""

from __future__ import annotations

from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)

logger = get_logger(__name__)


class FastWAMSpatialTokenizerFutureBase(
    FastWAMFutureAntiCollapseGridPoolFutureAnti
):
    """Checkpoint-safe base for variants replacing only the spatial tokenizer."""

    SPATIAL_TOKENIZER_KIND = ""

    def _spatial_tokenizer_metadata(self) -> dict[str, Any]:
        tokenizer = self.spatial_perceiver
        return {
            "kind": self.SPATIAL_TOKENIZER_KIND,
            "input_grid_hw": tuple(tokenizer.input_grid_hw),
            "num_tokens": int(tokenizer.num_latents),
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            # Keep the historical key so trainer/inspection tooling continues
            # to work, while metadata identifies the actual tokenizer type.
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "spatial_tokenizer": self._spatial_tokenizer_metadata(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        """Resume the same tokenizer exactly or warm-start legacy MoT weights."""
        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        missing, unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
        if missing:
            logger.warning("Spatial-tokenizer MoT checkpoint missing keys: %d", len(missing))
        if unexpected:
            logger.warning(
                "Spatial-tokenizer MoT checkpoint unexpected keys: %d", len(unexpected)
            )

        metadata = payload.get("spatial_tokenizer")
        exact_variant = bool(
            metadata
            and metadata.get("kind") == self.SPATIAL_TOKENIZER_KIND
            and tuple(metadata.get("input_grid_hw", ()))
            == tuple(self.spatial_perceiver.input_grid_hw)
            and int(metadata.get("num_tokens", -1))
            == int(self.spatial_perceiver.num_latents)
        )
        state = payload.get("spatial_perceiver")
        state_compatible = state is not None
        if state_compatible:
            expected = self.spatial_perceiver.state_dict()
            state_compatible = set(state) == set(expected) and all(
                tuple(state[key].shape) == tuple(expected[key].shape)
                for key in expected
            )
        if exact_variant and state_compatible:
            self.spatial_perceiver.load_state_dict(state, strict=True)
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning(
                "Checkpoint spatial tokenizer is not an exact %s match; keeping "
                "the initialized tokenizer and using the checkpoint as a MoT warm-start.",
                self.SPATIAL_TOKENIZER_KIND,
            )

        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(
                payload["proprio_encoder"], strict=True
            )
            self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)

        if optimizer is not None and "optimizer" in payload:
            if exact_variant and state_compatible:
                optimizer.load_state_dict(payload["optimizer"])
            else:
                logger.warning(
                    "Skipping optimizer state because the spatial tokenizer is "
                    "not an exact variant match."
                )
        return payload
