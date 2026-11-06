"""Shared model plumbing for isolated Action->Spatial copy experiments."""

from __future__ import annotations

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_action_spatial_attn_copy import upgrade_mot_to_action_spatial_copy
from .yrc_complementary_omega import SpatialGridPoolResampler
from .yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout

logger = get_logger(__name__)


class FastWAMFutureASCopyBase(FastWAMFutureASBridgeBaseLayout):
    """Copy real A->head-video weights onto one of two spatial representations."""

    as_copy_mode: str = "perceiver"

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        copy_mode = str(kwargs.pop("as_copy_mode", cls.as_copy_mode))
        video_grid_hw = tuple(kwargs.pop("as_copy_video_grid_hw", (12, 10)))
        head_grid_hw = tuple(kwargs.pop("as_copy_head_grid_hw", (8, 10)))
        omega_grid_hw = tuple(kwargs.pop("as_copy_omega_grid_hw", (24, 32)))
        grid_output_hw = tuple(kwargs.pop("as_copy_grid_output_hw", (8, 10)))
        copy_scale = float(kwargs.pop("as_copy_scale", 1.0))
        if copy_mode not in {"perceiver", "grid"}:
            raise ValueError(f"as_copy_mode must be perceiver or grid, got {copy_mode!r}")
        if copy_mode == "grid" and kwargs.get("spatial_perceiver_pretrained_path"):
            raise ValueError(
                "Grid-copy uses fixed Omega pooling and cannot load a Perceiver checkpoint."
            )

        # Reuse the mature AS train/infer hooks solely for L2P capture and for
        # masking native A->S.  The legacy route class is immediately replaced
        # on this model instance, so existing AS variants are not modified.
        kwargs["as_mode"] = "route"
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model.as_copy_mode = copy_mode
        model.as_copy_video_grid_hw = tuple(int(v) for v in video_grid_hw)
        model.as_copy_head_grid_hw = tuple(int(v) for v in head_grid_hw)
        model.as_copy_omega_grid_hw = tuple(int(v) for v in omega_grid_hw)
        model.as_copy_grid_output_hw = tuple(int(v) for v in grid_output_hw)
        model.as_copy_scale = copy_scale

        if copy_mode == "grid":
            dim = int(getattr(model.spatial_expert, "hidden_dim", 2048))
            model.spatial_perceiver = SpatialGridPoolResampler(
                dim=dim,
                input_grid_hw=model.as_copy_omega_grid_hw,
                output_grid_hw=model.as_copy_grid_output_hw,
            ).to(device=model.device, dtype=model.torch_dtype)
            if model.as_copy_grid_output_hw != model.as_copy_head_grid_hw:
                raise ValueError(
                    "Direct grid-copy requires grid output and head grid to match, got "
                    f"{model.as_copy_grid_output_hw} vs {model.as_copy_head_grid_hw}."
                )

        upgrade_mot_to_action_spatial_copy(
            model.mot,
            mode=copy_mode,
            video_grid_hw=model.as_copy_video_grid_hw,
            head_grid_hw=model.as_copy_head_grid_hw,
            omega_grid_hw=model.as_copy_omega_grid_hw,
            copy_scale=copy_scale,
        )
        logger.info(
            "%s: copy mode=%s, video=%s, head=%s, omega=%s, grid_out=%s",
            cls.__name__,
            copy_mode,
            model.as_copy_video_grid_hw,
            model.as_copy_head_grid_hw,
            model.as_copy_omega_grid_hw,
            model.as_copy_grid_output_hw,
        )
        return model

    def build_attention_mask(
        self,
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = super().build_attention_mask(
            video_seq_len=video_seq_len,
            spatial_curr_seq_len=spatial_curr_seq_len,
            spatial_future_seq_len=spatial_future_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        self.mot.set_as_copy_layout(
            video_len=video_seq_len,
            spatial_curr_len=spatial_curr_seq_len,
            spatial_future_len=spatial_future_seq_len,
            action_len=action_seq_len,
            first_frame_len=video_tokens_per_frame,
            latent_to_patch=self._as_l2p if self.as_copy_mode == "perceiver" else None,
        )
        return mask

    def infer_action(self, *args, **kwargs):
        # L2P is image-dependent and must never leak across replans or episodes.
        self._as_l2p = None
        return super().infer_action(*args, **kwargs)

    def training_loss(self, sample, tiled: bool = False):
        loss, metrics = super().training_loss(sample, tiled=tiled)
        copy_metrics = getattr(self.mot, "_as_copy_last_metrics", None)
        if copy_metrics:
            metrics = dict(metrics)
            metrics.update(copy_metrics)
        return loss, metrics

    def load_checkpoint(self, path, optimizer=None):
        if self.as_copy_mode != "grid":
            return super().load_checkpoint(path, optimizer=optimizer)

        payload = torch.load(path, map_location=self.device)
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        missing, unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
        if missing:
            logger.warning("%s mot missing keys: %d", self.__class__.__name__, len(missing))
        if unexpected:
            logger.warning("%s mot unexpected keys: %d", self.__class__.__name__, len(unexpected))

        state = payload.get("spatial_perceiver")
        spatial_compatible = state is None
        if state is not None:
            expected = self.spatial_perceiver.state_dict()
            spatial_compatible = set(state) == set(expected) and all(
                tuple(state[key].shape) == tuple(expected[key].shape) for key in expected
            )
            if spatial_compatible:
                self.spatial_perceiver.load_state_dict(state, strict=True)
            else:
                logger.warning(
                    "Ignoring incompatible legacy Perceiver weights; grid-copy uses fixed pooling."
                )
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload and spatial_compatible:
            optimizer.load_state_dict(payload["optimizer"])
        elif optimizer is not None and "optimizer" in payload:
            logger.warning(
                "Skipping legacy optimizer state because grid-copy replaced the spatial encoder."
            )
        return payload
