"""Direct raw-Omega readout with an auxiliary, uncompressed future stream.

Action keeps the original Direct video/action mask and head-video routing mass.
The added SpatialDiT predicts all last-frame Omega patches, but neither video
nor action can read its current/future tokens. Future losses reach the shared
video expert through future->video attention; they do not directly supervise
the detached video routing probabilities or the raw-value readout projection.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator, Sequence
from typing import Any

import torch

from fastwam.utils.logging_config import get_logger
from .yrc_fastwam_vggt_mot_dit_raw_omega_future import FastWAMRawOmegaFuture
from .yrc_video_guided_raw_omega import upgrade_mot_to_video_guided_raw_omega

logger = get_logger(__name__)


class FastWAMVideoGuidedRawOmegaDirectFutureAnti(FastWAMRawOmegaFuture):
    """Add raw future flow/anti losses without enabling native action->spatial."""

    SPATIAL_TOKENIZER_KIND = "video_guided_raw_omega_direct_future_anti"

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        vgro_omega_dim: int = 2048,
        vgro_omega_grid_hw: Sequence[int] = (24, 32),
        vgro_video_grid_hw: Sequence[int] = (12, 10),
        vgro_head_grid_hw: Sequence[int] = (8, 10),
        vgro_layers: Sequence[int] = (6, 7, 8, 11, 12),
        vgro_detach_video_attention: bool = True,
        vgro_detach_routing_mass: bool = True,
        vgro_gate_init: float = 0.0,
        **kwargs: Any,
    ) -> "FastWAMVideoGuidedRawOmegaDirectFutureAnti":
        raw_hw = tuple(int(v) for v in vgro_omega_grid_hw)
        tokenizer_hw = tuple(kwargs.get("spatial_raw_input_hw", (24, 32)))
        if raw_hw != tokenizer_hw:
            raise ValueError("vgro_omega_grid_hw must equal spatial_raw_input_hw.")
        if kwargs.get("spatial_raw_use_norm", False):
            raise ValueError("Direct future uses unchanged raw Omega targets: set spatial_raw_use_norm=false.")
        kwargs["spatial_raw_use_norm"] = False
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        if int(vgro_omega_dim) != model.spatial_perceiver.dim:
            raise ValueError("vgro_omega_dim must match the raw spatial feature dimension.")
        upgrade_mot_to_video_guided_raw_omega(
            model.mot,
            omega_dim=int(vgro_omega_dim),
            omega_grid_hw=raw_hw,
            video_grid_hw=tuple(vgro_video_grid_hw),
            head_grid_hw=tuple(vgro_head_grid_hw),
            active_layers=tuple(vgro_layers),
            preserve_spatial_mass=False,
            detach_video_attention=vgro_detach_video_attention,
            detach_routing_mass=vgro_detach_routing_mass,
            gate_init=float(vgro_gate_init),
            device=model.device,
            dtype=model.torch_dtype,
        )
        model._vgro_capture_depth = 0
        model._vgro_capture_current = False
        logger.info(
            "Direct + raw future: %d current / %d future patches; A->S disabled; "
            "head-video mass; future anti weights=(%s,%s).",
            model.spatial_perceiver.num_latents,
            model.spatial_perceiver.num_latents,
            model.loss_lambda_spatial_future_diversity,
            model.loss_lambda_spatial_future_variance,
        )
        return model

    @contextmanager
    def _raw_observation(self) -> Iterator[None]:
        """Capture current once; never replace it with the future training target."""
        if self._vgro_capture_depth == 0:
            self.mot.clear_raw_omega()
            self._vgro_capture_current = True
        self._vgro_capture_depth += 1
        try:
            yield
        finally:
            self._vgro_capture_depth -= 1
            if self._vgro_capture_depth == 0:
                self._vgro_capture_current = False
                self.mot.clear_raw_omega()

    @torch.no_grad()
    def _encode_vggt_spatial(
        self, vggt_images: torch.Tensor, return_attn: bool = False
    ) -> Any:
        """Freeze Omega and preserve every patch, including optional identity L2P."""
        aggregated, patch_start = self.vggt.aggregator(vggt_images)
        raw = aggregated[-1][:, 0, patch_start:, :].detach()
        if self._vgro_capture_current:
            self.mot.set_raw_omega(raw)
            self._vgro_capture_current = False
        if return_attn:
            tokens, identity = self.spatial_perceiver(raw, return_attn=True)
            return tokens.to(self.torch_dtype), identity, raw.shape[1]
        return self.spatial_perceiver(raw).to(self.torch_dtype)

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
        """Future reads current/video; action reads only first-frame video/self."""
        expected = self.spatial_perceiver.num_latents
        if spatial_curr_seq_len != expected or spatial_future_seq_len != expected:
            raise ValueError(f"Expected {expected} raw patches in each spatial stream.")
        mask = super().build_attention_mask(
            video_seq_len, spatial_curr_seq_len, spatial_future_seq_len,
            action_seq_len, video_tokens_per_frame, device,
        )
        layout = self._compute_sequence_layout(
            video_seq_len, spatial_curr_seq_len, spatial_future_seq_len, action_seq_len
        )
        mask[layout.action, layout.spatial] = False
        return mask

    def training_loss(self, sample: dict, tiled: bool = False) -> tuple:
        images = sample.get("vggt_image_is_pad")
        if images is None or images.ndim != 5 or images.shape[1] < 2:
            raise ValueError("Future training requires current and last-frame VGGT images [B,S>=2,3,H,W].")
        with self._raw_observation():
            total, metrics = super().training_loss(sample, tiled=tiled)
            return total, {**metrics, **self.mot._vgro_last_metrics}

    @torch.no_grad()
    def infer_action(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Use the inherited spatial/video prefill with the Direct action mask."""
        with self._raw_observation():
            return super().infer_action(*args, **kwargs)

    @torch.no_grad()
    def infer_joint(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Joint denoising additionally returns the uncompressed spatial_future."""
        with self._raw_observation():
            return super().infer_joint(*args, **kwargs)

    def _spatial_tokenizer_metadata(self) -> dict[str, Any]:
        metadata = super()._spatial_tokenizer_metadata()
        readout = self.mot.video_guided_raw_omega
        metadata.update(
            video_grid_hw=tuple(self.mot.vgro_video_grid_hw),
            head_grid_hw=tuple(readout.head_grid_hw),
            active_layers=tuple(sorted(readout.active_layers)),
            raw_use_norm=False,
            action_reads_spatial=False,
            detach_video_attention=self.mot.vgro_detach_video_attention,
            detach_routing_mass=self.mot.vgro_detach_routing_mass,
        )
        return metadata

    def load_checkpoint(self, path: str, optimizer: Any = None) -> dict[str, Any]:
        """Strict same-variant restore, or Direct weights with new spatial expert."""
        payload = torch.load(path, map_location=self.device)
        state = payload["mot"]
        saved_meta = payload.get("spatial_tokenizer")
        exact = saved_meta is not None
        if exact:
            if saved_meta != self._spatial_tokenizer_metadata():
                raise ValueError("Checkpoint is not the same Direct-future layout/variant.")
            self.mot.load_state_dict(state, strict=True)
            self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=True)
        else:
            expected = self.mot.state_dict()
            expected_direct = {k for k in expected if not k.startswith("mixtures.spatial.")}
            if set(state) != expected_direct:
                raise ValueError(
                    "Warm-start requires an exact original Direct checkpoint; "
                    f"missing={sorted(expected_direct - set(state))}, "
                    f"unexpected={sorted(set(state) - expected_direct)}"
                )
            missing, unexpected = self.mot.load_state_dict(state, strict=False)
            logger.warning(
                "Direct warm-start: initialized %d spatial tensors (%s); unexpected=%s. "
                "Keeping head-video raw readout; optimizer state is not restored.",
                len(missing), sorted(missing), unexpected,
            )
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload and exact:
            optimizer.load_state_dict(payload["optimizer"])
        return payload


def create_video_guided_raw_omega_direct_future_anti(**kwargs: Any) -> Any:
    """Standalone Hydra factory; historical factories retain their defaults."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_video_guided_raw_omega_direct_future_anti",
        class_name="FastWAMVideoGuidedRawOmegaDirectFutureAnti",
        **kwargs,
    )
