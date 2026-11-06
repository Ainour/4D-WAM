"""Dynamic alpha on learned Perceiver latents, preserving native spatial mass."""

from __future__ import annotations

import json

import torch

from .yrc_action_spatial_attn_copy import copy_head_attention_to_spatial
from .yrc_action_spatial_dynamic_alpha import MoTActionSpatialDynamicAlpha
from .yrc_fastwam_as_copy_dynamic_alpha import FastWAMASCopyDynamicAlpha


class MoTActionSpatialDynamicAlphaPerceiver(MoTActionSpatialDynamicAlpha):
    """Transport head guidance through current-frame L2P before alpha blending."""

    def _copy_dynamic_head(
        self, attention: torch.Tensor, spatial_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return copy_head_attention_to_spatial(
            attention, mode="perceiver", spatial_len=spatial_len,
            video_grid_hw=self.as_copy_video_grid_hw,
            head_grid_hw=self.as_copy_head_grid_hw,
            omega_grid_hw=self.as_copy_omega_grid_hw,
            latent_to_patch=self._as_copy_l2p,
        )


def use_perceiver_transport(mot: MoTActionSpatialDynamicAlpha) -> None:
    """Specialize one dynamic-alpha instance and isolate its checkpoint signature."""
    if type(mot) is not MoTActionSpatialDynamicAlpha:
        raise TypeError("Perceiver transport requires an unmodified dynamic-alpha MoT")
    signature = json.loads(bytes(mot.as_alpha_signature.cpu().tolist()))
    signature["mode"] = "dynamic_alpha_perceiver_full_features"
    signature["transport"] = "head_2d_column_normalized_l2p"
    mot.as_alpha_signature = torch.tensor(
        list(json.dumps(signature, sort_keys=True).encode()),
        dtype=torch.uint8, device=mot.as_alpha_signature.device,
    )
    mot.__class__ = MoTActionSpatialDynamicAlphaPerceiver
    mot.as_copy_mode = "perceiver"
    mot.reset_layer_alpha()


class FastWAMASCopyDynamicAlphaPerceiver(FastWAMASCopyDynamicAlpha):
    """Keep dynamic-alpha losses/lifecycle, replacing only spatial tokenization."""

    as_copy_mode = "perceiver"

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        if kwargs.pop("as_copy_mode", "perceiver") != "perceiver":
            raise ValueError("This variant requires as_copy_mode=perceiver")
        # The shared builder retains the learned Perceiver when explicitly selected.
        model = super().from_wan22_pretrained(as_copy_mode="perceiver", **kwargs)
        use_perceiver_transport(model.mot)
        return model

    def _encode_vggt_spatial(
        self, vggt_images: torch.Tensor, return_attn: bool = False,
    ):
        # Native A->S stays enabled (as_mode=none), so explicitly request L2P.
        # The bridge captures the first/current encode only, never the future GT.
        latents, l2p, n_patches = super()._encode_vggt_spatial(
            vggt_images, return_attn=True,
        )
        return (latents, l2p, n_patches) if return_attn else latents

    @torch.no_grad()
    def infer_action(self, *args, **kwargs):
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self._as_l2p = None


def create_as_copy_dynamic_alpha_perceiver(**kwargs):
    """Independent train/evaluation Hydra factory."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_dynamic_alpha_perceiver",
        class_name="FastWAMASCopyDynamicAlphaPerceiver", **kwargs,
    )
