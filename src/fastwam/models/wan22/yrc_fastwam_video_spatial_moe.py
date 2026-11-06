"""Independent model factories for pixel-first and attention-expert MoE."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastwam.utils.logging_config import get_logger
from .yrc_fastwam_as_copy_refinement_base import FastWAMASCopyRefinementBase
from .yrc_video_spatial_moe import upgrade_video_spatial_moe

logger = get_logger(__name__)


class FastWAMVideoSpatialMoE(FastWAMASCopyRefinementBase):
    """Original task losses, independent experts, exact resume or explicit warm-start."""

    fusion_mode: str

    @classmethod
    def from_wan22_pretrained(cls, *, vs_moe_experts_per_modality: int = 2,
                             vs_moe_temperature: float = 1.0,
                             vs_moe_init_std: float = 0.01,
                             vs_moe_init_checkpoint: str | None = None, **kwargs):
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_video_spatial_moe(model.mot, mode=cls.fusion_mode,
                                 experts_per_modality=vs_moe_experts_per_modality,
                                 temperature=vs_moe_temperature, init_std=vs_moe_init_std)
        if vs_moe_init_checkpoint:
            model.warm_start_preserve_mass(vs_moe_init_checkpoint)
        logger.info("Video/spatial %s MoE: %d experts per modality/head; dense soft routing; "
                    "original task losses; initialization changes Preserve-mass function",
                    cls.fusion_mode, vs_moe_experts_per_modality)
        return model

    def _load_refinement_payload(self, payload, optimizer=None):
        if self.proprio_encoder is None and "proprio_encoder" in payload:
            raise ValueError("Checkpoint has unexpected proprio_encoder")
        return super()._load_refinement_payload(payload, optimizer)

    def warm_start_preserve_mass(self, path: str) -> None:
        """Validate original metadata and every component before loading weights only."""
        source = Path(path).expanduser().resolve()
        if len(source.parents) < 3 or not (source.parents[2] / "config.yaml").is_file():
            raise ValueError("Warm-start needs run/config.yaml and run/checkpoints/weights/file.pt")
        cfg = OmegaConf.load(source.parents[2] / "config.yaml").model
        if (cfg._target_ != "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle"
                or list(cfg.as_copy_middle_layers) != list(range(self.mot.num_layers))
                or float(cfg.as_copy_scale) != 1 or cfg.get("as_copy_mode", "grid") != "grid"):
            raise ValueError("Warm-start requires all-layer grid Preserve-mass with scale=1")
        for key, expected in {
            "as_copy_video_grid_hw": self.mot.as_copy_video_grid_hw,
            "as_copy_head_grid_hw": self.mot.as_copy_head_grid_hw,
            "as_copy_omega_grid_hw": self.mot.as_copy_omega_grid_hw,
            "as_copy_grid_output_hw": self.mot.as_copy_head_grid_hw,
        }.items():
            if tuple(cfg.get(key, ())) != tuple(expected):
                raise ValueError(f"Warm-start geometry mismatch: {key}")
        payload = torch.load(source, map_location=self.device, weights_only=False)
        modules = {"mot": self.mot, "spatial_perceiver": self.spatial_perceiver}
        if self.proprio_encoder is not None:
            modules["proprio_encoder"] = self.proprio_encoder
        elif "proprio_encoder" in payload:
            raise ValueError("Checkpoint has unexpected proprio_encoder")
        for name, module in modules.items():
            target, incoming = module.state_dict(), payload.get(name)
            permitted = {k for k in target if name == "mot" and
                         (k.startswith("as_refiners.") or k == "as_refinement_signature")}
            if (incoming is None or set(target) - set(incoming) != permitted
                    or set(incoming) - set(target)
                    or any(incoming[k].shape != target[k].shape for k in incoming)):
                raise ValueError(f"Incompatible Preserve-mass component: {name}")
        for name, module in modules.items():
            result = module.load_state_dict(payload[name], strict=name != "mot")
            if name == "mot":
                logger.info("MoE warm-start missing new expert/signature keys: %s; unexpected: %s",
                            result.missing_keys, result.unexpected_keys)
        for module in self.mot.as_refiners:
            module.reset_parameters()
        self.mot.reset_refinement()
        logger.warning("Preserve-mass weights loaded; experts freshly initialized; optimizer and step "
                       "are not loaded. Initial function differs from Preserve-mass.")


class FastWAMPixelVideoSpatialMoE(FastWAMVideoSpatialMoE):
    fusion_mode = "pixel"


class FastWAMAttentionVideoSpatialMoE(FastWAMVideoSpatialMoE):
    fusion_mode = "attention"


def create_pixel_video_spatial_moe(*, vs_moe_experts_per_modality: int = 2,
                                 vs_moe_temperature: float = 1.0,
                                 vs_moe_init_std: float = 0.01,
                                 vs_moe_init_checkpoint: str | None = None, **kwargs):
    """Hydra factory for aligned pixel fusion before action attention."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_video_spatial_moe", class_name="FastWAMPixelVideoSpatialMoE",
        vs_moe_experts_per_modality=vs_moe_experts_per_modality,
        vs_moe_temperature=vs_moe_temperature, vs_moe_init_std=vs_moe_init_std,
        vs_moe_init_checkpoint=vs_moe_init_checkpoint, **kwargs,
    )


def create_attention_video_spatial_moe(*, vs_moe_experts_per_modality: int = 2,
                                     vs_moe_temperature: float = 1.0,
                                     vs_moe_init_std: float = 0.01,
                                     vs_moe_init_checkpoint: str | None = None, **kwargs):
    """Hydra factory for video-guided and autonomous spatial attention experts."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_video_spatial_moe", class_name="FastWAMAttentionVideoSpatialMoE",
        vs_moe_experts_per_modality=vs_moe_experts_per_modality,
        vs_moe_temperature=vs_moe_temperature, vs_moe_init_std=vs_moe_init_std,
        vs_moe_init_checkpoint=vs_moe_init_checkpoint, **kwargs,
    )
