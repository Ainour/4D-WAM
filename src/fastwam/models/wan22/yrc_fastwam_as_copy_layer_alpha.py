"""Independent Preserve-mass variant with learned layer-wise interpolation."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastwam.utils.logging_config import get_logger
from .yrc_action_spatial_layer_alpha import upgrade_to_layer_alpha
from .yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)

logger = get_logger(__name__)


class FastWAMASCopyLayerAlpha(FastWAMFutureASCopyGridMiddle):
    """Keep the original Preserve-mass encoder, masks, loss and optimizer."""

    @classmethod
    def from_wan22_pretrained(
        cls, *, as_alpha_init: float = 0.9,
        as_alpha_init_checkpoint: str | None = None, **kwargs,
    ):
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_to_layer_alpha(model.mot, alpha_init=float(as_alpha_init))
        if as_alpha_init_checkpoint:
            model.warm_start_preserve_mass(as_alpha_init_checkpoint)
        logger.info(
            "Layer-alpha: %d logits, init=%s; native S mass preserved; original losses",
            model.mot.num_layers, as_alpha_init,
        )
        return model

    def training_loss(self, sample, tiled=False):
        self.mot.reset_layer_alpha()
        loss, metrics = super().training_loss(sample, tiled=tiled)
        names = list(self.mot._as_alpha_metrics)
        if names:
            values = torch.stack([self.mot._as_alpha_metrics[n] for n in names]).cpu().tolist()
            metrics = dict(metrics)
            metrics.update(zip(names, values))
        return loss, metrics

    @torch.no_grad()
    def infer_action(self, *args, **kwargs):
        self.mot.reset_layer_alpha()
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self.mot._as_copy_layout = None
            self.mot._as_copy_l2p = None
            self.mot._attn_weights_buffer = []

    def _load_payload(self, payload, *, warm_start=False, optimizer=None):
        if warm_start and optimizer is not None:
            raise ValueError("Warm-start must not load an old optimizer")
        expected = self.mot.state_dict()
        state = payload.get("mot")
        if state is None:
            raise ValueError("Checkpoint is missing mot weights")
        allowed = {"as_alpha_logits", "as_alpha_signature"} if warm_start else set()
        if set(expected) - set(state) != allowed or set(state) - set(expected):
            raise ValueError("Checkpoint must exactly match this layer-alpha model")
        if not warm_start and not torch.equal(
            state["as_alpha_signature"].cpu(), expected["as_alpha_signature"].cpu()
        ):
            raise ValueError("Layer-alpha checkpoint signature mismatch")
        for name, value in state.items():
            if value.shape != expected[name].shape:
                raise ValueError(f"Checkpoint tensor shape mismatch: {name}")
        modules = {"spatial_perceiver": self.spatial_perceiver}
        if self.proprio_encoder is not None:
            modules["proprio_encoder"] = self.proprio_encoder
        for name, module in modules.items():
            incoming, target = payload.get(name), module.state_dict()
            if incoming is None or set(incoming) != set(target) or any(
                incoming[key].shape != target[key].shape for key in target
            ):
                raise ValueError(f"Incompatible or missing {name} weights")
        self.mot.load_state_dict(state, strict=not warm_start)
        for name, module in modules.items():
            module.load_state_dict(payload[name], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        self.mot.reset_layer_alpha()
        return payload

    def load_checkpoint(self, path, optimizer=None):
        """Exact variant loads only; legacy initialization has a separate API."""
        payload = torch.load(path, map_location=self.device, weights_only=False)
        return self._load_payload(payload, optimizer=optimizer)

    def warm_start_preserve_mass(self, path):
        """Load weights only from a verified all-layer Preserve-mass run."""
        path = Path(path)
        config_path = path.parents[2] / "config.yaml"
        if not config_path.is_file():
            raise ValueError("Warm-start requires the original run config.yaml")
        model = OmegaConf.load(config_path).model
        if (
            str(model._target_) != "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle"
            or list(model.as_copy_middle_layers) != list(range(self.mot.num_layers))
            or float(model.as_copy_scale) != 1.0
        ):
            raise ValueError("Warm-start source must be all-layer Preserve-mass, alpha=1")
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self._load_payload(payload, warm_start=True)
        logger.info("Warm-start missing keys: as_alpha_logits, as_alpha_signature; unexpected keys: []")
        logger.warning("Preserve-mass weight initialization only: new alpha, fresh optimizer/step")


def create_as_copy_layer_alpha(**kwargs):
    """Standalone Hydra factory; leave the existing runtime registry intact."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_layer_alpha",
        class_name="FastWAMASCopyLayerAlpha", **kwargs,
    )
