"""Independent Preserve-mass + attention-head MoE model and lifecycle."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastwam.utils.logging_config import get_logger
from .yrc_as_copy_head_moe import upgrade_head_moe
from .yrc_fastwam_as_copy_refinement_base import FastWAMASCopyRefinementBase

logger = get_logger(__name__)


class FastWAMASCopyHeadMoE(FastWAMASCopyRefinementBase):
    """Route existing action attention heads; retain original task losses."""

    @classmethod
    def from_wan22_pretrained(
        cls, *, as_head_shared: int = 6, as_head_top_k: int = 12,
        as_head_temperature: float = 1.0, as_head_init_std: float = 0.01,
        as_head_balance_weight: float = 0.01,
        as_head_init_checkpoint: str | None = None, **kwargs,
    ):
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        upgrade_head_moe(
            model.mot, shared_heads=as_head_shared, top_k=as_head_top_k,
            temperature=as_head_temperature, init_std=as_head_init_std,
            balance_weight=as_head_balance_weight,
        )
        model.as_head_balance_weight = float(as_head_balance_weight)
        if as_head_init_checkpoint:
            model.warm_start_preserve_mass(as_head_init_checkpoint)
        logger.info(
            "Head MoE: %d layers, %d heads, first %d shared + top-%d routed; "
            "temperature=%s, router logit init std=%s, balance loss weight=%s; "
            "dense attention computation, sparse head outputs before action O",
            model.mot.num_layers, model.mot.num_heads, as_head_shared,
            as_head_top_k, as_head_temperature, as_head_init_std, as_head_balance_weight,
        )
        return model

    def training_loss(self, sample, tiled: bool = False):
        loss, metrics = super().training_loss(sample, tiled=tiled)
        balances = self.mot._head_moe_balance
        values = list(balances.values())
        if not values and not torch.is_grad_enabled():
            # Validation may evaluate the same loss in eval/no-grad mode.
            values = [value for name, value in self.mot._as_refinement_metrics.items()
                      if "/head_route_balance/" in name]
        if not values:
            raise RuntimeError("Head MoE training produced no router losses")
        balance = torch.stack(values).mean()
        balances.clear()  # The returned loss owns the graph; no graph across steps.
        weighted = self.as_head_balance_weight * balance
        return loss + weighted, {
            **metrics, "metric_head_moe_balance_unweighted": balance.detach().item(),
            "loss_head_moe_balance": weighted.detach().item(),
        }

    def _load_head_payload(self, payload, *, warm_start: bool = False, optimizer=None):
        """Validate every component before loading; legacy optimizer is forbidden."""
        if self.proprio_encoder is None and "proprio_encoder" in payload:
            raise ValueError("Checkpoint has proprio weights but this model has no proprio encoder")
        if not warm_start:
            return self._load_refinement_payload(payload, optimizer)
        if optimizer is not None:
            raise ValueError("Preserve-mass warm-start cannot load an old optimizer")
        expected, incoming = self.mot.state_dict(), payload.get("mot")
        missing = {name for name in expected
                   if name.startswith("as_refiners.") or name == "as_refinement_signature"}
        if incoming is None or set(expected) - set(incoming) != missing or set(incoming) - set(expected):
            raise ValueError("Warm-start requires exactly the Preserve-mass mot state")
        if any(incoming[name].shape != expected[name].shape for name in incoming):
            raise ValueError("Warm-start mot tensor shape mismatch")
        modules = {"spatial_perceiver": self.spatial_perceiver}
        if self.proprio_encoder is not None:
            modules["proprio_encoder"] = self.proprio_encoder
        for name, module in modules.items():
            state, target = payload.get(name), module.state_dict()
            if state is None or set(state) != set(target) or any(
                state[key].shape != target[key].shape for key in target
            ):
                raise ValueError(f"Incompatible or missing {name} weights")
        self.mot.load_state_dict(incoming, strict=False)
        for name, module in modules.items():
            module.load_state_dict(payload[name], strict=True)
        for router in self.mot.as_refiners:
            router.reset_parameters()
        self.mot.reset_refinement()
        logger.info("Warm-start missing: %d router/signature keys only; unexpected: []", len(missing))
        logger.warning("Head MoE initialized from Preserve-mass weights; fresh optimizer/step. "
                       "Sparse routing changes the initial function.")
        return payload

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        return self._load_head_payload(payload, optimizer=optimizer)

    def warm_start_preserve_mass(self, path: str) -> None:
        """Require original run metadata because legacy weights omit layer scope."""
        path = Path(path).expanduser().resolve()
        if len(path.parents) < 3:
            raise ValueError("Warm-start expects run/checkpoints/weights/checkpoint.pt")
        config_path = path.parents[2] / "config.yaml"
        if not config_path.is_file():
            raise ValueError("Warm-start requires the original run config.yaml")
        config = OmegaConf.load(config_path).model
        if (
            str(config._target_) != "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle"
            or list(config.as_copy_middle_layers) != list(range(self.mot.num_layers))
            or float(config.as_copy_scale) != 1.0
            or str(config.get("as_copy_mode", "grid")) != "grid"
        ):
            raise ValueError("Warm-start source must be all-layer grid Preserve-mass with scale=1")
        for key, expected in {
            "as_copy_video_grid_hw": self.mot.as_copy_video_grid_hw,
            "as_copy_head_grid_hw": self.mot.as_copy_head_grid_hw,
            "as_copy_omega_grid_hw": self.mot.as_copy_omega_grid_hw,
            "as_copy_grid_output_hw": self.mot.as_copy_head_grid_hw,
        }.items():
            if tuple(config.get(key, ())) != tuple(expected):
                raise ValueError(f"Warm-start geometry mismatch: {key}")
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self._load_head_payload(payload, warm_start=True)


def create_as_copy_head_moe(
    *, as_head_shared: int = 6, as_head_top_k: int = 12,
    as_head_temperature: float = 1.0, as_head_init_std: float = 0.01,
    as_head_balance_weight: float = 0.01,
    as_head_init_checkpoint: str | None = None, **kwargs,
):
    """Standalone Hydra entry point; explicitly forward every new setting."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_head_moe", class_name="FastWAMASCopyHeadMoE",
        as_head_shared=as_head_shared, as_head_top_k=as_head_top_k,
        as_head_temperature=as_head_temperature, as_head_init_std=as_head_init_std,
        as_head_balance_weight=as_head_balance_weight,
        as_head_init_checkpoint=as_head_init_checkpoint, **kwargs,
    )
