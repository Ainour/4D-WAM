"""Three isolated addressing experiments, with optional counterfactual calibration."""

from __future__ import annotations

import math
import random

import numpy as np
import torch

from .yrc_fastwam_as_copy_refinement_base import FastWAMASCopyRefinementBase
from .yrc_fastwam_video_spatial_moe import FastWAMVideoSpatialMoE
from .yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import FastWAMFutureASCopyGridMiddle
from .yrc_spatial_decision import upgrade_spatial_decision


def capture_rng() -> tuple:
    """Replay exactly the same stochastic inputs for each forced-expert pass."""
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state: tuple) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


class FastWAMSpatialDecision(FastWAMASCopyRefinementBase):
    """Keep original task losses; auxiliary labels supervise pooled routing only.

    Counterfactual action losses are batch means, not per-token ground truth.
    Each calibration call costs E extra no-grad training forwards. Teachers run
    in the same mode and replay RNG; the final main pass consumes RNG once.
    """

    decision_mode: str

    @classmethod
    def from_wan22_pretrained(
        cls, *, decision_rank: int = 16, decision_copy_init: float = 0.9,
        decision_transport_enabled: bool = True, decision_radius: int = 1,
        decision_center_probability: float = 0.95, decision_logit_bound: float = 2.0,
        decision_metrics_every: int = 20, decision_cf_every: int = 20,
        decision_cf_weight: float = 0.01, decision_cf_temperature: float = 0.1,
        decision_init_checkpoint: str | None = None, **kwargs,
    ):
        for name, value in (("metrics_every", decision_metrics_every), ("cf_every", decision_cf_every)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(decision_cf_weight) or decision_cf_weight < 0:
            raise ValueError("cf_weight must be finite and nonnegative")
        if not math.isfinite(decision_cf_temperature) or decision_cf_temperature <= 0:
            raise ValueError("cf_temperature must be finite and positive")
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        settings = dict(metrics_every=decision_metrics_every, cf_every=decision_cf_every,
                        cf_weight=decision_cf_weight, cf_temperature=decision_cf_temperature)
        upgrade_spatial_decision(
            model.mot, mode=cls.decision_mode, rank=decision_rank, copy_init=decision_copy_init,
            transport_enabled=decision_transport_enabled, radius=decision_radius,
            center_probability=decision_center_probability, logit_bound=decision_logit_bound,
            training_settings=settings)
        model._decision_calls = 0
        for name, value in settings.items():
            setattr(model, f"decision_{name}", value)
        if decision_init_checkpoint:
            model.warm_start_preserve_mass(decision_init_checkpoint)
        return model

    def warm_start_preserve_mass(self, path: str) -> None:
        FastWAMVideoSpatialMoE.warm_start_preserve_mass(self, path)
        self._decision_calls = 0
        self.mot.as_refiners[0].training_calls.zero_()

    def _load_refinement_payload(self, payload, optimizer=None):
        if self.proprio_encoder is None and "proprio_encoder" in payload:
            raise ValueError("Checkpoint has unexpected proprio_encoder")
        result = super()._load_refinement_payload(payload, optimizer)
        self._decision_calls = int(self.mot.as_refiners[0].training_calls.item())
        return result

    def _decision_base_loss(self, sample, tiled=False):
        # Bypass the legacy per-layer metric CPU conversion, not the task loss.
        self.mot.reset_refinement()
        return FastWAMFutureASCopyGridMiddle.training_loss(self, sample, tiled=tiled)

    def _counterfactual_targets(self, sample, tiled: bool) -> torch.Tensor:
        initial_rng = capture_rng()
        losses = []
        try:
            for index in range(self.mot.as_refiners[0].count):
                restore_rng(initial_rng)
                self.mot._decision_forced = index
                self.mot.decision_collect_metrics = False
                with torch.no_grad():
                    _, metrics = self._decision_base_loss(sample, tiled)
                if "loss_action" not in metrics or not math.isfinite(float(metrics["loss_action"])):
                    raise ValueError("Counterfactual routing requires finite loss_action")
                losses.append(float(metrics["loss_action"]))
        finally:
            restore_rng(initial_rng)
            self.mot._decision_forced = None
            self.mot.reset_refinement()
        return torch.tensor(losses, device=self.device, dtype=torch.float32)

    def _router_auxiliary(self, targets: torch.Tensor) -> torch.Tensor:
        # One weak batch-level preference, matched to pooled gates, not copied
        # to every head/action as a fictitious local expert label.
        routes = [self.mot.as_refiners[layer].route(features.detach()).mean((0, 1, 2))
                  for layer, features in self.mot._decision_router_inputs.items()]
        if not routes:
            raise RuntimeError("Counterfactual calibration did not capture router features")
        pooled = torch.stack(routes).mean(0)
        return -(targets.detach() * pooled.clamp_min(1e-30).log()).sum()

    def training_loss(self, sample, tiled: bool = False):
        active = self.mot.training and torch.is_grad_enabled()
        calls = self._decision_calls
        calibrate = (active and self.decision_mode == "counterfactual"
                     and self.decision_cf_weight > 0 and (calls + 1) % self.decision_cf_every == 0)
        cf_losses = self._counterfactual_targets(sample, tiled) if calibrate else None
        self.mot.decision_collect_metrics = active and (calls + 1) % self.decision_metrics_every == 0
        self.mot._decision_forced = None
        try:
            loss, metrics = self._decision_base_loss(sample, tiled)
            if cf_losses is not None:
                targets = (-cf_losses / self.decision_cf_temperature).softmax(-1)
                auxiliary = self._router_auxiliary(targets)
                loss = loss + self.decision_cf_weight * auxiliary
                values = torch.cat([auxiliary.detach().reshape(1), cf_losses, targets]).cpu().tolist()
                metrics["metric_decision_router_ce"] = values[0]
                metrics["loss_decision_router"] = values[0] * self.decision_cf_weight
                count = len(cf_losses)
                for i, name in enumerate(("native", "copy", "transport")[:count]):
                    metrics[f"metric_decision_cf_action_{name}"] = values[1 + i]
                    metrics[f"metric_decision_cf_target_{name}"] = values[1 + count + i]
            # Aggregate layers on device; at most one batch transfer for diagnostics.
            groups = {}
            for key, value in self.mot._as_refinement_metrics.items():
                groups.setdefault(key.rsplit("/layer_", 1)[0], []).append(value)
            if groups:
                values = torch.stack([torch.stack(group).mean() for group in groups.values()]).cpu().tolist()
                metrics.update(zip(groups, values))
            if active:
                self._decision_calls += 1
                self.mot.as_refiners[0].training_calls.fill_(self._decision_calls)
            return loss, metrics
        finally:
            self.mot._decision_router_inputs.clear()
            self.mot._decision_shared = None
            self.mot._decision_forced = None

    @torch.no_grad()
    def infer_action(self, *args, **kwargs):
        self.mot._decision_forced = None
        self.mot.decision_collect_metrics = False
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self.mot._decision_router_inputs.clear()
            self.mot._decision_shared = None


class FastWAMPositionDecision(FastWAMSpatialDecision):
    decision_mode = "position"


class FastWAMStrategyDecision(FastWAMSpatialDecision):
    decision_mode = "strategy"


class FastWAMCounterfactualDecision(FastWAMSpatialDecision):
    decision_mode = "counterfactual"


def create_spatial_decision(*, decision_mode: str, decision_rank: int = 16,
                            decision_copy_init: float = 0.9,
                            decision_transport_enabled: bool = True,
                            decision_radius: int = 1, decision_center_probability: float = 0.95,
                            decision_logit_bound: float = 2.0, decision_metrics_every: int = 20,
                            decision_cf_every: int = 20, decision_cf_weight: float = 0.01,
                            decision_cf_temperature: float = 0.1,
                            decision_init_checkpoint: str | None = None, **kwargs):
    """Hydra entry with explicit experiment parameters; old factories are unchanged."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    classes = {"position": "FastWAMPositionDecision", "strategy": "FastWAMStrategyDecision",
               "counterfactual": "FastWAMCounterfactualDecision"}
    if decision_mode not in classes:
        raise ValueError("Unknown spatial decision mode")
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_spatial_decision", class_name=classes[decision_mode],
        decision_rank=decision_rank, decision_copy_init=decision_copy_init,
        decision_transport_enabled=decision_transport_enabled, decision_radius=decision_radius,
        decision_center_probability=decision_center_probability, decision_logit_bound=decision_logit_bound,
        decision_metrics_every=decision_metrics_every, decision_cf_every=decision_cf_every,
        decision_cf_weight=decision_cf_weight, decision_cf_temperature=decision_cf_temperature,
        decision_init_checkpoint=decision_init_checkpoint, **kwargs)
