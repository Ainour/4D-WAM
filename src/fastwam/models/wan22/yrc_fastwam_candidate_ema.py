"""GridPool + future anti with EMA video candidate-set supervision only."""

from __future__ import annotations

import math
from typing import Any

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_attention_candidate import (
    candidate_hinge_loss,
    candidate_support,
    ema_momentum,
    upgrade_mot_candidate_capture,
)
from .yrc_candidate_ema_teacher import CandidateEMA, capture_pre_dit_inputs
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)

logger = get_logger(__name__)


class FastWAMCandidateEMA(FastWAMFutureAntiCollapseGridPoolFutureAnti):
    """Train online video normally; stop gradients only through EMA pseudo-labels."""

    @property
    def training_trainer_class(self):
        from fastwam.yrc_candidate_ema_trainer import CandidateEMATrainer

        return CandidateEMATrainer

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        config = {
            "layers": tuple(int(x) for x in kwargs.pop("candidate_layers", (6, 7, 8, 11, 12))),
            "video_hw": tuple(int(x) for x in kwargs.pop("candidate_video_grid_hw", (12, 10))),
            "head_hw": tuple(int(x) for x in kwargs.pop("candidate_head_grid_hw", (8, 10))),
            "coverage": float(kwargs.pop("candidate_coverage", 0.8)),
            "minimum_mass": float(kwargs.pop("candidate_minimum_mass", 0.7)),
            "loss_weight": float(kwargs.pop("candidate_loss_weight", 0.01)),
            "ema_initial": float(kwargs.pop("candidate_ema_initial", 0.999)),
            "ema_final": float(kwargs.pop("candidate_ema_final", 1.0)),
        }
        if not 0 < config["coverage"] <= 1 or not 0 < config["minimum_mass"] <= 1:
            raise ValueError("Candidate coverage and minimum_mass must be in (0,1].")
        if not math.isfinite(config["loss_weight"]) or config["loss_weight"] < 0:
            raise ValueError("candidate_loss_weight must be finite and nonnegative.")
        ema_momentum(0, 1, config["ema_initial"], config["ema_final"])
        if tuple(kwargs.get("spatial_pool_output_hw", (8, 10))) != config["head_hw"]:
            raise ValueError("Candidate supervision requires GridPool/head-video grid equality.")
        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model.candidate_config = config
        model._candidate_ema = None
        model._candidate_attention_mask = None
        upgrade_mot_candidate_capture(
            model.mot, layers=config["layers"],
            video_grid_hw=config["video_hw"], head_grid_hw=config["head_hw"],
        )
        logger.info("Candidate EMA config=%s; no loss warm-up, native inference unchanged", config)
        return model

    def initialize_candidate_ema(self, total_steps: int) -> None:
        """Training-only allocation; inference never constructs the teacher."""
        if self._candidate_ema is not None:
            raise RuntimeError("EMA teacher is already initialized.")
        self._candidate_ema = CandidateEMA(
            self, total_steps, self.candidate_config["ema_initial"],
            self.candidate_config["ema_final"],
        )
        self._candidate_ema.signature = dict(self.candidate_config)

    def after_successful_optimizer_step(self) -> None:
        if self._candidate_ema is None:
            raise RuntimeError("Candidate EMA variant requires CandidateEMATrainer.")
        self._candidate_ema.update(self)

    def build_attention_mask(
        self, video_seq_len: int, spatial_curr_seq_len: int,
        spatial_future_seq_len: int, action_seq_len: int,
        video_tokens_per_frame: int, device: torch.device,
    ) -> torch.Tensor:
        mask = super().build_attention_mask(
            video_seq_len, spatial_curr_seq_len, spatial_future_seq_len,
            action_seq_len, video_tokens_per_frame, device,
        )
        self.mot.set_candidate_layout(
            video_seq_len, spatial_curr_seq_len, spatial_future_seq_len,
            action_seq_len, video_tokens_per_frame,
        )
        self._candidate_attention_mask = mask
        return mask

    def training_loss(self, sample, tiled: bool = False):
        config = self.candidate_config
        if not self.mot.training or config["loss_weight"] == 0:
            return super().training_loss(sample, tiled=tiled)
        if self._candidate_ema is None:
            raise RuntimeError("EMA teacher is not initialized; use the variant trainer.")
        self.mot.candidate_maps = {}
        self.mot.candidate_capture = "spatial"
        try:
            with capture_pre_dit_inputs(self) as captured:
                total, metrics = super().training_loss(sample, tiled=tiled)
            student_maps = dict(self.mot.candidate_maps)
            teacher_maps = self._candidate_ema.teacher(
                captured, sample, self._candidate_attention_mask,
                self.mot.candidate_layout, self.torch_dtype,
            )
            expected = set(config["layers"])
            if set(student_maps) != expected or set(teacher_maps) != expected:
                raise RuntimeError("Missing candidate maps; selected layers were not all executed.")
            auxiliary, diagnostics = [], {}
            for layer in sorted(expected):
                probabilities = student_maps[layer]
                valid = torch.ones(probabilities.shape[:2], dtype=torch.bool, device=probabilities.device)
                if sample.get("action_is_pad") is not None:
                    valid &= ~sample["action_is_pad"].to(device=valid.device, dtype=torch.bool)
                if sample.get("image_is_pad") is not None:
                    valid &= ~sample["image_is_pad"][:, :1].to(device=valid.device, dtype=torch.bool)
                support = candidate_support(teacher_maps[layer], config["coverage"])
                loss, layer_metrics = candidate_hinge_loss(
                    probabilities, support, config["minimum_mass"], valid,
                )
                auxiliary.append(loss)
                for name, value in layer_metrics.items():
                    diagnostics[f"metric_candidate_l{layer}_{name}"] = value
                teacher_p = teacher_maps[layer].float()
                entropy = -(teacher_p.clamp_min(1e-12).log() * teacher_p).sum(-1)
                diagnostics[f"metric_candidate_l{layer}_teacher_entropy"] = (
                    (entropy * valid).sum() / valid.sum().clamp_min(1)
                )
            raw_loss = torch.stack(auxiliary).mean()
            weighted = raw_loss * config["loss_weight"]  # Full weight from first batch.
            diagnostics["metric_candidate_raw_loss"] = raw_loss.detach()
            diagnostics["loss_candidate"] = weighted.detach()
            values = torch.stack(list(diagnostics.values())).detach().float().cpu().tolist()
            metrics = dict(metrics)
            metrics.update(zip(diagnostics.keys(), values))
            metrics["metric_candidate_ema_updates"] = self._candidate_ema.updates
            metrics["metric_candidate_ema_momentum"] = self._candidate_ema.last_momentum
            metrics["metric_candidate_loss_weight"] = config["loss_weight"]
            return total + weighted, metrics
        finally:
            self.mot.candidate_capture = None
            self.mot.candidate_maps = {}
            self._candidate_attention_mask = None

    def save_checkpoint(self, path, optimizer=None, step=None) -> None:
        """Export student-only deployment weights; full EMA lives in training state.

        A .pt restart is deliberately a new EMA run, just as the stock trainer's
        .pt restart does not restore optimizer/scheduler/dataloader progress.
        """
        if optimizer is not None:
            raise ValueError("Use trainer state checkpoints for exact EMA/optimizer resume.")
        payload: dict[str, Any] = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "candidate_config": dict(self.candidate_config),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        """Strict GridPool student load; .pt warm-start resets the EMA from it."""
        if optimizer is not None:
            raise ValueError("Use trainer state checkpoints for exact EMA/optimizer resume.")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("mot", "spatial_perceiver"):
            if key not in payload:
                raise ValueError(f"Candidate EMA requires a GridPool checkpoint with {key}.")
        self.mot.load_state_dict(payload["mot"], strict=True)
        self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if self._candidate_ema is not None:
            self._candidate_ema.reset_from_online(self)
            logger.warning("Weights-only warm-start: EMA reset from loaded online weights (update=0).")
        return payload


def create_candidate_ema(
    *, candidate_layers=(6, 7, 8, 11, 12),
    candidate_video_grid_hw=(12, 10), candidate_head_grid_hw=(8, 10),
    candidate_coverage: float = 0.8, candidate_minimum_mass: float = 0.7,
    candidate_loss_weight: float = 0.01, candidate_ema_initial: float = 0.999,
    candidate_ema_final: float = 1.0, **kwargs,
):
    """Isolated Hydra factory; reuse the existing pretrained construction path."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_candidate_ema", class_name="FastWAMCandidateEMA",
        candidate_layers=candidate_layers,
        candidate_video_grid_hw=candidate_video_grid_hw,
        candidate_head_grid_hw=candidate_head_grid_hw,
        candidate_coverage=candidate_coverage,
        candidate_minimum_mass=candidate_minimum_mass,
        candidate_loss_weight=candidate_loss_weight,
        candidate_ema_initial=candidate_ema_initial,
        candidate_ema_final=candidate_ema_final,
        **kwargs,
    )
