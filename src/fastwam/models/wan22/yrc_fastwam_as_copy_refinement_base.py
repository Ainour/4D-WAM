"""Unchanged Preserve-mass training/loss with isolated refinement lifecycle."""

from __future__ import annotations

import torch

from .yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)


class FastWAMASCopyRefinementBase(FastWAMFutureASCopyGridMiddle):
    """Original GridPool, future prediction and anti-collapse loss; no new loss."""

    def training_loss(self, sample, tiled: bool = False):
        self.mot.reset_refinement()
        loss, metrics = super().training_loss(sample, tiled=tiled)
        names = list(self.mot._as_refinement_metrics)
        if names:
            values = torch.stack([self.mot._as_refinement_metrics[n] for n in names]).cpu().tolist()
            metrics = {**metrics, **dict(zip(names, values))}
        return loss, metrics

    @torch.no_grad()
    def infer_action(self, *args, **kwargs):
        self.mot.reset_refinement()
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            self.mot._as_copy_layout = None
            self.mot._as_copy_l2p = None
            self.mot._as_spatial_reads.clear()
            self.mot._attn_weights_buffer = []

    def _load_refinement_payload(self, payload, optimizer=None):
        """Exact resume only: reject legacy/cross-variant/partial checkpoints."""
        modules = {"mot": self.mot, "spatial_perceiver": self.spatial_perceiver}
        if self.proprio_encoder is not None:
            modules["proprio_encoder"] = self.proprio_encoder
        # Validate all modules before mutating any parameters.
        for name, module in modules.items():
            incoming, expected = payload.get(name), module.state_dict()
            if incoming is None or set(incoming) != set(expected) or any(
                incoming[key].shape != expected[key].shape for key in expected
            ):
                raise ValueError(f"Checkpoint must exactly match refinement {name}; legacy warm-start is not enabled")
        if not torch.equal(
            payload["mot"]["as_refinement_signature"].cpu(),
            self.mot.as_refinement_signature.cpu(),
        ):
            raise ValueError("Spatial refinement checkpoint settings mismatch")
        for name, module in modules.items():
            module.load_state_dict(payload[name], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        self.mot.reset_refinement()
        return payload

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        return self._load_refinement_payload(payload, optimizer)
