"""Opt-in diagnostics for residual attention/fusion mechanisms.

These helpers never change model outputs. They are activated by setting
``mot._branch_effect_capture = True`` and synchronize only in that mode.
"""

from __future__ import annotations

from typing import Any

import torch


def clear_branch_effect_records(module: Any) -> None:
    """Clear records and enable opt-in branch-effect collection."""
    module._branch_effect_records = []
    module._branch_effect_capture = True


def stop_branch_effect_capture(module: Any) -> None:
    """Disable collection without deleting the latest records."""
    module._branch_effect_capture = False


def record_branch_effect(
    module: Any,
    *,
    mechanism: str,
    layer_idx: int,
    receiver: str,
    base: torch.Tensor,
    correction: torch.Tensor,
    query_mode: str,
) -> None:
    """Record local effect size for one additive branch.

    ``base`` and ``correction`` describe the same receiver tokens immediately
    before the correction is added. The ratio is not an attention probability
    and should be interpreted together with an end-to-end counterfactual.
    """
    if not bool(getattr(module, "_branch_effect_capture", False)):
        return
    if base.shape != correction.shape:
        raise ValueError(
            "Branch-effect tensors must have identical shapes: "
            f"base={tuple(base.shape)} correction={tuple(correction.shape)}"
        )
    with torch.no_grad():
        base_f = base.detach().float()
        correction_f = correction.detach().float()
        base_rms = base_f.square().mean().sqrt()
        correction_rms = correction_f.square().mean().sqrt()
        post_rms = (base_f + correction_f).square().mean().sqrt()
        cosine = (base_f * correction_f).mean() / (
            base_rms * correction_rms
        ).clamp_min(1e-12)
        records = getattr(module, "_branch_effect_records", None)
        if records is None:
            records = []
            module._branch_effect_records = records
        records.append(
            {
                "mechanism": str(mechanism),
                "layer_idx": int(layer_idx),
                "receiver": str(receiver),
                "query_mode": str(query_mode),
                "base_rms": float(base_rms.item()),
                "correction_rms": float(correction_rms.item()),
                "correction_to_base_rms": float(
                    (correction_rms / base_rms.clamp_min(1e-12)).item()
                ),
                "post_rms": float(post_rms.item()),
                "base_correction_cosine": float(cosine.item()),
            }
        )
