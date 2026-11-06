"""Numeric export of actual head gates and the pre-gate attention distributions."""

from __future__ import annotations

from typing import Any

import numpy as np


def head_moe_numeric_payload(attn_info: dict[str, Any]) -> dict[str, Any]:
    """Export all batch/head axes, even for a single-head visualization.

Gains and selection: [B,H,A,1]. Pre-gate probabilities: [B,H,A,K].
The common action-to-key image may average heads; these arrays never do.
"""
    if "head_moe_gains" not in attn_info:
        return {}
    fields = ("head_moe_gains", "head_moe_selected", "head_moe_preserve_attention")
    missing = set(fields) - set(attn_info)
    if missing:
        raise ValueError(f"Incomplete head MoE record: {sorted(missing)}")
    payload = {}
    for key in fields:
        value = attn_info[key].detach().cpu()
        payload[key] = value.numpy() if key == "head_moe_selected" else value.float().numpy()
    for key in ("head_moe_readout_rms", "head_moe_routed_rms"):
        if key in attn_info:
            payload[key] = attn_info[key].detach().float().cpu().numpy()
    payload["attention_semantics"] = np.asarray(attn_info["attention_semantics"])
    payload["note"] = np.asarray(
        "Action weights include head gains; each head row sums to its gain, "
        "not necessarily 1. head_moe_preserve_attention stores probabilities "
        "before routing. Gains and masks retain all batch/head/action axes."
    )
    return payload
