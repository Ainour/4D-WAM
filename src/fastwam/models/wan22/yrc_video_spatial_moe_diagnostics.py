"""Preserve complete expert/router arrays and precise attribution semantics."""

import numpy as np
import torch


def video_spatial_moe_payload(info: dict) -> dict:
    """Numeric dumps retain batch/head/expert axes instead of only averages."""
    payload = {}
    for name, value in info.items():
        if name.startswith("vs_moe_"):
            payload[name] = (value.detach().float().cpu().numpy()
                             if torch.is_tensor(value) else np.asarray(value))
    payload["attention_semantics"] = np.asarray(info["attention_semantics"])
    payload["note"] = np.asarray(
        "Pixel MoE weights are source coefficients on expert-projected values; "
        "they are not attention over original V. Attention MoE weights read original "
        "spatial V. vs_moe_expert_reads stores actual gated contributions before O; "
        "vs_moe_native_action_attention stores original joint probabilities."
    )
    return payload
