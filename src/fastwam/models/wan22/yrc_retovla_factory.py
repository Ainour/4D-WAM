"""Factory for RetoVLA FastWAM variant (keeps ``yrc_runtime`` source untouched)."""

from __future__ import annotations

from typing import Any


def create_yrc_fastwam_vggt_mot_dit_perceiver_retovla(**kwargs: Any):
    """Hydra entry: builds RetoVLA FastWAM via shared variant helper (lazy import)."""
    import torch
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant

    # Defaults mirror other perceiver factories when Hydra omits keys.
    kwargs.setdefault("tokenizer_max_len", 512)
    kwargs.setdefault("load_text_encoder", True)
    kwargs.setdefault("mot_checkpoint_mixed_attn", True)
    kwargs.setdefault("redirect_common_files", True)
    kwargs.setdefault("model_dtype", torch.bfloat16)
    kwargs.setdefault("device", "cuda")
    kwargs.setdefault("vggt_type", "auto")
    kwargs.setdefault("spatial_perceiver_num_latents", 128)
    kwargs.setdefault("spatial_perceiver_depth", 6)
    kwargs.setdefault("spatial_perceiver_heads", 8)
    kwargs.setdefault("spatial_perceiver_dim_head", 64)
    kwargs.setdefault("retovla_num_registers", 2)
    kwargs.setdefault("retovla_gate_init", 0.0)
    kwargs.setdefault("retovla_in_dim", 2048)

    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_vggt_mot_dit_perceiver_retovla",
        **kwargs,
    )
