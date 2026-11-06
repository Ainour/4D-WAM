"""Build a Wan2.2-initialized SpatialDiT backbone payload.

Same recipe as ``scripts/preprocess_action_dit_backbone.py`` (sequential 1-D
linear interpolation, alpha = sqrt(d_src/d_dst) on last-dim resize).  SpatialDiT
feeds ``t_mod = 0`` to every block, so Wan's timestep-0 modulation is folded into
``blocks.*.modulation`` first (see ``yrc_spatial_expert_init_rope``).

Example:
    python scripts/preprocess_spatial_dit_backbone.py \
      --model-config configs/model/fastwam_yrc_mot_dit_perceiver_future.yaml \
      --output checkpoints/SpatialDiT_linear_interp_Wan22_alphascale_2048hdim_t0mod.pt \
      --device cuda --dtype bfloat16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from fastwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components
from fastwam.models.wan22.yrc_spatial_dit import SpatialDiT
from fastwam.models.wan22.yrc_spatial_expert_init_rope import (
    SPATIAL_BACKBONE_PAYLOAD_KIND,
    build_spatial_backbone_state,
    spatial_expert_meta,
    wan_timestep_modulation,
)

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _parse_bool(value: str) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _is_interpolation(value: Any) -> bool:
    return isinstance(value, str) and "${" in value


def _load_configs(path: Path) -> tuple[dict, dict, Any]:
    cfg = OmegaConf.load(str(path))
    if "video_dit_config" not in cfg or "spatial_dit_config" not in cfg:
        raise ValueError(f"{path} must define video_dit_config and spatial_dit_config")
    video_cfg = OmegaConf.to_container(cfg.video_dit_config, resolve=False)
    spatial_cfg = OmegaConf.to_container(cfg.spatial_dit_config, resolve=False)
    # Training-only interpolations that cannot resolve outside Hydra.
    if _is_interpolation(video_cfg.get("use_gradient_checkpointing")):
        video_cfg["use_gradient_checkpointing"] = False
    if _is_interpolation(video_cfg.get("action_dim")):
        if video_cfg.get("action_conditioned", False):
            raise ValueError("video_dit_config.action_dim must be explicit for action-conditioned DiT")
        video_cfg["action_dim"] = 7  # unused: action_conditioned is false
    for key, value in spatial_cfg.items():
        if _is_interpolation(value):
            raise ValueError(f"spatial_dit_config.{key} is unresolved: {value}")
    return video_cfg, spatial_cfg, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=sorted(_DTYPES))
    parser.add_argument("--apply-alpha-scaling", default="true")
    parser.add_argument(
        "--fold-timestep",
        type=float,
        default=0.0,
        help="Wan timestep whose modulation is folded into block.modulation (default 0 = clean frame).",
    )
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing payload: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch_dtype = _DTYPES[args.dtype]
    apply_alpha = _parse_bool(args.apply_alpha_scaling)

    video_cfg, spatial_cfg, cfg = _load_configs(Path(args.model_config))
    components = load_wan22_ti2v_5b_components(
        device=args.device,
        torch_dtype=torch_dtype,
        model_id=cfg.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"),
        tokenizer_model_id=cfg.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"),
        redirect_common_files=_parse_bool(cfg.get("redirect_common_files", False)),
        dit_config=video_cfg,
    )
    video_expert = components.dit
    spatial_expert = SpatialDiT(
        hidden_dim=int(spatial_cfg["hidden_dim"]),
        ffn_dim=int(spatial_cfg["ffn_dim"]),
        eps=float(spatial_cfg["eps"]),
        num_heads=int(spatial_cfg["num_heads"]),
        attn_head_dim=int(spatial_cfg["attn_head_dim"]),
        num_layers=int(spatial_cfg["num_layers"]),
        text_dim=int(video_cfg["text_dim"]),
    )
    if int(spatial_expert.num_heads) != int(video_expert.num_heads):
        raise ValueError("SpatialDiT num_heads must match the video expert")
    if int(spatial_expert.attn_head_dim) != int(video_expert.attn_head_dim):
        raise ValueError("SpatialDiT attn_head_dim must match the video expert")
    if len(spatial_expert.blocks) != len(video_expert.blocks):
        raise ValueError("SpatialDiT num_layers must match the video expert")

    wan_t_mod = wan_timestep_modulation(video_expert, timestep=args.fold_timestep)
    state, stats = build_spatial_backbone_state(
        video_expert.state_dict(),
        spatial_expert.to(torch_dtype).state_dict(),
        wan_t_mod.cpu(),
        apply_alpha_scaling=apply_alpha,
    )
    payload = {
        "kind": SPATIAL_BACKBONE_PAYLOAD_KIND,
        "state_dict": state,
        "meta": spatial_expert_meta(spatial_expert),
        "stats": stats,
        "policy": {
            "interpolation": "sequential_1d_linear_align_corners_true",
            "alpha_scaling": apply_alpha,
            "folded_wan_timestep": float(args.fold_timestep),
            "source_hidden_dim": int(video_expert.hidden_dim),
        },
    }
    torch.save(payload, str(output))
    print(f"[INFO] Saved SpatialDiT backbone payload to {output} stats={stats}")


if __name__ == "__main__":
    main()
