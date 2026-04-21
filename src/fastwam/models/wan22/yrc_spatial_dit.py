import os
import torch
import torch.nn as nn
from typing import Any, Dict, Optional

from fastwam.utils.logging_config import get_logger

from .helpers.gradient import gradient_checkpoint_forward
from .wan_video_dit import (
    DiTBlock,
    sinusoidal_embedding_1d,
    precompute_freqs_cis,
)

logger = get_logger(__name__)

class SpatialDiT(nn.Module):
    # SPATIAL_BACKBONE_META_KEYS = (
    #     "hidden_dim",
    #     "ffn_dim",
    #     "eps",
    #     "num_heads",
    #     "attn_head_dim",
    #     "num_layers",
    # )

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim

        self.t_mod = torch.zeros([6, hidden_dim], dtype=torch.float32)
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1)
        

    def pre_dit(self, tokens):
        
        t_mod = self.t_mod.repeat(tokens.shape[0], 1, 1).to(tokens.device).to(tokens.dtype)
        freqs = self.freqs.repeat(tokens.shape[1], 1, 1).to(tokens.device).to(tokens.dtype)
        
        return {
            "freqs": freqs,
            "t_mod": t_mod,
        }



    # @classmethod
    # def backbone_key_set(cls, keys) -> set[str]:
    #     return {
    #         key
    #         for key in keys
    #         if not any(key.startswith(prefix) for prefix in cls.ACTION_BACKBONE_SKIP_PREFIXES)
    #     }
    
    # @classmethod
    # def from_pretrained(
    #     cls,
    #     spatial_dit_config: dict[str, Any],
    #     spatial_dit_pretrained_path: str | None = None,
    #     skip_dit_load_from_pretrain: bool = False,
    #     device: str = "cuda",
    #     torch_dtype: torch.dtype = torch.bfloat16,
    # ) -> "SpatialDiT":
    #     if spatial_dit_config is None:
    #         raise ValueError("`action_dit_config` is required for ActionDiT.from_pretrained().")
    #     if skip_dit_load_from_pretrain:
    #         logger.info(
    #             "Skipping ActionDiT pretrained load (`skip_dit_load_from_pretrain=True`); "
    #             "initializing action expert randomly and expecting checkpoint override."
    #         )
    #         return cls(**spatial_dit_config).to(device=device, dtype=torch_dtype)
    #     if not spatial_dit_pretrained_path:
    #         logger.info("No `action_dit_pretrained_path` provided, initializing ActionDiT with random weights.")
    #         return cls(**spatial_dit_config).to(device=device, dtype=torch_dtype)
    #     from pathlib import Path
    #     p = Path(spatial_dit_pretrained_path)
    #     if not p.is_absolute():
    #         p = Path(__file__).resolve().parents[4] / p
    #     spatial_dit_pretrained_path = str(p)
    #     if not os.path.isfile(spatial_dit_pretrained_path):
    #         raise FileNotFoundError(
    #             f"`spatial_dit_pretrained_path` does not exist: {spatial_dit_pretrained_path}"
    #         )

    #     spatial_cfg = dict(spatial_dit_config)
    #     spatial_expert = cls(**spatial_cfg).to(device=device, dtype=torch_dtype)
    #     spatial_state = spatial_expert.state_dict()
    #     expected_backbone_keys = cls.backbone_key_set(spatial_state.keys())

    #     payload = torch.load(spatial_dit_pretrained_path, map_location="cpu")
    #     if not isinstance(payload, dict):
    #         raise ValueError(
    #             f"Invalid action backbone payload type from {spatial_dit_pretrained_path}: {type(payload)}"
    #         )
        
    #     policy = payload.get("policy", {})
    #     if policy:
    #         logger.info(f"ActionDiT backbone payload policy: {policy}")

    #     meta = payload.get("meta")
    #     expected_meta = {
    #         "hidden_dim": int(spatial_cfg["hidden_dim"]),
    #         "ffn_dim": int(spatial_cfg["ffn_dim"]),
    #         "eps": float(spatial_cfg["eps"]),
    #         "num_heads": int(spatial_cfg["num_heads"]),
    #         "attn_head_dim": int(spatial_cfg["attn_head_dim"]),
    #         "num_layers": int(spatial_cfg["num_layers"]),
    #     }
    #     for key in cls.SPATIAL_BACKBONE_META_KEYS:
    #         if key not in meta:
    #             raise ValueError(f"`meta.{key}` missing in {spatial_dit_pretrained_path}")
    #         expected_value = expected_meta[key]
    #         got_value = meta[key]
    #         if key == "eps":
    #             if abs(float(got_value) - float(expected_value)) > 1e-12:
    #                 raise ValueError(
    #                     f"`meta.{key}` mismatch in {spatial_dit_pretrained_path}: "
    #                     f"expected {expected_value}, got {got_value}"
    #                 )
    #         elif int(got_value) != int(expected_value):
    #             raise ValueError(
    #                 f"`meta.{key}` mismatch in {spatial_dit_pretrained_path}: "
    #                 f"expected {expected_value}, got {got_value}"
    #             )

    #     backbone_state_dict = payload.get("backbone_state_dict")
    #     if not isinstance(backbone_state_dict, dict):
    #         raise ValueError(
    #             f"`backbone_state_dict` must be a dict in {spatial_dit_pretrained_path}, "
    #             f"got {type(backbone_state_dict)}"
    #         )

    #     provided_keys = set(backbone_state_dict.keys())
    #     missing_keys = sorted(expected_backbone_keys - provided_keys)
    #     unexpected_keys = sorted(provided_keys - expected_backbone_keys)
    #     if missing_keys or unexpected_keys:
    #         raise ValueError(
    #             "Action backbone key mismatch in preprocessed payload. "
    #             f"missing={missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}, "
    #             f"unexpected={unexpected_keys[:10]}{'...' if len(unexpected_keys) > 10 else ''}"
    #         )

    #     merged_state = dict(spatial_state)
    #     for key in expected_backbone_keys:
    #         value = backbone_state_dict[key]
    #         if not isinstance(value, torch.Tensor):
    #             raise ValueError(
    #                 f"`backbone_state_dict[{key}]` must be torch.Tensor in {spatial_dit_pretrained_path}, "
    #                 f"got {type(value)}"
    #             )
    #         target = merged_state[key]
    #         if tuple(value.shape) != tuple(target.shape):
    #             raise ValueError(
    #                 f"Shape mismatch for `{key}` in {spatial_dit_pretrained_path}: "
    #                 f"expected {tuple(target.shape)}, got {tuple(value.shape)}"
    #             )
    #         merged_state[key] = value.to(device=target.device, dtype=target.dtype)

    #     spatial_expert.load_state_dict(merged_state, strict=True)
    #     logger.info(
    #         "Loaded ActionDiT backbone from %s (keys=%d; random_kept_prefixes=%s).",
    #         spatial_dit_pretrained_path,
    #         len(expected_backbone_keys),
    #         list(cls.ACTION_BACKBONE_SKIP_PREFIXES),
    #     )
    #     return spatial_expert.to(device=device, dtype=torch_dtype)
    
