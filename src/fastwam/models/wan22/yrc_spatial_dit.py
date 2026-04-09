import torch
import torch.nn as nn
from typing import Optional

from fastwam.utils.logging_config import get_logger

from .wan_video_dit import DiTBlock

logger = get_logger(__name__)


class SpatialDiT(nn.Module):
    """
    Minimal SpatialDiT expert for MoT (yrc_mot_static.py).
    只保留 MoT 需要的部分：blocks + num_heads + attn_head_dim + use_gradient_checkpointing。
    完全不需要 head、pre_dit、forward、post_dit、encoder、freqs 等任何其他功能。
    与 action_dit.py 结构对齐，但极简，只服务于 MoT 的混合注意力流程。
    """

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # 跟 ActionDiT / WanVideoDiT 完全一致的校验
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(
                f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}"
            )

        # 只初始化 blocks（DiTBlock 来自 wan_video_dit.py）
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
