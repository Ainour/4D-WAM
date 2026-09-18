"""RetoVLA-style gated register injection for Action mixed attention.

Paper idea (RetoVLA): keep patch/local features on the main visual path; recycle
register tokens as a *gated* extra K/V stream into the Action Expert only.
Registers do not emit queries and do not sit in the spatial residual stream.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RetoVLARegisterInjector(nn.Module):
    """Compress VGGT registers → scene tokens, then emit per-layer gated K/V.

    Matches RetoVLA eqs (1)–(3):
      R_scene = Attention(Q=R_init, K=registers, V=registers)
      K_final = Concat(K_base, σ(g) · K_reg)
      V_final = Concat(V_base, σ(g) · V_reg)
    """

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        num_heads: int,
        head_dim: int,
        num_layers: int,
        num_registers: int = 2,
        aggregator_heads: int = 8,
        gate_init: float = 0.0,
    ):
        super().__init__()
        if num_registers < 1:
            raise ValueError(f"`num_registers` must be >= 1, got {num_registers}")
        if num_layers < 1:
            raise ValueError(f"`num_layers` must be >= 1, got {num_layers}")

        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.num_registers = int(num_registers)
        self.num_layers = int(num_layers)
        self.attn_hidden_dim = int(num_heads) * int(head_dim)

        # Learnable register queries (RetoVLA R_init).
        self.register_queries = nn.Parameter(
            torch.randn(1, self.num_registers, self.in_dim) * (1.0 / math.sqrt(self.in_dim))
        )
        agg_heads = min(int(aggregator_heads), self.in_dim)
        while self.in_dim % agg_heads != 0 and agg_heads > 1:
            agg_heads -= 1
        self.scene_attn = nn.MultiheadAttention(
            embed_dim=self.in_dim,
            num_heads=agg_heads,
            batch_first=True,
        )
        self.scene_norm = nn.LayerNorm(self.in_dim)

        self.proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.action_dim),
            nn.GELU(),
            nn.Linear(self.action_dim, self.action_dim),
        )
        # σ(g): start near 0.5 (gate_init=0) so injection is soft at init.
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

        self.to_k = nn.ModuleList(
            [nn.Linear(self.action_dim, self.attn_hidden_dim, bias=False) for _ in range(self.num_layers)]
        )
        self.to_v = nn.ModuleList(
            [nn.Linear(self.action_dim, self.attn_hidden_dim, bias=False) for _ in range(self.num_layers)]
        )

    @property
    def gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.gate)

    def build_scene_tokens(self, registers: torch.Tensor) -> torch.Tensor:
        """registers: [B, N, Din] → scene tokens [B, K, D_action]."""
        if registers.ndim != 3:
            raise ValueError(f"`registers` must be [B,N,D], got {tuple(registers.shape)}")
        if registers.shape[-1] != self.in_dim:
            raise ValueError(
                f"register dim {registers.shape[-1]} != injector in_dim {self.in_dim}"
            )
        batch = registers.shape[0]
        queries = self.register_queries.expand(batch, -1, -1).to(
            dtype=registers.dtype, device=registers.device
        )
        # Cast MHA to register dtype (bf16 training).
        scene, _ = self.scene_attn(
            query=queries,
            key=registers,
            value=registers,
            need_weights=False,
        )
        scene = self.scene_norm(scene + queries)
        return self.proj(scene)

    def kv_for_layer(
        self,
        scene_tokens: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return gated (K_reg, V_reg) for one MoT layer: each [B, K, H*Dh]."""
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.num_layers})")
        gate = self.gate_value.to(dtype=scene_tokens.dtype, device=scene_tokens.device)
        k = self.to_k[layer_idx](scene_tokens) * gate
        v = self.to_v[layer_idx](scene_tokens) * gate
        return k, v

    def forward(
        self,
        registers: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scene = self.build_scene_tokens(registers)
        return self.kv_for_layer(scene, layer_idx)


def expand_attention_mask_for_registers(
    attention_mask: torch.Tensor,
    *,
    video_seq_len: int,
    spatial_seq_len: int,
    action_seq_len: int,
    register_seq_len: int,
    action_only_register: bool = True,
) -> torch.Tensor:
    """Expand a square MoT mask to allow register keys (no register queries).

    Input mask:  [Sv+Ss+Sa, Sv+Ss+Sa]
    Output mask: [Sv+Ss+Sa, Sv+Ss+Sa+R]

    Register columns are True only for action query rows when
    ``action_only_register`` is True (RetoVLA: Action Expert reads registers).
    """
    if attention_mask.ndim != 2:
        raise ValueError(f"attention_mask must be 2D, got {tuple(attention_mask.shape)}")
    total_q = int(video_seq_len) + int(spatial_seq_len) + int(action_seq_len)
    if attention_mask.shape != (total_q, total_q):
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} != "
            f"({total_q}, {total_q})"
        )
    if register_seq_len <= 0:
        return attention_mask

    device = attention_mask.device
    dtype = attention_mask.dtype
    reg_cols = torch.zeros(
        (total_q, int(register_seq_len)),
        device=device,
        dtype=dtype,
    )
    if action_only_register:
        action_start = int(video_seq_len) + int(spatial_seq_len)
        reg_cols[action_start:, :] = True if dtype == torch.bool else 1
    else:
        reg_cols[:, :] = True if dtype == torch.bool else 1
    return torch.cat([attention_mask, reg_cols], dim=1)


def expand_action_rows_mask_for_registers(
    action_attention_mask: torch.Tensor,
    register_seq_len: int,
) -> torch.Tensor:
    """Expand action-query mask [Sa, Sv+Ss+Sa] → [Sa, Sv+Ss+Sa+R] (all reg cols True)."""
    if register_seq_len <= 0:
        return action_attention_mask
    if action_attention_mask.ndim != 2:
        raise ValueError(
            f"action_attention_mask must be 2D, got {tuple(action_attention_mask.shape)}"
        )
    sa = action_attention_mask.shape[0]
    reg = torch.ones(
        (sa, int(register_seq_len)),
        device=action_attention_mask.device,
        dtype=action_attention_mask.dtype,
    )
    return torch.cat([action_attention_mask, reg], dim=1)
