"""MoT with temperature / top-k attention — used only by AttnSharpen train variant.

Does not modify ``yrc_mot.MoT``. Other experiments keep the original flash-attn path.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.nn.functional as F
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .yrc_attn_sharpen import attention_with_sharpen
from .yrc_mot import MoT

logger = get_logger(__name__)


class MoTAttnSharpen(MoT):
    """Same MoT as base, but mixed attention uses temperature / top-k softmax."""

    def __init__(
        self,
        mixtures: Dict[str, torch.nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
        attn_temperature: float = 1.0,
        attn_top_k: int = 0,
    ):
        super().__init__(mixtures=mixtures, mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn)
        self.attn_temperature = float(attn_temperature)
        self.attn_top_k = int(attn_top_k)
        if self.attn_temperature <= 0:
            raise ValueError(f"attn_temperature must be > 0, got {self.attn_temperature}")
        if self.attn_top_k < 0:
            raise ValueError(f"attn_top_k must be >= 0, got {self.attn_top_k}")
        logger.info(
            "MoTAttnSharpen: temperature=%.4f top_k=%d",
            self.attn_temperature,
            self.attn_top_k,
        )

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_idx: int = 0,
        expert_order: Optional[List[str]] = None,
        seq_lens: Optional[List[int]] = None,
        query_mode: str = "joint",
        key_expert_order: Optional[List[str]] = None,
        key_seq_lens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)
        should_record = (
            self._record_enabled
            and (not self.training)
            and (self._record_layers is None or int(layer_idx) in self._record_layers)
        )
        use_sharpen = (self.attn_temperature != 1.0) or (self.attn_top_k > 0)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            # Sharpen path always materializes weights (also used for viz recording).
            if not use_sharpen and not should_record:
                from .wan_video_dit import flash_attention

                return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

            q_h = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
            k_h = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
            v_h = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)

            if use_sharpen:
                out, attn_weights = attention_with_sharpen(
                    q_h,
                    k_h,
                    v_h,
                    temperature=self.attn_temperature,
                    top_k=self.attn_top_k,
                    attn_mask=attn_mask,
                    already_scaled=False,
                )
            else:
                out = F.scaled_dot_product_attention(
                    q_h, k_h, v_h, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
                )
                scale = q_h.shape[-1] ** -0.5
                attn_scores = torch.einsum("bhqd,bhkd->bhqk", q_h, k_h) * scale
                if attn_mask is not None:
                    mask = attn_mask
                    while mask.ndim < 4:
                        mask = mask.unsqueeze(0)
                    attn_scores = attn_scores.masked_fill(~mask.bool(), float("-inf"))
                attn_weights = F.softmax(attn_scores, dim=-1)

            if should_record:
                attn_weights_avg = attn_weights.mean(dim=1)
                self._attn_weights_buffer.append(
                    {
                        "attn_weights": attn_weights.detach(),
                        "attn_weights_avg": attn_weights_avg.detach(),
                        "layer_idx": int(layer_idx),
                        "expert_order": list(expert_order) if expert_order is not None else list(self.expert_order),
                        "seq_lens": list(seq_lens) if seq_lens is not None else None,
                        "query_mode": query_mode,
                        "key_expert_order": list(key_expert_order) if key_expert_order is not None else (
                            list(expert_order) if expert_order is not None else list(self.expert_order)
                        ),
                        "key_seq_lens": list(key_seq_lens) if key_seq_lens is not None else (
                            list(seq_lens) if seq_lens is not None else None
                        ),
                        "attn_temperature": float(self.attn_temperature),
                        "attn_top_k": int(self.attn_top_k),
                    }
                )
            return rearrange(out, "b n s d -> b s (n d)", n=self.num_heads)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)
