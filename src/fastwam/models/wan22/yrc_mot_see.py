"""
MoT with attention visualization.

继承自 yrc_mot.MoT，重写 _mixed_attention 以在推理模式下记录 attention 权重。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .wan_video_dit import flash_attention, rope_apply
from .yrc_mot import MoT as MoTBase
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(MoTBase):
    """
    MoT 的可视化版本，支持记录和导出 attention 权重。

    用法:
        model = MoTWithVis(...)  # 与 MoT 完全相同的初始化方式

        # 推理时，attention 权重会被自动记录
        output = model.forward(...)

        # 获取并重置 attention 权重
        weights = model.get_and_reset_attention_weights()
        # weights: List[dict], 每个元素对应一层
        # 每个 dict 包含:
        #   - attn_weights: (B, num_heads, S, S) - 平均前的原始 attention 权重
        #   - attn_weights_avg: (B, S, S) - 所有 heads 平均后的权重
        #   - layer_idx: int
        #   - expert_order: List[str] - 各 expert 的顺序
        #   - seq_lens: List[int] - 各 expert 的序列长度
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._attn_weights_buffer: List[Optional[Dict]] = []
        self._record_enabled = False

    def enable_record(self):
        """启用 attention 权重记录。"""
        self._record_enabled = True
        self._attn_weights_buffer.clear()

    def disable_record(self):
        """禁用 attention 权重记录。"""
        self._record_enabled = False

    def get_and_reset_attention_weights(self) -> List[Dict]:
        """
        获取并重置 attention 权重缓冲区。

        Returns:
            List of dicts, each containing per-layer attention info.
            Returns empty list if no recording was done.
        """
        weights = self._attn_weights_buffer
        self._attn_weights_buffer = []
        return weights

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_idx: int = 0,
        expert_order: Optional[List[str]] = None,
        seq_lens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """
        重写的 mixed attention，推理模式下额外记录 attention 权重。

        Args:
            q_cat: (B, S, D)
            k_cat: (B, S, D)
            v_cat: (B, S, D)
            attention_mask: (S, S) bool mask
            layer_idx: 当前层索引，用于记录
            expert_order: expert 名称列表，如 ["video", "action"]
            seq_lens: 各 expert 的 token 数量列表
        """
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            # 使用 SDPA，显式请求返回 attention weights
            q_reshaped = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
            k_reshaped = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
            v_reshaped = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)

            out = F.scaled_dot_product_attention(
                q_reshaped,
                k_reshaped,
                v_reshaped,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
            )
            attn_w = out.unsqueeze(0)  # fake dimension to match output shape

            # SDPA 不直接返回 attn_weights，但我们可以用 q/k 计算
            # 计算原始 attention scores: (B, num_heads, S, S)
            scale = (q_reshaped.shape[-1] ** -0.5)
            attn_scores = torch.einsum("bhqd,bhkd->bhqk", q_reshaped, k_reshaped) * scale

            # 应用 mask: True=允许, False=mask
            if attn_mask is not None and attn_mask.any():
                mask_expanded = attn_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)
                attn_scores = attn_scores.masked_fill(~mask_expanded, float('-inf'))

            attn_weights = F.softmax(attn_scores, dim=-1)  # (B, num_heads, S, S)
            attn_weights_avg = attn_weights.mean(dim=1)  # (B, S, S)

            # 记录权重
            if self._record_enabled and not self.training:
                self._attn_weights_buffer.append({
                    "attn_weights": attn_weights.detach().clone(),
                    "attn_weights_avg": attn_weights_avg.detach().clone(),
                    "layer_idx": layer_idx,
                    "expert_order": expert_order,
                    "seq_lens": seq_lens,
                })

            out = rearrange(out, "b n s d -> b s (n d)", n=self.num_heads)
            return out

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        record_attention: bool = False,
    ):
        """
        前向传播。

        Args:
            embeds_all: expert tokens
            attention_mask: (S, S)
            freqs_all: RoPE frequencies
            context_all: cross-attention context
            t_mod_all: time modulation
            record_attention: True 时启用 attention 权重记录（覆盖全局开关）
        """
        if record_attention:
            self.enable_record()
        # NOTE: we intentionally do NOT call disable_record() when record_attention=False.
        # This allows the outer caller (e.g. FastWAM_see.infer_joint) to manage the
        # recording state via enable_record()/disable_record() independently of each
        # forward call.

        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )
                
                if name == "spatial":
                    self.check_key_condition(k, layer_idx)

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            # ★ 传入 layer_idx 和 expert 信息用于记录
            mixed = self._mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=attention_mask,
                layer_idx=layer_idx,
                expert_order=self.expert_order,
                seq_lens=seq_lens,
            )

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                end = start + seq_len

                # if name != "spatial":
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

        return tokens_all

    def check_key_condition(self, k, layer_idx):
        # k: (B,S,D)

        x = k.float().reshape(-1, k.shape[-1])

        x = x - x.mean(0, keepdim=True)

        cov = x.T @ x / x.shape[0]

        eigvals = torch.linalg.eigvalsh(cov)

        cond = eigvals[-1] / (eigvals[0] + 1e-8)

        print(
            f"layer={layer_idx}, "
            f"cond={cond.item():.1f}, "
            f"eig_min={eigvals[0].item():.4f}, "
            f"eig_max={eigvals[-1].item():.4f}"
        )