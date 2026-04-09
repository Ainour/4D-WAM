from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoTWithExternalKV(nn.Module):
    """MoT with external KV support.

    This extends the base MoT to allow video tokens to attend to external features
    (e.g., from a spatial encoder, depth estimator, or other perception modules).

    Architecture:
    - External features are projected to video hidden_dim, then to K/V
    - Video tokens can attend to external K/V via mixed attention
    - External tokens do NOT participate in the MoE post-processing
    - Action tokens attend to cached video K/V + external K/V

    Usage:
        external_kv_cache = compute_external_kv(external_features, video_block)
        output = mot.forward(
            embeds_all=embeds_all,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
            external_kv_cache=external_kv_cache,
        )
    """

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
        external_feature_dim: Optional[int] = None,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim
        self.hidden_dim = first_expert.hidden_dim

        # Projection for external features (if dimension doesn't match)
        if external_feature_dim is not None and external_feature_dim != self.hidden_dim:
            self.external_proj = nn.Linear(external_feature_dim, self.hidden_dim)
            logger.info(f"Added projection layer: {external_feature_dim} -> {self.hidden_dim}")
        else:
            self.external_proj = None

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )

        logger.info(f"Initialized MoTWithExternalKV with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def compute_external_kv(
        self,
        external_features: torch.Tensor,
        block,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute K/V from external features.

        External features are first projected to video hidden_dim (if needed),
        then projected through video's DiTBlock to K/V.

        Args:
            external_features: External tokens [B, S_ext, D_ext]
            block: Video DiTBlock for projection
            freqs: RoPE freqs for external tokens [S_ext, 1, rope_dim]
            t_mod: Time modulation [B, 6, D]

        Returns:
            k_ext: External keys [B, S_ext, H*Dh]
            v_ext: External values [B, S_ext, H*Dh]
        """
        # Project external features to video hidden_dim if needed
        if self.external_proj is not None:
            external_features = self.external_proj(external_features)

        shift_msa, scale_msa, _, _, _, _ = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(external_features), shift_msa, scale_msa)

        k_ext = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v_ext = block.self_attn.v(attn_input)

        k_ext = rope_apply(k_ext, freqs, block.num_heads)

        return k_ext, v_ext

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
        external_kv_cache: Optional[list[dict[str, torch.Tensor]]] = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch with optional external KV cache.

        Args:
            video_tokens: Video tokens [B, Sv, D]
            video_freqs: Video RoPE freqs [Sv, 1, rope_dim]
            video_t_mod: Video time modulation
            video_context_payload: Optional cross-attention context
            video_attention_mask: Video self-attention mask [Sv, Sv]
            external_kv_cache: Optional per-layer external K/V cache

        Returns:
            Layer-wise cache with video k/v and optionally external k/v
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []

        # Determine external seq length
        external_seq_len = 0
        if external_kv_cache is not None and len(external_kv_cache) > 0:
            external_seq_len = external_kv_cache[0]["k"].shape[1]
            video_mask_extended = torch.cat([
                video_attention_mask,
                torch.ones(video_attention_mask.shape[0], external_seq_len, 
                          dtype=torch.bool, device=video_attention_mask.device)
            ], dim=1)
        else:
            video_mask_extended = video_attention_mask

        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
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
                freqs=video_freqs,
                t_mod=video_t_mod,
            )

            # Extend K/V with external K/V if provided
            if external_kv_cache is not None and layer_idx < len(external_kv_cache):
                k_ext = external_kv_cache[layer_idx]["k"]
                v_ext = external_kv_cache[layer_idx]["v"]
                k = torch.cat([k, k_ext], dim=1)
                v = torch.cat([v, v_ext], dim=1)

            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_mask_extended,
            )

            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V + external K/V."""
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert.")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q_action,
                k_action,
                v_action,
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
                freqs=action_freqs,
                t_mod=action_t_mod,
            )

            layer_cache = video_kv_cache[layer_idx]
            k_video = layer_cache["k"]
            v_video = layer_cache["v"]

            # Video KV cache already includes external K/V from prefill
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        external_kv_cache: Optional[list[dict[str, torch.Tensor]]] = None,
    ):
        """Forward pass with external KV support.

        Args:
            embeds_all: Expert tokens dict {"video": ..., "action": ...}
            attention_mask: Joint attention mask [Sv+Sa+Sext, Sv+Sa+Sext]
            freqs_all: Expert RoPE freqs dict
            context_all: Expert context dict
            t_mod_all: Expert time modulation dict
            external_kv_cache: Optional per-layer external K/V list
                Each entry: {"k": [B, Sext, H*Dh], "v": [B, Sext, H*Dh]}
        """
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        # Determine external seq length
        external_seq_len = 0
        if external_kv_cache is not None and len(external_kv_cache) > 0:
            external_seq_len = external_kv_cache[0]["k"].shape[1]
            video_seq_len = embeds_all["video"].shape[1]
            video_mask_extended = torch.cat([
                attention_mask[:video_seq_len, :video_seq_len],
                torch.ones(video_seq_len, external_seq_len, dtype=torch.bool, device=attention_mask.device)
            ], dim=1)
            action_seq_len = embeds_all.get("action", torch.tensor([0])).shape[1]
            action_start = video_seq_len + external_seq_len
            action_mask_extended = torch.cat([
                attention_mask[video_seq_len:, :video_seq_len],
                attention_mask[video_seq_len:, video_seq_len:action_start],
                attention_mask[video_seq_len:, action_start:],
            ], dim=1) if external_seq_len > 0 else attention_mask[video_seq_len:, :]
        else:
            video_mask_extended = attention_mask[:embeds_all["video"].shape[1], :embeds_all["video"].shape[1]]
            action_mask_extended = attention_mask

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

            # Append external K/V to video's K/V
            if external_kv_cache is not None and layer_idx < len(external_kv_cache):
                k_ext = external_kv_cache[layer_idx]["k"]
                v_ext = external_kv_cache[layer_idx]["v"]
                # Insert external K/V at position of video (first expert)
                video_k_idx = 0
                k_chunks.insert(video_k_idx + 1, k_ext)  # After video k
                v_chunks.insert(video_k_idx + 1, v_ext)
                seq_lens.insert(video_k_idx + 1, k_ext.shape[1])

            # Concatenate all Q/K/V
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            # Use extended attention mask
            if external_seq_len > 0:
                effective_mask = torch.cat([
                    video_mask_extended,
                    torch.zeros(external_seq_len, k_cat.shape[1], dtype=torch.bool, device=attention_mask.device)
                ], dim=0)
                # Extend to full mask
                effective_mask = torch.cat([
                    effective_mask,
                    attention_mask[sum(seq_lens[:-1]):, :k_cat.shape[1]]
                ], dim=0)
            else:
                effective_mask = attention_mask

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=effective_mask)

            # Split and apply post-processing (skip external tokens)
            start = 0
            for idx, (name, seq_len) in enumerate(zip(self.expert_order, seq_lens[:len(self.expert_order)])):
                end = start + seq_len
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


# Convenience function to build external KV cache
def build_external_kv_cache(
    external_features: torch.Tensor,
    video_expert,
    freqs: torch.Tensor,
    t_mod: torch.Tensor,
    num_layers: int,
    external_proj: Optional[nn.Module] = None,
) -> list[dict[str, torch.Tensor]]:
    """Build external KV cache for all layers.

    Args:
        external_features: External tokens [B, S_ext, D]
        video_expert: Video expert containing DiTBlocks
        freqs: RoPE freqs for external tokens [S_ext, 1, rope_dim]
        t_mod: Time modulation (may vary per layer) [B, 6, D] or [B, num_layers, 6, D]
        num_layers: Number of layers
        external_proj: Optional projection layer for external features

    Returns:
        List of dicts with "k" and "v" tensors per layer
    """
    cache = []

    for layer_idx in range(num_layers):
        block = video_expert.blocks[layer_idx]

        # Handle per-layer t_mod
        if t_mod.ndim == 4:  # [B, num_layers, 6, D]
            layer_t_mod = t_mod[:, layer_idx]
        else:  # [B, 6, D] - same for all layers
            layer_t_mod = t_mod

        # Project external features if needed
        features = external_features
        if external_proj is not None:
            features = external_proj(features)

        shift_msa, scale_msa, _, _, _, _ = MoTWithExternalKV._split_modulation(block, layer_t_mod)
        attn_input = modulate(block.norm1(features), shift_msa, scale_msa)

        k_ext = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v_ext = block.self_attn.v(attn_input)
        k_ext = rope_apply(k_ext, freqs, block.num_heads)

        cache.append({"k": k_ext, "v": v_ext})

    return cache
