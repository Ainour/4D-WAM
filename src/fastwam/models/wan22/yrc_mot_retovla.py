"""MoT subclass with optional RetoVLA gated register K/V injection.

Does not modify ``yrc_mot.MoT``; wrap/replace only inside RetoVLA FastWAM variants.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .yrc_mot import MoT
from .yrc_retovla_register_injector import (
    expand_action_rows_mask_for_registers,
    expand_attention_mask_for_registers,
)


class MoTRetoVLA(MoT):
    """Same as MoT, plus optional ``register_kv_provider(layer_idx) -> (k, v)``."""

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        register_kv_provider=None,
    ):
        if register_kv_provider is None:
            return super().forward(
                embeds_all=embeds_all,
                attention_mask=attention_mask,
                freqs_all=freqs_all,
                context_all=context_all,
                t_mod_all=t_mod_all,
            )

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
            seq_lens: List[int] = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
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
                    freqs=freqs_all[name],
                    t_mod=t_mod_all[name],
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

            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)
            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            layer_mask = attention_mask
            key_expert_order = list(self.expert_order)
            key_seq_lens = list(seq_lens)
            k_reg, v_reg = register_kv_provider(layer_idx)
            if k_reg is not None and v_reg is not None:
                len_map = {name: int(n) for name, n in zip(self.expert_order, seq_lens)}
                n_reg = int(k_reg.shape[1])
                layer_mask = expand_attention_mask_for_registers(
                    attention_mask,
                    video_seq_len=len_map.get("video", 0),
                    spatial_seq_len=len_map.get("spatial", 0),
                    action_seq_len=len_map.get("action", 0),
                    register_seq_len=n_reg,
                    action_only_register=True,
                )
                k_cat = torch.cat([k_cat, k_reg], dim=1)
                v_cat = torch.cat([v_cat, v_reg], dim=1)
                key_expert_order = key_expert_order + ["register"]
                key_seq_lens = key_seq_lens + [n_reg]

            mixed = self._mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=layer_mask,
                layer_idx=layer_idx,
                expert_order=list(self.expert_order),
                seq_lens=seq_lens,
                query_mode="joint",
                key_expert_order=key_expert_order,
                key_seq_lens=key_seq_lens,
            )

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                tokens_all[name] = self._apply_post_with_optional_checkpoint(
                    block=cached_expert["block"],
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_all.get(name),
                )
                start = end

        return tokens_all

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        register_kv_provider=None,
    ) -> torch.Tensor:
        if register_kv_provider is None:
            return super().forward_action_with_video_cache(
                action_tokens=action_tokens,
                action_freqs=action_freqs,
                action_t_mod=action_t_mod,
                action_context_payload=action_context_payload,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )

        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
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
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`.")
            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)

            meta = self._vis_cache_meta or {}
            sv = int(meta.get("video", video_seq_len))
            ssp = int(meta.get("spatial", 0))
            if ssp > 0 and sv + ssp == int(video_seq_len):
                key_expert_order = ["video", "spatial", "action"]
                key_seq_lens = [sv, ssp, action_seq_len]
            else:
                key_expert_order = ["video", "action"]
                key_seq_lens = [int(video_seq_len), action_seq_len]

            layer_action_mask = action_attention_mask
            k_reg, v_reg = register_kv_provider(layer_idx)
            if k_reg is not None and v_reg is not None:
                k_cat = torch.cat([k_cat, k_reg], dim=1)
                v_cat = torch.cat([v_cat, v_reg], dim=1)
                n_reg = int(k_reg.shape[1])
                layer_action_mask = expand_action_rows_mask_for_registers(
                    action_attention_mask, n_reg
                )
                key_expert_order = key_expert_order + ["register"]
                key_seq_lens = key_seq_lens + [n_reg]

            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=layer_action_mask,
                layer_idx=layer_idx,
                expert_order=["action"],
                seq_lens=[action_seq_len],
                query_mode="action_only",
                key_expert_order=key_expert_order,
                key_seq_lens=key_seq_lens,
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
