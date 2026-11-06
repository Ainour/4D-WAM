from __future__ import annotations

import inspect
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .wan_video_dit import flash_attention, modulate, rope_apply
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        # if "video" not in mixtures or "action" not in mixtures:
        #     raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        # Recording is strictly opt-in and leaves the normal FlashAttention path
        # untouched. It is used by evaluation to obtain the actual softmax
        # probabilities produced by this MoT branch.
        self._record_enabled = False
        self._record_layers: Optional[Set[int]] = None
        self._attn_weights_buffer: List[dict] = []
        self._qk_stats_buffer: List[dict] = []
        self._qk_invocation = 0
        self._vis_cache_meta: Dict[str, int] = {}
        # Evaluation-only causal diagnostics. The default None preserves the
        # original FlashAttention path and checkpoint semantics exactly.
        self._attention_intervention: Optional[dict] = None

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
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    def set_vis_cache_meta(self, video_seq_len: int, spatial_seq_len: int = 0) -> None:
        """Tell recorder how the cached K/V prefix splits into video vs spatial."""
        self._vis_cache_meta = {
            "video": int(video_seq_len),
            "spatial": int(spatial_seq_len),
        }

    def enable_record(self, layers: Optional[Sequence[int]] = None) -> None:
        """Enable exact attention recording for selected layers during eval."""
        self._record_enabled = True
        self._record_layers = None if layers is None else {int(x) for x in layers}
        self._attn_weights_buffer = []

    def disable_record(self) -> None:
        self._record_enabled = False
        self._record_layers = None

    def get_and_reset_attention_weights(self) -> List[dict]:
        weights = self._attn_weights_buffer
        self._attn_weights_buffer = []
        return weights

    def reset_qk_stats(self) -> None:
        self._qk_stats_buffer = []

    @staticmethod
    def _qk_value_summary(tensor: torch.Tensor) -> dict:
        """Compact value-range summary; quantiles use a deterministic sample."""
        x = tensor.detach().float().reshape(-1)
        if x.numel() == 0:
            return {}
        sample = x if x.numel() <= 65536 else x[::max(1, x.numel() // 65536)][:65536]
        qs = torch.quantile(sample, torch.tensor([0.01, 0.5, 0.99], device=sample.device))
        summary = torch.cat((
            torch.stack((x.min(), x.max(), x.mean(), x.std(unbiased=False), x.square().mean().sqrt())),
            qs,
        )).cpu().tolist()
        return {
            "min": summary[0], "max": summary[1], "mean": summary[2], "std": summary[3],
            "rms": summary[4], "p01": summary[5], "p50": summary[6], "p99": summary[7],
            "n": int(x.numel()),
        }

    def dump_qk_stats(self, output_dir: str) -> None:
        if not output_dir or not self._qk_stats_buffer:
            return
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "qk_stats.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"invocation": self._qk_invocation, "rows": self._qk_stats_buffer}) + "\n")
        self._qk_invocation += 1
        self._qk_stats_buffer = []

    def _record_qk_stats(self, q_h, k_h, v_h, scores, *, layer_idx,
                         expert_order, seq_lens, query_mode, key_expert_order, key_seq_lens):
        if os.environ.get("FASTWAM_QK_STATS", "0") != "1" or self.training:
            return
        q_names = list(expert_order or [query_mode])
        q_lens = list(seq_lens or [q_h.shape[2]])
        k_names = list(key_expert_order or q_names)
        k_lens = list(key_seq_lens or seq_lens or [k_h.shape[2]])
        row = {"layer": int(layer_idx), "phase": str(query_mode),
               "denoise_step": int(getattr(self, "_qk_denoise_step", -1)),
               "features": {}, "qk_logits": {}}
        q_offset = 0
        for name, length in zip(q_names, q_lens):
            end = q_offset + int(length)
            row["features"].setdefault(name, {})["q_rotary"] = self._qk_value_summary(q_h[:, :, q_offset:end])
            q_offset = end
        k_offset = 0
        for name, length in zip(k_names, k_lens):
            end = k_offset + int(length)
            row["features"].setdefault(name, {})["k_rotary"] = self._qk_value_summary(k_h[:, :, k_offset:end])
            row["features"].setdefault(name, {})["v_projected"] = self._qk_value_summary(v_h[:, :, k_offset:end])
            k_offset = end
        if scores is not None:
            q_offset = 0
            for q_name, q_len in zip(q_names, q_lens):
                k_offset = 0
                for k_name, k_len in zip(k_names, k_lens):
                    part = scores[:, :, q_offset:q_offset + int(q_len), k_offset:k_offset + int(k_len)]
                    row["qk_logits"][f"{q_name}->{k_name}"] = self._qk_value_summary(part)
                    k_offset += int(k_len)
                q_offset += int(q_len)
        self._qk_stats_buffer.append(row)

    def set_attention_intervention(
        self,
        *,
        mode: str,
        modality: str,
        fraction: float,
        layers: Optional[Sequence[int]] = None,
        seed: int = 0,
    ) -> None:
        """Enable an evaluation-only action-attention counterfactual.

        ``remove_*`` deletes selected keys from the target modality while
        leaving other modalities intact. ``keep_*`` retains only selected
        keys inside the target modality. Selection is independently computed
        for every batch/head/action-query row from the current layer logits.
        """
        if self.training:
            raise ValueError("Attention interventions are evaluation-only; call eval() first.")
        if mode not in {"identity", "remove_top", "remove_random", "keep_top", "keep_random"}:
            raise ValueError(f"Unsupported attention intervention mode: {mode}")
        if modality not in {"video", "spatial", "action"}:
            raise ValueError(f"Unsupported attention intervention modality: {modality}")
        if not 0.0 < float(fraction) <= 1.0:
            raise ValueError(f"Attention intervention fraction must be in (0,1], got {fraction}")
        self._attention_intervention = {
            "mode": str(mode),
            "modality": str(modality),
            "fraction": float(fraction),
            "layers": None if layers is None else tuple(sorted({int(layer) for layer in layers})),
            "seed": int(seed),
        }

    def clear_attention_intervention(self) -> None:
        """Restore the unmodified attention path after a diagnostic run."""
        self._attention_intervention = None

    def _attention_intervention_applies(self, layer_idx: int, query_mode: str) -> bool:
        spec = self._attention_intervention
        if spec is None or query_mode != "action_only":
            return False
        layers = spec["layers"]
        return layers is None or int(layer_idx) in layers

    def _intervention_mask(
        self,
        *,
        scores: torch.Tensor,
        base_mask: torch.Tensor,
        layer_idx: int,
        query_mode: str,
        key_expert_order: Optional[List[str]],
        key_seq_lens: Optional[List[int]],
    ) -> torch.Tensor:
        """Return a per-head mask after applying the configured intervention."""
        spec = self._attention_intervention
        if not self._attention_intervention_applies(layer_idx, query_mode):
            return base_mask
        if spec["mode"] == "identity":
            return base_mask
        layers = spec["layers"]
        if layers is not None and int(layer_idx) not in layers:
            return base_mask
        if not key_expert_order or not key_seq_lens:
            raise ValueError("Attention intervention requires explicit key expert layout.")
        if len(key_expert_order) != len(key_seq_lens):
            raise ValueError("Attention intervention key names/lengths do not align.")
        modality = spec["modality"]
        if modality not in key_expert_order:
            raise ValueError(
                f"Intervention modality {modality!r} absent from key order {key_expert_order}."
            )
        modality_idx = key_expert_order.index(modality)
        start = sum(int(length) for length in key_seq_lens[:modality_idx])
        stop = start + int(key_seq_lens[modality_idx])
        if stop > scores.shape[-1]:
            raise ValueError(
                f"Intervention key slice [{start}:{stop}] exceeds key length {scores.shape[-1]}."
            )

        mask = base_mask.expand_as(scores).clone()
        allowed = mask[..., start:stop]
        target_len = stop - start
        select_count = max(1, int(math.ceil(float(spec["fraction"]) * target_len)))
        if int(allowed.sum(dim=-1).min().item()) < select_count:
            raise ValueError(
                f"Only {int(allowed.sum(dim=-1).min().item())} allowed {modality} keys, "
                f"cannot select {select_count}."
            )
        mode = spec["mode"]
        if mode.endswith("top"):
            ranking = scores[..., start:stop].masked_fill(~allowed, float("-inf"))
        else:
            generator = torch.Generator(device=scores.device)
            generator.manual_seed(int(spec["seed"]) + 1009 * int(layer_idx))
            ranking = torch.rand(
                scores[..., start:stop].shape,
                generator=generator,
                device=scores.device,
                dtype=torch.float32,
            ).masked_fill(~allowed, float("-inf"))
        indices = ranking.topk(select_count, dim=-1).indices
        selected = torch.zeros_like(allowed)
        selected.scatter_(-1, indices, True)
        if mode.startswith("remove"):
            mask[..., start:stop] = allowed & ~selected
        else:
            mask[..., start:stop] = allowed & selected
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("Attention intervention masked every key for at least one query.")
        return mask

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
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
        should_stats = os.environ.get("FASTWAM_QK_STATS", "0") == "1" and not self.training
        should_intervene = self._attention_intervention_applies(layer_idx, query_mode)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if not should_record and not should_stats and not should_intervene:
                return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

            q_h = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
            k_h = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
            v_h = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)
            sdpa_out = None
            if not should_intervene:
                sdpa_out = F.scaled_dot_product_attention(
                    q_h, k_h, v_h, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
                )

            if should_stats and query_mode != "action_only" and not should_intervene and not should_record:
                self._record_qk_stats(
                    q_h, k_h, v_h, None, layer_idx=layer_idx,
                    expert_order=expert_order, seq_lens=seq_lens,
                    query_mode=query_mode, key_expert_order=key_expert_order,
                    key_seq_lens=key_seq_lens,
                )
                return rearrange(sdpa_out, "b n s d -> b s (n d)", n=self.num_heads)

            scores = torch.einsum("bhqd,bhkd->bhqk", q_h, k_h) * (q_h.shape[-1] ** -0.5)
            if should_stats:
                self._record_qk_stats(
                    q_h, k_h, v_h, scores, layer_idx=layer_idx,
                    expert_order=expert_order, seq_lens=seq_lens,
                    query_mode=query_mode, key_expert_order=key_expert_order,
                    key_seq_lens=key_seq_lens,
                )
            mask = attn_mask
            while mask.ndim < 4:
                mask = mask.unsqueeze(0)
            mask = mask.bool().expand_as(scores)
            mask = self._intervention_mask(
                scores=scores,
                base_mask=mask,
                layer_idx=layer_idx,
                query_mode=query_mode,
                key_expert_order=key_expert_order,
                key_seq_lens=key_seq_lens,
            )
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            out = (
                torch.matmul(weights.to(dtype=v_h.dtype), v_h)
                if should_intervene
                else sdpa_out
            )
            if should_record:
                recorded_key_order = list(key_expert_order or expert_order or self.expert_order)
                recorded_key_lens = list(key_seq_lens or seq_lens or [])
                # Cached action-query attention may omit sequence metadata in
                # older experiment branches. Recover the cached video/spatial
                # split from the metadata set by infer_action, and infer the
                # remaining (normally action) suffix from K's actual length.
                if not recorded_key_lens and (
                    query_mode == "action_only" or "action" in recorded_key_order
                ):
                    known = {
                        "video": int(self._vis_cache_meta.get("video", 0)),
                        "spatial": int(self._vis_cache_meta.get("spatial", 0)),
                    }
                    if all(name in known or name == "action" for name in recorded_key_order):
                        prefix = sum(known.get(name, 0) for name in recorded_key_order)
                        residual = int(k_cat.shape[1]) - prefix
                        if residual >= 0:
                            recorded_key_lens = [
                                residual if name == "action" else known[name]
                                for name in recorded_key_order
                            ]
                self._attn_weights_buffer.append(
                    {
                        "attn_weights": weights.detach(),
                        "attn_weights_avg": weights.mean(dim=1).detach(),
                        "layer_idx": int(layer_idx),
                        "expert_order": list(expert_order or self.expert_order),
                        "seq_lens": list(seq_lens) if seq_lens is not None else None,
                        "query_mode": str(query_mode),
                        "key_expert_order": recorded_key_order,
                        "key_seq_lens": recorded_key_lens or None,
                        "attention_intervention": dict(self._attention_intervention or {}),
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

    def _call_mixed_attention(self, **kwargs) -> torch.Tensor:
        """Call base or experimental overrides with compatible metadata.

        Several research MoT subclasses intentionally expose narrower
        ``_mixed_attention`` signatures. Filter only for those subclasses so
        adding recorder metadata here does not break existing experiments.
        """
        parameters = inspect.signature(self._mixed_attention).parameters.values()
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters):
            return self._mixed_attention(**kwargs)
        accepted = {p.name for p in parameters}
        return self._mixed_attention(**{k: v for k, v in kwargs.items() if k in accepted})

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
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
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
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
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

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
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
            # Video prefill uses only video self-attention mask.
            mixed = self._call_mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
                layer_idx=layer_idx,
                expert_order=["video"],
                seq_lens=[int(video_tokens.shape[1])],
                query_mode="video_prefill",
            )
            # Update video tokens for the next layer and persist current layer K/V.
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
    
    def prefill_video_spatial_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        spatial_tokens: torch.Tensor,
        spatial_freqs: torch.Tensor,
        spatial_t_mod: torch.Tensor,
        video_spatial_attention_mask: torch.Tensor,
        spatial_context_payload: Optional[dict] = None,
    ) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
        """Prefill video and spatial branches together and cache per-layer K/V.

        Processes video and spatial tokens jointly through each layer (like `forward`),
        then caches K/V from both branches separately for later action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
            spatial_tokens: Spatial tokens before layer 0, shape [B, Ssp, D].
            spatial_freqs: Spatial RoPE frequencies, shape [Ssp, 1, rope_dim].
            spatial_t_mod: Spatial time modulation tensor.
            video_spatial_attention_mask: Joint [video+spatial] attention mask,
                shape [Sv+Ssp, Sv+Ssp].
            spatial_context_payload: Optional dict for spatial cross-attention.
                Defaults to None (previous behavior).

        Returns:
            A tuple of two layer-wise cache lists:
                - video_kv_cache: video K/V per layer
                - spatial_kv_cache: spatial K/V per layer
            Each cache entry contains:
                - `k`: key tensor [B, S, H*Dh]
                - `v`: value tensor [B, S, H*Dh]
        """
        if "video" not in self.mixtures or "spatial" not in self.mixtures:
            raise ValueError("MoT requires both `video` and `spatial` experts.")

        video_seq_len = video_tokens.shape[1]
        spatial_seq_len = spatial_tokens.shape[1]
        total_seq_len = video_seq_len + spatial_seq_len

        if video_spatial_attention_mask.shape != (total_seq_len, total_seq_len):
            raise ValueError(
                f"`video_spatial_attention_mask` must be [{total_seq_len}, {total_seq_len}], "
                f"got {tuple(video_spatial_attention_mask.shape)}"
            )

        video_expert = self.mixtures["video"]
        spatial_expert = self.mixtures["spatial"]

        x_video = video_tokens
        x_spatial = spatial_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []

        for layer_idx in range(self.num_layers):
            # --- Build Q/K/V for both branches ---
            video_io = self._build_expert_attention_io(
                expert=video_expert,
                block=video_expert.blocks[layer_idx],
                x=x_video,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            spatial_io = self._build_expert_attention_io(
                expert=spatial_expert,
                block=spatial_expert.blocks[layer_idx],
                x=x_spatial,
                freqs=spatial_freqs,
                t_mod=spatial_t_mod,
            )

            # Cache K/V for action denoising (follows forward's concat order)
            kv_cache.append({
                "k": torch.cat([video_io[1], spatial_io[1]], dim=1),
                "v": torch.cat([video_io[2], spatial_io[2]], dim=1),
            })

            # --- Mixed attention on [video + spatial] jointly ---
            q_cat = torch.cat([video_io[0], spatial_io[0]], dim=1)
            k_cat = torch.cat([video_io[1], spatial_io[1]], dim=1)
            v_cat = torch.cat([video_io[2], spatial_io[2]], dim=1)

            mixed = self._call_mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=video_spatial_attention_mask,
                layer_idx=layer_idx,
                expert_order=["video", "spatial"],
                seq_lens=[int(video_seq_len), int(spatial_seq_len)],
                query_mode="video_spatial_prefill",
            )

            # --- Split and apply post blocks (like forward) ---
            mixed_video = mixed[:, :video_seq_len, :]
            mixed_spatial = mixed[:, video_seq_len:, :]

            x_video = self._apply_post_with_optional_checkpoint(
                block=video_expert.blocks[layer_idx],
                residual_x=video_io[3],
                gate_msa=video_io[4],
                shift_mlp=video_io[5],
                scale_mlp=video_io[6],
                gate_mlp=video_io[7],
                use_gradient_checkpointing=video_io[8],
                mixed_slice=mixed_video,
                context_payload=video_context_payload,
            )
            x_spatial = self._apply_post_with_optional_checkpoint(
                block=spatial_expert.blocks[layer_idx],
                residual_x=spatial_io[3],
                gate_msa=spatial_io[4],
                shift_mlp=spatial_io[5],
                scale_mlp=spatial_io[6],
                gate_mlp=spatial_io[7],
                use_gradient_checkpointing=spatial_io[8],
                mixed_slice=mixed_spatial,
                context_payload=spatial_context_payload,
            )

        return kv_cache



    def _validate_attention_mask(
        self, mask: torch.Tensor, expected_seq_len: int, expert_name: str
    ) -> None:
        """Validate attention mask shape and alignment with token sequence."""
        if mask.ndim != 2:
            raise ValueError(
                f"`{expert_name}_attention_mask` must be 2D [S,S], got shape {tuple(mask.shape)}"
            )
        if mask.shape[0] != mask.shape[1]:
            raise ValueError(f"`{expert_name}_attention_mask` must be square, got shape {tuple(mask.shape)}")
        if mask.shape[0] != expected_seq_len:
            raise ValueError(
                f"`{expert_name}_attention_mask` seq length mismatch: "
                f"mask={mask.shape[0]} vs tokens={expected_seq_len}"
            )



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
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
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
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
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
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._call_mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
                layer_idx=layer_idx,
                expert_order=["action"],
                seq_lens=[action_seq_len],
                query_mode="action_only",
                key_expert_order=(
                    ["video", "spatial", "action"]
                    if int(self._vis_cache_meta.get("video", 0))
                    + int(self._vis_cache_meta.get("spatial", 0))
                    == int(video_seq_len)
                    and int(self._vis_cache_meta.get("spatial", 0)) > 0
                    else ["video", "action"]
                ),
                key_seq_lens=(
                    [
                        int(self._vis_cache_meta["video"]),
                        int(self._vis_cache_meta["spatial"]),
                        action_seq_len,
                    ]
                    if int(self._vis_cache_meta.get("video", 0))
                    + int(self._vis_cache_meta.get("spatial", 0))
                    == int(video_seq_len)
                    and int(self._vis_cache_meta.get("spatial", 0)) > 0
                    else [int(video_seq_len), action_seq_len]
                ),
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
    
    def forward_action_with_video_spatial_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        spatial_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        spatial_seq_len: int,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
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
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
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
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )
                
            layer_cache_spatial = spatial_kv_cache[layer_idx]
            if "k" not in layer_cache_spatial or "v" not in layer_cache_spatial:
                raise ValueError(
                    f"`spatial_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_spatial = layer_cache_spatial["k"]
            v_spatial = layer_cache_spatial["v"]
            if k_spatial.shape[1] != spatial_seq_len or v_spatial.shape[1] != spatial_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {spatial_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_spatial, k_action], dim=1)
            v_cat = torch.cat([v_video, v_spatial, v_action], dim=1)
            mixed = self._call_mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
                layer_idx=layer_idx,
                expert_order=["action"],
                seq_lens=[action_seq_len],
                query_mode="action_only",
                key_expert_order=["video", "spatial", "action"],
                key_seq_lens=[int(video_seq_len), int(spatial_seq_len), action_seq_len],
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
    ):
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

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._call_mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=attention_mask,
                layer_idx=layer_idx,
                expert_order=list(self.expert_order),
                seq_lens=[int(x) for x in seq_lens],
                query_mode="joint",
            )

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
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
