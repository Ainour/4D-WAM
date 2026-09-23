"""FastWAM MoT – RetoVLA gated register injection (standalone variant).

Does **not** modify existing MoT / register_perceiver files.

- Spatial stream: Perceiver(patches) only
- VGGT registers → RetoVLA injector → gated K/V for Action only
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_register_perceiver import FastWAM as _BaseFastWAM
from .yrc_mot_retovla import MoTRetoVLA
from .yrc_retovla_register_injector import RetoVLARegisterInjector

logger = get_logger(__name__)


class FastWAM(_BaseFastWAM):
    """Perceiver spatial + RetoVLA register K/V (Action-only)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_injector: Optional[RetoVLARegisterInjector] = None
        self._cached_registers: Optional[torch.Tensor] = None

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        retovla_num_registers: int = 2,
        retovla_gate_init: float = 0.0,
        retovla_in_dim: int = 2048,
        **kwargs,
    ):
        parent_sig = inspect.signature(_BaseFastWAM.from_wan22_pretrained)
        allowed = {name for name in parent_sig.parameters if name not in {"cls", "self"}}
        parent_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        model = super().from_wan22_pretrained(
            device=device, torch_dtype=torch_dtype, **parent_kwargs
        )

        # Swap MoT → MoTRetoVLA without touching the original MoT class.
        old_mot = model.mot
        model.mot = MoTRetoVLA(
            mixtures={name: old_mot.mixtures[name] for name in old_mot.expert_order},
            mot_checkpoint_mixed_attn=bool(old_mot.mot_checkpoint_mixed_attn),
        )
        model.dit = model.mot

        injector = RetoVLARegisterInjector(
            in_dim=int(retovla_in_dim),
            action_dim=int(model.action_expert.hidden_dim),
            num_heads=int(model.action_expert.num_heads),
            head_dim=int(model.action_expert.attn_head_dim),
            num_layers=int(len(model.action_expert.blocks)),
            num_registers=int(retovla_num_registers),
            gate_init=float(retovla_gate_init),
        ).to(device=device, dtype=torch_dtype)
        model.register_injector = injector
        model.add_module("register_injector", injector)
        logger.info(
            "RetoVLA: num_registers=%d gate_init=%.3f in_dim=%d (spatial=Perceiver patches only)",
            retovla_num_registers,
            retovla_gate_init,
            retovla_in_dim,
        )
        return model

    def _encode_spatial_tokens(
        self,
        vggt_images: torch.Tensor,
        dtype: torch.dtype,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], int]]:
        """Spatial = Perceiver(patches); cache VGGT registers for gated Action K/V."""
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        tokens = aggregated_tokens_list[-1][:, 0]
        if ps_idx < 2:
            raise ValueError(
                f"`patch_token_start`={ps_idx} is too small to extract register tokens "
                "(expected camera + >=1 register)."
            )
        registers = tokens[:, 1:ps_idx, :].to(dtype=dtype)
        patches = tokens[:, ps_idx:, :].to(dtype=dtype)
        self._cached_registers = registers

        if return_attn:
            patch_latents, l2p = self.spatial_perceiver(patches, return_attn=True)
            # n_reg pad = 0: overlay is latent→patch only (registers are not spatial rows).
            return patch_latents, l2p, 0
        return self.spatial_perceiver(patches)

    def _make_register_kv_provider(self) -> Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor]]]:
        if self.register_injector is None or self._cached_registers is None:
            return None
        scene = self.register_injector.build_scene_tokens(self._cached_registers)

        def _provider(layer_idx: int):
            return self.register_injector.kv_for_layer(scene, layer_idx)

        return _provider

    def training_loss(self, sample, tiled: bool = False):
        import time

        timings = {}
        t_start = time.time()
        inputs = self.build_inputs(sample, tiled=tiled)
        timings["build_inputs"] = time.time() - t_start

        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        t_start = time.time()
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)
        timings["video_noise_schedule"] = time.time() - t_start

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        t_start = time.time()
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)
        timings["action_noise_schedule"] = time.time() - t_start

        t_start = time.time()
        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        timings["video_pre_dit"] = time.time() - t_start

        t_start = time.time()
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        timings["action_pre_dit"] = time.time() - t_start

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        t_start = time.time()
        spatial_tokens = self._encode_spatial_tokens(
            sample["vggt_image_is_pad"][:, 0].unsqueeze(1),
            dtype=video_tokens.dtype,
        )
        spatial_pre = self.spatial_expert.pre_dit(spatial_tokens)
        register_kv_provider = self._make_register_kv_provider()
        timings["vggt_spatial_encoding"] = time.time() - t_start

        t_start = time.time()
        attention_mask = self._build_mot_attention_mask_decouple(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            spatial_seq_len=spatial_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        timings["build_attention_mask"] = time.time() - t_start

        t_start = time.time()
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
                "spatial": spatial_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
                "spatial": spatial_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
                "spatial": spatial_pre["t_mod"],
            },
            register_kv_provider=register_kv_provider,
        )
        timings["mot_forward"] = time.time() - t_start

        t_start = time.time()
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_spatial = tokens_out["spatial"]
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        timings["post_dit"] = time.time() - t_start

        t_start = time.time()
        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        loss_spatial = (
            1 - (F.normalize(spatial_tokens, dim=-1) * F.normalize(pred_spatial, dim=-1)).sum(-1)
        ).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        timings["loss_computation"] = time.time() - t_start

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action + loss_spatial
        gate = (
            float(self.register_injector.gate_value.detach().float().item())
            if self.register_injector is not None
            else 0.0
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "loss_spatial": float(loss_spatial.detach().item()),
            "retovla_gate": gate,
        }
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        vggt_image_is_pad: torch.Tensor,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        spatial_tokens = self._encode_spatial_tokens(
            vggt_image_is_pad[0].unsqueeze(0).unsqueeze(0),
            dtype=video_pre["tokens"].dtype,
        )
        spatial_pre = self.spatial_expert.pre_dit(spatial_tokens)
        attention_mask = self._build_mot_attention_mask_decouple(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            spatial_seq_len=spatial_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
                "spatial": spatial_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
                "spatial": spatial_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
                "spatial": spatial_pre["t_mod"],
            },
            register_kv_provider=self._make_register_kv_provider(),
        )
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            register_kv_provider=self._make_register_kv_provider(),
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "register_injector": None
            if self.register_injector is None
            else self.register_injector.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device)
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=True)
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no `spatial_perceiver` weights; keeping current perceiver params.")
        if self.register_injector is not None:
            if "register_injector" in payload and payload["register_injector"] is not None:
                self.register_injector.load_state_dict(payload["register_injector"], strict=False)
                self.register_injector.to(device=self.device, dtype=self.torch_dtype)
            else:
                logger.warning("Checkpoint has no `register_injector`; keeping randomly init injector.")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current params.")
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
