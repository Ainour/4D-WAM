"""
FastWAM MoT + Perceiver with train-time attn sharpen + latent diversity.

Isolated variant: uses ``MoTAttnSharpen`` / ``SpatialPerceiverResamplerSharpen``
so base ``yrc_mot`` / ``yrc_spatial_perceiver`` / other FastWAM configs are untouched.

Config knobs (model yaml):
  attn_temperature, attn_top_k, attn_sharpen_scope  (mot|perceiver|all)
  loss.lambda_spatial_diversity / lambda_spatial_variance / spatial_variance_target
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastwam.utils.logging_config import get_logger

from .yrc_attn_sharpen import latent_diversity_loss, latent_variance_hinge
from .yrc_fastwam_vggt_mot_dit_perceiver import FastWAM
from .yrc_mot_attn_sharpen import MoTAttnSharpen
from .yrc_spatial_perceiver_sharpen import SpatialPerceiverResamplerSharpen

logger = get_logger(__name__)


class FastWAMAttnSharpen(FastWAM):
    """Omega-perceiver FastWAM + sharpened MoT/Perceiver attn + diversity losses."""

    def __init__(
        self,
        *args,
        loss_lambda_spatial_diversity: float = 0.1,
        loss_lambda_spatial_variance: float = 0.05,
        spatial_variance_target: float = 1.0,
        attn_temperature: float = 0.5,
        attn_top_k: int = 0,
        attn_sharpen_scope: str = "all",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_lambda_spatial_diversity = float(loss_lambda_spatial_diversity)
        self.loss_lambda_spatial_variance = float(loss_lambda_spatial_variance)
        self.spatial_variance_target = float(spatial_variance_target)
        self.attn_temperature = float(attn_temperature)
        self.attn_top_k = int(attn_top_k)
        self.attn_sharpen_scope = str(attn_sharpen_scope).strip().lower()

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        loss_lambda_spatial_diversity: float = 0.1,
        loss_lambda_spatial_variance: float = 0.05,
        spatial_variance_target: float = 1.0,
        attn_temperature: float = 0.5,
        attn_top_k: int = 0,
        attn_sharpen_scope: str = "all",
        **kwargs,
    ):
        model = super().from_wan22_pretrained(**kwargs)
        # Parent builds via cls(...) without our extras; set attrs then swap modules.
        model.loss_lambda_spatial_diversity = float(loss_lambda_spatial_diversity)
        model.loss_lambda_spatial_variance = float(loss_lambda_spatial_variance)
        model.spatial_variance_target = float(spatial_variance_target)
        model.attn_temperature = float(attn_temperature)
        model.attn_top_k = int(attn_top_k)
        model.attn_sharpen_scope = str(attn_sharpen_scope).strip().lower()
        if model.attn_sharpen_scope not in {"mot", "perceiver", "all"}:
            raise ValueError(
                f"attn_sharpen_scope must be mot|perceiver|all, got {model.attn_sharpen_scope!r}"
            )
        model._install_sharpen_modules()
        logger.info(
            "FastWAMAttnSharpen: temp=%.4f top_k=%d scope=%s diversity_λ=%.4f variance_λ=%.4f",
            model.attn_temperature,
            model.attn_top_k,
            model.attn_sharpen_scope,
            model.loss_lambda_spatial_diversity,
            model.loss_lambda_spatial_variance,
        )
        return model

    def _install_sharpen_modules(self) -> None:
        """Replace MoT / Perceiver with sharpened copies (weights preserved)."""
        scope = self.attn_sharpen_scope
        temp = self.attn_temperature
        top_k = self.attn_top_k
        device = self.device
        dtype = self.torch_dtype

        if scope in {"perceiver", "all"}:
            old_perc = self.spatial_perceiver
            new_perc = SpatialPerceiverResamplerSharpen.from_base_perceiver(
                old_perc,
                attn_temperature=temp,
                attn_top_k=top_k,
            ).to(device=device, dtype=dtype)
            self.spatial_perceiver = new_perc

        if scope in {"mot", "all"}:
            old_mot = self.mot
            new_mot = MoTAttnSharpen(
                mixtures=old_mot.mixtures,
                mot_checkpoint_mixed_attn=old_mot.mot_checkpoint_mixed_attn,
                attn_temperature=temp,
                attn_top_k=top_k,
            )
            # Copy recording / vis state if any
            new_mot._record_enabled = old_mot._record_enabled
            new_mot._record_layers = old_mot._record_layers
            new_mot._attn_weights_buffer = old_mot._attn_weights_buffer
            new_mot._vis_cache_meta = getattr(old_mot, "_vis_cache_meta", None)
            self.mot = new_mot
            self.dit = self.mot

    def training_loss(self, sample, tiled: bool = False):
        # Reuse parent forward/loss, then add diversity terms on compressed spatial tokens.
        # We recompute perceiver features once for the regularizer (same as MoT input).
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)
        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        aggregated_tokens_list, ps_idx = self.vggt.aggregator(sample["vggt_image_is_pad"][:, 0].unsqueeze(1))
        spatial_tokens_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        spatial_tokens = self.spatial_perceiver(spatial_tokens_raw.to(video_tokens.dtype))
        spatial_pre = self.spatial_expert.pre_dit(spatial_tokens)

        attention_mask = self._build_mot_attention_mask_decouple(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            spatial_seq_len=spatial_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )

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
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_spatial = tokens_out["spatial"]
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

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

        loss_spatial_diversity = latent_diversity_loss(spatial_tokens)
        loss_spatial_variance = latent_variance_hinge(spatial_tokens, self.spatial_variance_target)

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + loss_spatial
            + self.loss_lambda_spatial_diversity * loss_spatial_diversity
            + self.loss_lambda_spatial_variance * loss_spatial_variance
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "loss_spatial": float(loss_spatial.detach().item()),
            "loss_spatial_diversity": float(
                (self.loss_lambda_spatial_diversity * loss_spatial_diversity).detach().item()
            ),
            "loss_spatial_variance": float(
                (self.loss_lambda_spatial_variance * loss_spatial_variance).detach().item()
            ),
            "metric_spatial_offdiag_cos": float(loss_spatial_diversity.detach().item()),
        }
        return loss_total, loss_dict
